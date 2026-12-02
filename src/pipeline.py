#!/usr/bin/env python3
"""Stage runner with per-stage error isolation.

Why this exists
---------------
The previous pipeline shelled out to other scripts and collapsed every failure
into "returncode != 0". That hides which stage broke and why.

This runner executes each stage in-process, captures its exception separately,
writes one structured record per stage, and lets the caller decide whether the
next stage may run. A failing stage never prevents the report from being written.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

LOG = logging.getLogger("pipeline")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Convert arbitrary stage payloads into something ``json`` can write.

    Stage payloads are allowed to carry live objects (an AirSim client, a numpy
    array, a Path). Recording a stage must never be the thing that kills the
    pipeline, so unknown objects degrade to a type marker instead of raising.
    """
    if _depth > 8:
        return "<nested too deep>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v, _depth=_depth + 1) for v in value]
    # numpy scalars/arrays expose tolist(); avoid importing numpy here.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return jsonable(tolist(), _depth=_depth + 1)
        except Exception:  # noqa: BLE001 - fall through to the type marker
            pass
    return f"<{type(value).__module__}.{type(value).__name__}>"


@dataclass
class StageResult:
    name: str
    status: str = "pending"          # pending | passed | failed | skipped
    started_utc: str = ""
    finished_utc: str = ""
    duration_s: float = 0.0
    payload: Dict[str, Any] = field(default_factory=dict)
    error_type: str = ""
    error: str = ""
    traceback: str = ""
    skip_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("passed", "skipped")

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "stage": self.name,
            "status": self.status,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "duration_s": round(self.duration_s, 3),
        }
        if self.payload:
            data["payload"] = jsonable(self.payload)
        if self.error:
            data["error_type"] = self.error_type
            data["error"] = self.error
            # Keep the traceback in the record: it is the most useful field when
            # a stage fails inside library code.
            data["traceback"] = self.traceback
        if self.skip_reason:
            data["skip_reason"] = self.skip_reason
        return data


class Pipeline:
    """Runs named stages in order and records what happened to each."""

    def __init__(self, name: str, out_dir: Path) -> None:
        self.name = name
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stages: List[StageResult] = []
        self.started_utc = _utc()

    # ---------- running ----------
    def stage(self, name: str, fn: Callable[[], Any], *, note: str = "") -> StageResult:
        """Run one stage, capturing failure instead of propagating it."""
        result = StageResult(name=name, started_utc=_utc())
        LOG.info("[stage] %s%s", name, f" -- {note}" if note else "")
        started = time.perf_counter()
        try:
            payload = fn()
            result.payload = payload if isinstance(payload, dict) else {"value": payload}
            result.status = "passed"
            LOG.info("[stage] %s passed in %.2fs", name, time.perf_counter() - started)
        except Exception as exc:  # noqa: BLE001 - isolation is the whole point
            result.status = "failed"
            result.error_type = type(exc).__name__
            result.error = str(exc)
            result.traceback = traceback.format_exc()
            LOG.error("[stage] %s FAILED: %s: %s", name, result.error_type, result.error)
            LOG.debug("[stage] %s traceback:\n%s", name, result.traceback)
        finally:
            result.duration_s = time.perf_counter() - started
            result.finished_utc = _utc()
            self.stages.append(result)
            self._append_log(result)
        return result

    def skip(self, name: str, reason: str) -> StageResult:
        result = StageResult(
            name=name, status="skipped", skip_reason=reason,
            started_utc=_utc(), finished_utc=_utc(),
        )
        LOG.warning("[stage] %s skipped: %s", name, reason)
        self.stages.append(result)
        self._append_log(result)
        return result

    # ---------- reporting ----------
    def _append_log(self, result: StageResult) -> None:
        """Append one record. Never raises: bookkeeping is not a pipeline stage."""
        try:
            record = json.dumps(
                result.to_dict(), ensure_ascii=False, default=repr
            )
            with (self.out_dir / "stages.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(record + "\n")
        except Exception as exc:  # noqa: BLE001 - disk, encoding, anything
            LOG.warning("cannot append to stages.jsonl (%s: %s)", type(exc).__name__, exc)

    def failed_stages(self) -> List[StageResult]:
        return [s for s in self.stages if s.status == "failed"]

    def summary(self) -> Dict[str, Any]:
        status = "passed" if not self.failed_stages() else "failed"
        return {
            "pipeline": self.name,
            "status": status,
            "started_utc": self.started_utc,
            "finished_utc": _utc(),
            "stage_count": len(self.stages),
            "failed": [s.name for s in self.failed_stages()],
            "stages": [s.to_dict() for s in self.stages],
        }

    def write(self, filename: str = "pipeline_result.json") -> Path:
        path = self.out_dir / filename
        path.write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        LOG.info("pipeline result written to %s", path)
        return path

    def print_summary(self) -> None:
        print()
        print("=" * 72)
        print(f"pipeline: {self.name}")
        print("=" * 72)
        for stage in self.stages:
            mark = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[stage.status]
            detail = ""
            if stage.status == "failed":
                detail = f"  {stage.error_type}: {stage.error}"
            elif stage.status == "skipped":
                detail = f"  {stage.skip_reason}"
            print(f"  [{mark}] {stage.name:<16} {stage.duration_s:>7.2f}s{detail}")
        print("-" * 72)
        failed = self.failed_stages()
        print("verdict:", "all stages passed" if not failed else
              f"failed at {', '.join(s.name for s in failed)}")
        print("=" * 72)