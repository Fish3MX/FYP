"""Single entry point for the staged LLM-to-AirSim task pipeline.

Each stage is deliberately decoupled and writes its own artifact. A failure
reports the stage and the original exception without hiding the traceback.
"""
from __future__ import annotations
import argparse, json, traceback, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

from scene_spec import validate

def fail(stage, exc):
    return {"status": "failed", "stage": stage,
            "error_type": type(exc).__name__, "error": str(exc),
            "traceback": traceback.format_exc()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-nav", action="store_true")
    args = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path("runs") / f"pipeline_{stamp}"; out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "pipeline": "llm_scene_navigation", "started_utc": stamp, "stages": {}}
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    errors = validate(spec)
    if errors:
        report.update(fail("spec_validation", ValueError("; ".join(errors))))
        report["stages"]["spec_validation"] = {"status": "failed", "errors": errors}
        (out / "pipeline_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8"); print(json.dumps(report, indent=2)); return 1
    report["stages"]["spec_validation"] = {"status": "passed"}
    (out / "scene_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    if args.skip_build:
        report["stages"]["scene_build"] = {"status": "skipped"}
        generated = None
    else:
        try:
            cmd = [sys.executable, str(Path(__file__).with_name("scene_builder.py")), str(args.spec), "--host", args.host, "--port", str(args.port), "--out", str(out / "scene_build")]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode != 0: raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            generated = Path(json.loads(proc.stdout)["result"])
            report["stages"]["scene_build"] = {"status": "passed", "artifact": str(out / "generated_objects.json")}
        except BaseException as exc:
            error = fail("scene_build", exc)
            report.update({k: v for k, v in error.items() if k != "traceback"})
            report["stages"]["scene_build"] = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            (out / "pipeline_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8"); print(json.dumps(report, indent=2)); return 1
    if args.skip_nav:
        report["stages"]["navigation"] = {"status": "skipped"}
    else:
        try:
            cmd = [sys.executable, str(Path(__file__).with_name("navigation_task.py")), str(generated), "--host", args.host, "--port", str(args.port)]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode != 0: raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            report["stages"]["navigation"] = {"status": "passed", "output": proc.stdout.strip()}
        except BaseException as exc:
            report.update(fail("navigation", exc)); report["stages"]["navigation"] = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
    report["status"] = "passed" if all(x.get("status") in ("passed", "skipped") for x in report["stages"].values()) else "failed"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat(); (out / "pipeline_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8"); print(json.dumps(report, indent=2)); return 0 if report["status"] == "passed" else 1

if __name__ == "__main__": raise SystemExit(main())
