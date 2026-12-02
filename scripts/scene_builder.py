#!/usr/bin/env python3
"""Place a task spec's objects into the scene, avoiding existing geometry.

This merges the two previous builders. From the older `src` builder it keeps the
read-back verification and the structured report; from the older `scripts`
builder it keeps the scan-then-search placement strategy, now backed by the
shared occupancy model in `src/scene_occupancy.py`.

The placement is deliberately conservative: an object whose requested position
is occupied is moved to the nearest free point rather than failing the run, and
every move is recorded so the report says what was asked for and what happened.

Usable as a library (`build_scene`) and as a CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scene_occupancy import collect, register_spawned      # noqa: E402
from task_spec import validate                             # noqa: E402

try:
    import airsim
except ImportError:  # pragma: no cover
    airsim = None  # type: ignore[assignment]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _radius(item: Dict[str, Any]) -> float:
    """Horizontal radius to reserve for one object, from its scale."""
    scale = item.get("scale") or {}
    sx = abs(float(scale.get("x", 1.0)))
    sy = abs(float(scale.get("y", 1.0)))
    return max(2.0, max(sx, sy) * 2.0)


def build_scene(
    spec: Dict[str, Any],
    client: Any,
    out_dir: Path,
    *,
    stamp: Optional[str] = None,
    extra_clearance: float = 0.0,
    allowed_assets: Optional[Sequence[str]] = None,
    occupancy: Any = None,
) -> Dict[str, Any]:
    """Spawn the target and obstacles, resolving placement conflicts.

    Returns a payload with the spec, the generated objects and every placement
    resolution that was needed.
    """
    errors = validate(spec, allowed_assets)
    if errors:
        raise ValueError("invalid task spec: " + "; ".join(errors))

    stamp = stamp or _stamp()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = occupancy or collect(client)

    target = spec["target"]
    entries = [("target", target)]
    entries += [(f"obstacle_{i}", item) for i, item in enumerate(spec.get("obstacles", []))]

    generated = []
    resolutions = []

    for role, item in entries:
        position = item["position"]
        radius = _radius(item)
        requested_north = float(position["x"])
        requested_east = float(position["y"])
        down = float(position["z"])

        # The candidate point must be clear for the object's own footprint, not
        # just for its centre: pass the radius in as extra clearance.
        north, east, ring, found = model.nearest_free(
            requested_north, requested_east,
            extra=extra_clearance + radius,
            step=2.0,
            max_ring=25,
        )
        if not found:
            raise RuntimeError(
                f"no free position within 50 m for {role} "
                f"(requested {requested_north:.1f}, {requested_east:.1f})"
            )
        if ring > 0:
            resolutions.append({
                "role": role,
                "requested": {"x": requested_north, "y": requested_east},
                "resolved": {"x": round(north, 2), "y": round(east, 2)},
                "moved_m": round(((north - requested_north) ** 2 +
                                  (east - requested_east) ** 2) ** 0.5, 2),
                "reason": "requested position occupied by existing geometry",
            })

        name = f"LLM_{role}_{stamp}_{len(generated)}"
        pose = airsim.Pose(
            airsim.Vector3r(north, east, down),
            airsim.to_quaternion(0.0, 0.0, 0.0),
        )
        scale = item.get("scale") or {"x": 1, "y": 1, "z": 1}
        spawned = client.simSpawnObject(
            name,
            item["asset"],
            pose,
            airsim.Vector3r(float(scale["x"]), float(scale["y"]), float(scale["z"])),
            bool(item.get("physics_enabled", False)),
        )
        if not spawned:
            raise RuntimeError(f"simSpawnObject returned False for {name} ({item['asset']})")

        # Read back: simSpawnObject returning True does not prove the actor is
        # where we asked, and a later stage depends on the real pose.
        actual = client.simGetObjectPose(name)
        actual_position = {
            "x": float(actual.position.x_val),
            "y": float(actual.position.y_val),
            "z": float(actual.position.z_val),
        }
        generated.append({
            "role": role,
            "name": name,
            "asset": item["asset"],
            "position": actual_position,
            "requested_position": {"x": requested_north, "y": requested_east, "z": down},
            "radius_m": round(radius, 2),
        })
        # Newly spawned objects must count as obstacles for later placements.
        register_spawned(model, name, actual_position["x"], actual_position["y"],
                         actual_position["z"], radius)

    payload = {
        "spec": spec,
        "generated": generated,
        "placement_resolutions": resolutions,
        "created_utc": stamp,
    }
    result_path = out_dir / "generated_objects.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return {
        "status": "passed",
        "result": str(result_path),
        "generated": generated,
        "placement_resolutions": resolutions,
        "occupancy": model.summary(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Place a task spec into AirSim")
    parser.add_argument("spec", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--clearance", type=float, default=0.0,
                        help="extra margin in metres on top of each radius")
    parser.add_argument("--allow-any-asset", action="store_true")
    args = parser.parse_args(argv)

    if airsim is None:
        print("airsim Python client not installed")
        return 2

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    client.confirmConnection()

    out_dir = args.out or (Path("runs") / f"scene_build_{_stamp()}")
    try:
        result = build_scene(
            spec, client, out_dir,
            extra_clearance=args.clearance,
            allowed_assets=None if not args.allow_any_asset else _assets_of(spec),
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, indent=2))
        return 1

    print(json.dumps({"status": "passed", "result": result["result"],
                      "generated": len(result["generated"]),
                      "moved": len(result["placement_resolutions"])}, indent=2))
    return 0


def _assets_of(spec: Dict[str, Any]) -> Sequence[str]:
    names = {str((spec.get("target") or {}).get("asset", ""))}
    for obstacle in spec.get("obstacles", []) or []:
        names.add(str(obstacle.get("asset", "")))
    names.discard("")
    return sorted(names)


if __name__ == "__main__":
    sys.exit(main())