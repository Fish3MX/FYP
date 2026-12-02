#!/usr/bin/env python3
"""Fly a task spec's route and produce a scored result.

Compared with the previous version this adds three things that the pipeline
needs in order to fail informatively:

1. **pre-flight clearance checks** — the target, every waypoint and every
   straight segment are tested against the occupancy model *before* take-off, so
   a doomed route is rejected on the ground instead of discovered by crashing;
2. **multi-waypoint flight** — the route is a list, not a single destination,
   which is what makes obstacle avoidance possible later;
3. **measured path length** — distance is accumulated while flying, so SPL-style
   metrics have a real denominator.

Usable as a library (`run_task`) and as a CLI.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    import airsim
except ImportError:  # pragma: no cover
    airsim = None  # type: ignore[assignment]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def check_route(
    target: Dict[str, Any],
    waypoints: Sequence[Dict[str, Any]],
    occupancy: Any,
    extra: float = 0.0,
) -> List[Dict[str, Any]]:
    """Test every point and straight leg against the occupancy model."""
    checks: List[Dict[str, Any]] = []

    points = [("target", target["position"])] + [
        (f"waypoint_{i}", point) for i, point in enumerate(waypoints)
    ]
    for label, position in points:
        north, east = float(position["x"]), float(position["y"])
        hits = occupancy.blockers(north, east, extra)
        # The target center is intentionally occupied by the generated target
        # itself. It must be excluded from route clearance checks; otherwise
        # every valid target navigation task is rejected before takeoff.
        hits = [entry for entry in hits if entry.name != target.get("name")]
        checks.append({
            "check": f"point_free:{label}",
            "status": "passed" if not hits else "failed",
            "position": {"x": round(north, 2), "y": round(east, 2)},
            "blockers": [e.name for e in hits[:5]],
        })

    for index in range(len(waypoints) - 1):
        start = waypoints[index]
        end = waypoints[index + 1]
        clear, blocker, where = occupancy.segment_clear(
            (float(start["x"]), float(start["y"])),
            (float(end["x"]), float(end["y"])),
            extra,
        )
        checks.append({
            "check": f"segment_{index}_to_{index + 1}",
            "status": "passed" if clear else "failed",
            "first_blocker": None if blocker is None else blocker.name,
            "blocked_at": None if clear else {"x": round(where[0], 2),
                                              "y": round(where[1], 2)},
        })
    return checks


def run_task(
    generated: Any,
    client: Any,
    *,
    vehicle: str = "Drone_1",
    speed: float = 1.0,
    timeout: float = 30.0,
    occupancy: Any = None,
    extra_clearance: float = 0.0,
    check_route_first: bool = True,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the route and return a scored result dictionary."""
    payload = generated if isinstance(generated, dict) else json.loads(
        Path(generated).read_text(encoding="utf-8")
    )
    entries = payload.get("generated", [])
    target_entry = next((e for e in entries if e.get("role") == "target"), None)
    if target_entry is None:
        raise ValueError("generated objects contain no entry with role 'target'")

    spec = payload.get("spec", {})
    limit = float(spec.get("success_condition", {}).get("target_distance_m", 1.0))
    max_duration = spec.get("success_condition", {}).get("max_duration_s")

    # The builder may move a requested target to a free position.  The final
    # leg must therefore end at the actual generated pose, otherwise the
    # vehicle can reach the old requested coordinate while the evaluator
    # measures distance to a different object.
    requested_route = [dict(point) for point in (spec.get("waypoints") or [])]
    route = requested_route or [dict(target_entry["position"])]
    route[-1] = dict(target_entry["position"])

    result: Dict[str, Any] = {
        "status": "failed",
        "phase": "created",
        "target": target_entry,
        "distance_limit_m": limit,
        "route": route,
        "checks": [],
        "final_position": None,
        "target_distance": None,
        "collision": None,
        "collision_object": "",
        "path_length_m": 0.0,
        "flight_seconds": None,
        "waypoints_reached": 0,
        "error": None,
        "started_utc": _stamp(),
    }

    # ---- pre-flight ----
    if occupancy is not None and check_route_first:
        result["phase"] = "preflight_checks"
        checks = check_route(target_entry, route, occupancy, extra_clearance)
        result["checks"] = checks
        failures = [c for c in checks if c["status"] == "failed"]
        if failures:
            result["error"] = (
                f"route rejected before take-off: {len(failures)} blocked "
                f"point(s)/segment(s), first = {failures[0]['check']}"
            )
            result["phase"] = "preflight_rejected"
            _write(result, out_dir)
            return result

    # ---- fly ----
    try:
        result["phase"] = "takeoff"
        client.enableApiControl(True, vehicle_name=vehicle)
        client.armDisarm(True, vehicle_name=vehicle)
        client.takeoffAsync(vehicle_name=vehicle)

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = client.getMultirotorState(vehicle_name=vehicle)
            if str(state.landed_state) == "0":
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("takeoff timed out")

        previous = client.getMultirotorState(vehicle_name=vehicle).kinematics_estimated.position
        path_length = 0.0
        flight_started = time.monotonic()

        for index, waypoint in enumerate(route):
            result["phase"] = f"move_to_waypoint_{index}"
            wx, wy, wz = float(waypoint["x"]), float(waypoint["y"]), float(waypoint["z"])
            client.moveToPositionAsync(wx, wy, wz, speed, vehicle_name=vehicle)

            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                state = client.getMultirotorState(vehicle_name=vehicle)
                collision = client.simGetCollisionInfo(vehicle_name=vehicle)
                position = state.kinematics_estimated.position
                path_length += math.dist(
                    (previous.x_val, previous.y_val, previous.z_val),
                    (position.x_val, position.y_val, position.z_val),
                )
                previous = position

                if collision.has_collided:
                    result["collision_object"] = collision.object_name
                    raise RuntimeError(f"collision with '{collision.object_name}'")
                distance = math.dist((position.x_val, position.y_val, position.z_val),
                                     (wx, wy, wz))
                if distance <= 1.0:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f"waypoint {index} timed out after {timeout}s")

            result["waypoints_reached"] = index + 1

        result["flight_seconds"] = round(time.monotonic() - flight_started, 2)
        result["path_length_m"] = round(path_length, 2)

        client.cancelLastTask(vehicle_name=vehicle)
        time.sleep(0.3)

        state = client.getMultirotorState(vehicle_name=vehicle)
        collision = client.simGetCollisionInfo(vehicle_name=vehicle)
        position = state.kinematics_estimated.position
        target = target_entry["position"]
        distance = math.dist(
            (position.x_val, position.y_val, position.z_val),
            (float(target["x"]), float(target["y"]), float(target["z"])),
        )

        result.update({
            "phase": "evaluated",
            "final_position": {
                "x": round(position.x_val, 3),
                "y": round(position.y_val, 3),
                "z": round(position.z_val, 3),
            },
            "target_distance": round(distance, 3),
            "collision": bool(collision.has_collided),
            "collision_object": collision.object_name,
        })

        within = distance <= limit
        # "arrived" means at least the final waypoint was reached.
        arrived = result["waypoints_reached"] >= len(route)
        result["status"] = "passed" if (within and not collision.has_collided and arrived) else "failed"
        if not within:
            result["error"] = f"final distance {distance:.2f} m exceeds limit {limit:.2f} m"
        elif not arrived:
            result["error"] = f"reached {result['waypoints_reached']}/{len(route)} waypoints"

    except BaseException as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            client.cancelLastTask(vehicle_name=vehicle)
        except Exception:  # noqa: BLE001
            pass
        try:
            client.armDisarm(False, vehicle_name=vehicle)
            client.enableApiControl(False, vehicle_name=vehicle)
        except Exception:  # noqa: BLE001
            pass
        _write(result, out_dir)

    return result


def _write(result: Dict[str, Any], out_dir: Optional[Path]) -> None:
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if out_dir is None:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fly a generated task and score it")
    parser.add_argument("generated", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-route-check", action="store_true")
    args = parser.parse_args(argv)

    if airsim is None:
        print("airsim Python client not installed")
        return 2

    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    client.confirmConnection()

    out_dir = args.out or (Path("runs") / f"navigation_task_{_stamp()}")
    try:
        result = run_task(
            args.generated, client, vehicle=args.vehicle, speed=args.speed,
            timeout=args.timeout, out_dir=out_dir,
            check_route_first=not args.skip_route_check,
        )
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, indent=2))
        return 1

    print(json.dumps({"status": result["status"],
                      "target_distance": result["target_distance"],
                      "collision": result["collision"],
                      "path_length_m": result["path_length_m"],
                      "result": str(out_dir / "evaluation.json")}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
