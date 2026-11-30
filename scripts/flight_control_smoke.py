"""Minimal AirSim flight-control baseline for the existing OpenUAV map.

This deliberately does not use the old ``runs`` artifacts and does not move the
vehicle after takeoff.  The only pose reset is the safe starting pose before
API control is enabled.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import airsim


def vec(v: airsim.Vector3r) -> dict[str, float]:
    return {"x": float(v.x_val), "y": float(v.y_val), "z": float(v.z_val)}


def pose_dict(pose: airsim.Pose) -> dict:
    return {"position": vec(pose.position), "orientation": {
        "w": float(pose.orientation.w_val), "x": float(pose.orientation.x_val),
        "y": float(pose.orientation.y_val), "z": float(pose.orientation.z_val),
    }}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicle", default="Drone_1")
    ap.add_argument("--host", default="127.0.0.1")
    # ModernCityMap.sh selects settings/30001/settings.json.  Keep this
    # default aligned with that launch configuration; --port still overrides it.
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--start-z", type=float, default=0.0)
    ap.add_argument("--set-pose", action="store_true",
                    help="explicitly teleport to (0, 0, --start-z); default uses settings.json pose")
    ap.add_argument("--waypoint-x", type=float, default=4.0)
    ap.add_argument("--waypoint-y", type=float, default=0.0)
    ap.add_argument("--waypoint-z", type=float, default=-3.0)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("runs") / f"flight_control_smoke_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    result = {"status": "failed", "phase": "created", "vehicle": args.vehicle, "started_utc": stamp,
              "start_pose": None, "waypoint": {"x": args.waypoint_x,
              "y": args.waypoint_y, "z": args.waypoint_z}, "samples": [],
              "error": None}

    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    try:
        result["phase"] = "confirm_connection"
        client.confirmConnection()
        result["phase"] = "read_configured_pose"
        if args.set_pose:
            start = airsim.Pose(airsim.Vector3r(0, 0, args.start_z), airsim.to_quaternion(0, 0, 0))
            client.simSetVehiclePose(start, ignore_collision=True, vehicle_name=args.vehicle)
            result["start_pose"] = pose_dict(start)
        else:
            # Let AirSim use the X/Y/Z pose from settings.json.
            result["start_pose"] = pose_dict(client.simGetVehiclePose(vehicle_name=args.vehicle))
        initial_collision = client.simGetCollisionInfo(vehicle_name=args.vehicle)
        result["initial_collision"] = {
            "has_collided": bool(initial_collision.has_collided),
            "object_name": initial_collision.object_name,
        }
        result["phase"] = "enable_api"
        client.enableApiControl(True, vehicle_name=args.vehicle)
        result["phase"] = "arm"
        client.armDisarm(True, vehicle_name=args.vehicle)
        result["phase"] = "takeoff"
        client.takeoffAsync(vehicle_name=args.vehicle).join()
        result["phase"] = "hold_start_height"
        if args.set_pose:
            client.moveToZAsync(args.start_z, 1.0, vehicle_name=args.vehicle).join()
        result["phase"] = "move_waypoint"
        client.moveToPositionAsync(args.waypoint_x, args.waypoint_y,
                                   args.waypoint_z, 1.0,
                                   vehicle_name=args.vehicle).join()

        result["phase"] = "sample_state"
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            state = client.getMultirotorState(vehicle_name=args.vehicle)
            collision = client.simGetCollisionInfo(vehicle_name=args.vehicle)
            p = state.kinematics_estimated.position
            result["samples"].append({"t": time.time(), "position": vec(p),
                "landed_state": str(state.landed_state),
                "collision": bool(collision.has_collided),
                "collision_object": collision.object_name})
            if collision.has_collided:
                result["status"] = "failed_collision"
                result["phase"] = "collision_detected"
                break
            if abs(p.x_val - args.waypoint_x) < 1.0 and abs(p.y_val - args.waypoint_y) < 1.0:
                result["status"] = "passed"
                break
            time.sleep(0.25)
        else:
            result["status"] = "failed_timeout"
        if result["phase"] != "collision_detected":
            result["phase"] = "finished"
    except Exception as exc:  # preserve the failure in the run artifact
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            client.armDisarm(False, vehicle_name=args.vehicle)
            client.enableApiControl(False, vehicle_name=args.vehicle)
        except Exception:
            pass
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "result": str(out_dir / "result.json")}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
