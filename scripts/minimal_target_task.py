"""Minimal target-navigation task: spawn one static Cube and fly to it.
    连接 AirSim 30001
    生成一个静态 Cube
    Cube 位置：(4, 0, -3)
    physics_enabled=False
    Drone_1 起飞
    飞往：(4, 0, -3)
    读取最终位置
    读取目标位置
    计算距离
    读取碰撞
    输出任务结果
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import airsim


def xyz(v):
    return {"x": float(v.x_val), "y": float(v.y_val), "z": float(v.z_val)}


def distance(a, b):
    return math.sqrt(sum((getattr(a, k) - getattr(b, k)) ** 2 for k in ("x_val", "y_val", "z_val")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--vehicle", default="Drone_1")
    ap.add_argument("--x", type=float, default=4.0)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=-3.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--success-distance", type=float, default=1.0)
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("runs") / f"minimal_target_task_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    target_name = f"LLM_Target_Cube_{stamp}"
    result = {"status": "failed", "phase": "created", "vehicle": args.vehicle,
              "target_name": target_name, "target_asset": "Cube",
              "waypoint": {"x": args.x, "y": args.y, "z": args.z},
              "target_pose": None, "final_position": None,
              "target_distance": None, "collision": None, "collision_object": "",
              "error": None, "started_utc": stamp}
    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    try:
        result["phase"] = "confirm_connection"
        client.confirmConnection()
        target_pose = airsim.Pose(airsim.Vector3r(args.x, args.y, args.z), airsim.to_quaternion(0, 0, 0))
        result["phase"] = "spawn_target"
        # Use a fresh name.  Destroying a missing object before spawning can
        # block on some UE/AirSim builds, so cleanup is intentionally deferred.
        spawned = client.simSpawnObject(target_name, "Cube", target_pose,
                                        airsim.Vector3r(1, 1, 1), False)
        if not spawned:
            raise RuntimeError("simSpawnObject returned false")
        actual_target = client.simGetObjectPose(target_name)
        result["target_pose"] = xyz(actual_target.position)

        result["phase"] = "fly_to_target"
        client.enableApiControl(True, vehicle_name=args.vehicle)
        client.armDisarm(True, vehicle_name=args.vehicle)
        client.takeoffAsync(vehicle_name=args.vehicle).join()
        client.moveToPositionAsync(args.x, args.y, args.z, args.speed,
                                   vehicle_name=args.vehicle).join()
        state = client.getMultirotorState(vehicle_name=args.vehicle)
        collision = client.simGetCollisionInfo(vehicle_name=args.vehicle)
        final_pos = state.kinematics_estimated.position
        d = distance(final_pos, actual_target.position)
        result["final_position"] = xyz(final_pos)
        result["target_distance"] = d
        result["collision"] = bool(collision.has_collided)
        result["collision_object"] = collision.object_name
        result["phase"] = "evaluated"
        result["status"] = "passed" if (d <= args.success_distance and not collision.has_collided) else "failed"
    except BaseException as exc:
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
