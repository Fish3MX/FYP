"""Fly to an already-built target scene and write a task evaluation result."""
from __future__ import annotations
import argparse, json, math, time
from datetime import datetime, timezone
from pathlib import Path
import airsim

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("generated", type=Path); ap.add_argument("--port", type=int, default=30001); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--vehicle", default="Drone_1"); ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args(); data = json.loads(args.generated.read_text(encoding="utf-8")); target = next(x for x in data["generated"] if x["role"] == "target"); p = target["position"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"); out = Path("runs") / f"navigation_task_{stamp}"; out.mkdir(parents=True, exist_ok=False)
    result = {"status": "failed", "phase": "created", "target": target, "final_position": None, "target_distance": None, "collision": None, "collision_object": "", "error": None, "started_utc": stamp}
    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    try:
        result["phase"] = "confirm_connection"; client.confirmConnection()
        result["phase"] = "takeoff"; client.enableApiControl(True, vehicle_name=args.vehicle); client.armDisarm(True, vehicle_name=args.vehicle); client.takeoffAsync(vehicle_name=args.vehicle)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            state = client.getMultirotorState(vehicle_name=args.vehicle)
            if str(state.landed_state) == "0": break
            time.sleep(0.2)
        else: raise TimeoutError("takeoff timed out")
        result["phase"] = "move_to_target"; client.moveToPositionAsync(float(p["x"]), float(p["y"]), float(p["z"]), args.speed, vehicle_name=args.vehicle)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            state = client.getMultirotorState(vehicle_name=args.vehicle); collision = client.simGetCollisionInfo(vehicle_name=args.vehicle); q = state.kinematics_estimated.position; d = math.sqrt((q.x_val-p["x"])**2+(q.y_val-p["y"])**2+(q.z_val-p["z"])**2)
            if collision.has_collided: result["collision_object"] = collision.object_name; break
            if d <= 1.0: break
            time.sleep(0.25)
        else: raise TimeoutError("move_to_target timed out")
        client.cancelLastTask(vehicle_name=args.vehicle)
        state = client.getMultirotorState(vehicle_name=args.vehicle); collision = client.simGetCollisionInfo(vehicle_name=args.vehicle); q = state.kinematics_estimated.position; d = math.sqrt((q.x_val-p["x"])**2+(q.y_val-p["y"])**2+(q.z_val-p["z"])**2)
        result.update({"phase": "evaluated", "final_position": {"x": q.x_val, "y": q.y_val, "z": q.z_val}, "target_distance": d, "collision": bool(collision.has_collided), "collision_object": collision.object_name})
        result["status"] = "passed" if d <= 1.0 and not collision.has_collided else "failed"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try: client.armDisarm(False, vehicle_name=args.vehicle); client.enableApiControl(False, vehicle_name=args.vehicle)
        except Exception: pass
        result["finished_utc"] = datetime.now(timezone.utc).isoformat(); (out / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps({"status": result["status"], "result": str(out / "evaluation.json")}, indent=2))
    return 0 if result["status"] == "passed" else 1

if __name__ == "__main__": raise SystemExit(main())
