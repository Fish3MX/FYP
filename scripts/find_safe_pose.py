#!/usr/bin/env python3
"""Read the current AirSim vehicle pose and detect an immediate fall.

This diagnostic is deliberately read-only: it does not set a pose, arm the
vehicle, take off, or spawn objects.  It is intended to answer the first
question when opening a map: is Drone_1 stable at its configured start pose?

Examples (Linux):
    python scripts/find_safe_pose.py --port 30001
    python scripts/find_safe_pose.py --duration 8 --interval 0.5
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def vec(position: Any) -> Dict[str, float]:
    return {
        "x": float(position.x_val),
        "y": float(position.y_val),
        "z": float(position.z_val),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Drone_1 without moving it")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="seconds to sample for falling")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--fall-threshold", type=float, default=1.0,
                        help="NED z increase in metres that counts as a fall")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    try:
        import airsim
    except ImportError:
        print(json.dumps({"status": "failed", "error": "airsim Python client not installed"}, indent=2))
        return 2

    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    client.confirmConnection()

    samples: List[Dict[str, Any]] = []
    started = time.monotonic()
    while True:
        state = client.getMultirotorState(vehicle_name=args.vehicle)
        pose = client.simGetVehiclePose(vehicle_name=args.vehicle)
        collision = client.simGetCollisionInfo(vehicle_name=args.vehicle)
        position = vec(state.kinematics_estimated.position)
        velocity = vec(state.kinematics_estimated.linear_velocity)
        samples.append({
            "t": round(time.monotonic() - started, 3),
            "position_ned": position,
            "velocity_ned": velocity,
            "landed_state": str(state.landed_state),
            "collision": bool(collision.has_collided),
            "collision_object": collision.object_name,
            "pose_orientation": {
                "w": float(pose.orientation.w_val),
                "x": float(pose.orientation.x_val),
                "y": float(pose.orientation.y_val),
                "z": float(pose.orientation.z_val),
            },
        })
        if time.monotonic() - started >= max(0.0, args.duration):
            break
        time.sleep(max(0.05, args.interval))

    first = samples[0]
    last = samples[-1]
    z_delta = last["position_ned"]["z"] - first["position_ned"]["z"]
    # AirSim uses NED: increasing z means moving downward.
    falling = z_delta >= args.fall_threshold
    result = {
        "status": "fall_detected" if falling else "stable_sample",
        "vehicle": args.vehicle,
        "host": args.host,
        "port": args.port,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "start_pose_ned": first["position_ned"],
        "end_pose_ned": last["position_ned"],
        "z_delta_m_ned": round(z_delta, 3),
        "fall_threshold_m": args.fall_threshold,
        "initial_collision": first["collision"],
        "final_collision": last["collision"],
        "collision_object": last["collision_object"],
        "samples": samples,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    return 1 if falling or last["collision"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
