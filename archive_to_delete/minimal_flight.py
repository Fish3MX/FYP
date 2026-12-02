#!/usr/bin/env python3
"""Minimal AirSim flight loop with an explicit safe start pose.

The OpenUAV vehicle can start outside the map when spawned at the default pose.
This script first teleports it to a known NED altitude, then performs one fixed
waypoint flight and records basic metrics in a new output directory.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import airsim


def pos(state):
    p = state.kinematics_estimated.position
    return (float(p.x_val), float(p.y_val), float(p.z_val))


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main() -> int:
    ap = argparse.ArgumentParser(description="safe-start fixed-waypoint AirSim flight")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--vehicle", default="Drone_1")
    ap.add_argument("--start-z", type=float, default=-8.0, help="NED z; negative is above ground")
    ap.add_argument("--waypoint-x", type=float, default=8.0)
    ap.add_argument("--waypoint-y", type=float, default=0.0)
    ap.add_argument("--waypoint-z", type=float, default=-8.0)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("runs/minimal_flight_1"))
    ap.add_argument("--direct", action="store_true",
                    help="skip takeoffAsync; command motion from the safe pose")
    args = ap.parse_args()

    client = airsim.MultirotorClient(port=args.port)
    client.confirmConnection()
    vehicles = list(client.listVehicles())
    if args.vehicle not in vehicles:
        raise RuntimeError(f"vehicle {args.vehicle!r} not found; available: {vehicles}")

    start_pose = airsim.Pose(airsim.Vector3r(0, 0, args.start_z), airsim.to_quaternion(0, 0, 0))
    client.simSetVehiclePose(start_pose, ignore_collision=True, vehicle_name=args.vehicle)
    time.sleep(0.5)
    initial = pos(client.getMultirotorState(vehicle_name=args.vehicle))
    print(f"connected; vehicles={vehicles}; initial={initial}")

    path = [initial]
    collisions = 0
    started = time.monotonic()
    airborne = False
    success = False
    error = None
    try:
        client.enableApiControl(True, vehicle_name=args.vehicle)
        print("api control enabled", flush=True)
        client.armDisarm(True, vehicle_name=args.vehicle)
        print("armed", flush=True)
        if not args.direct:
            print("takeoff started", flush=True)
            client.takeoffAsync(timeout_sec=20, vehicle_name=args.vehicle).join()
            print("takeoff completed", flush=True)
        else:
            print("direct mode: skipping takeoffAsync", flush=True)
        airborne = True
        print("moving to altitude", flush=True)
        client.moveToZAsync(args.start_z, args.speed, vehicle_name=args.vehicle).join()
        print("moving to waypoint", flush=True)
        client.moveToPositionAsync(args.waypoint_x, args.waypoint_y, args.waypoint_z,
                                    args.speed, vehicle_name=args.vehicle).join()
        print("waypoint reached", flush=True)
        client.hoverAsync(vehicle_name=args.vehicle).join()
        final = pos(client.getMultirotorState(vehicle_name=args.vehicle))
        path.append(final)
        target = (args.waypoint_x, args.waypoint_y, args.waypoint_z)
        success = distance(final, target) <= 2.0
    except Exception as exc:  # preserve metrics and still attempt landing
        error = str(exc)
        final = pos(client.getMultirotorState(vehicle_name=args.vehicle))
        path.append(final)
    finally:
        try:
            if airborne:
                client.landAsync(timeout_sec=30, vehicle_name=args.vehicle).join()
        except Exception as exc:
            error = error or f"landing: {exc}"
        try:
            collisions = int(client.simGetCollisionInfo(vehicle_name=args.vehicle).has_collided)
        except Exception:
            collisions = -1
        try:
            client.armDisarm(False, vehicle_name=args.vehicle)
            client.enableApiControl(False, vehicle_name=args.vehicle)
        except Exception:
            pass

    elapsed = time.monotonic() - started
    target = (args.waypoint_x, args.waypoint_y, args.waypoint_z)
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "vehicle": args.vehicle, "port": args.port,
        "success": success, "error": error,
        "initial_ned": initial, "final_ned": final, "target_ned": target,
        "final_distance_m": distance(final, target),
        "path_length_m": sum(distance(a, b) for a, b in zip(path, path[1:])),
        "collision_detected": collisions,
        "duration_s": elapsed,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "flight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if success and collisions == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
