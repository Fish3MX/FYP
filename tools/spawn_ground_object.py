#!/usr/bin/env python3
"""Spawn one large object near the drone and let physics place it on the ground.

This is intentionally a small manual verification tool.  It does not move the
drone and does not capture a camera image.  The object is spawned above a point
in front of the selected vehicle with physics enabled, then its final pose is
polled so it can be located in the Unreal Manual viewport.

AirSim uses NED coordinates: z decreases as altitude increases.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Optional, Sequence

import airsim


def yaw_from_quaternion(q: airsim.Quaternionr) -> float:
    """Return yaw in radians from an AirSim quaternion."""
    return math.atan2(
        2.0 * (q.w_val * q.z_val + q.x_val * q.y_val),
        1.0 - 2.0 * (q.y_val * q.y_val + q.z_val * q.z_val),
    )


def pose_text(pose: airsim.Pose) -> str:
    p = pose.position
    return f"x={p.x_val:.2f}, y={p.y_val:.2f}, z={p.z_val:.2f} (NED)"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Spawn a large physics object near the drone and let it settle",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--vehicle", default="", help="empty means first reported vehicle")
    parser.add_argument("--asset", default="Cube")
    parser.add_argument("--name", default="manual_ground_cube")
    parser.add_argument("--forward", type=float, default=5.0,
                        help="horizontal offset in front of the drone, metres")
    parser.add_argument("--drop-height", type=float, default=20.0,
                        help="spawn this many metres above the reference point")
    parser.add_argument("--scale", type=float, default=5.0)
    parser.add_argument("--wait", type=float, default=8.0,
                        help="seconds to wait for the object to settle")
    parser.add_argument("--destroy", action="store_true",
                        help="destroy the object after printing its final pose")
    args = parser.parse_args(argv)

    client = airsim.MultirotorClient(port=args.port)
    client.confirmConnection()
    vehicles = list(client.listVehicles())
    if not vehicles:
        raise RuntimeError("AirSim reported no vehicles")
    vehicle = args.vehicle or vehicles[0]
    if vehicle not in vehicles:
        raise RuntimeError(f"vehicle {vehicle!r} not found; available: {vehicles}")

    state = client.getMultirotorState(vehicle_name=vehicle)
    kin = state.kinematics_estimated
    base = kin.position
    yaw = yaw_from_quaternion(kin.orientation)

    # Move a little in front of the drone so the object is not inside its body.
    x = base.x_val + args.forward * math.cos(yaw)
    y = base.y_val + args.forward * math.sin(yaw)
    z = base.z_val - args.drop_height
    spawn_pose = airsim.Pose(
        airsim.Vector3r(x, y, z),
        airsim.to_quaternion(0.0, 0.0, yaw),
    )

    print(f"connected; vehicles={vehicles}; using={vehicle}")
    print(f"drone pose     : {pose_text(airsim.Pose(base, kin.orientation))}")
    print(f"spawn pose     : {pose_text(spawn_pose)}")
    print(f"asset/scale    : {args.asset} / {args.scale:g}")

    # Remove a stale object from a previous manual run, if present.
    try:
        if args.name in client.simListSceneObjects():
            client.simDestroyObject(args.name)
            time.sleep(0.2)
    except Exception as exc:
        print(f"warning: could not remove stale object: {exc}")

    ok = client.simSpawnObject(
        object_name=args.name,
        asset_name=args.asset,
        pose=spawn_pose,
        scale=airsim.Vector3r(args.scale, args.scale, args.scale),
        physics_enabled=True,
    )
    print(f"simSpawnObject -> {ok}")
    if not ok:
        return 2

    print(f"waiting {args.wait:.1f}s for physics to settle ...")
    time.sleep(max(0.0, args.wait))

    final_pose = client.simGetObjectPose(args.name)
    print(f"final pose     : {pose_text(final_pose)}")
    print(f"object name    : {args.name}")
    print("The object is being kept for UE Manual viewport inspection.")

    if args.destroy:
        client.simDestroyObject(args.name)
        print("object destroyed (--destroy)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
