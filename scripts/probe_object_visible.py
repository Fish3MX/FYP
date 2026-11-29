#!/usr/bin/env python3
"""Prove that a spawned object really exists and is visible in the scene.

Depth differencing fails when the camera is buried in geometry: the object is
hidden, so nothing changes. This probe instead:

  1. puts the camera high in the air, above the city, where nothing occludes;
  2. spawns the asset at the same altitude, in front of the camera;
  3. assigns it a segmentation ID, then counts pixels carrying that ID.

The pixel count is ground truth from the renderer: if it is zero the object is
not being drawn, no matter what simSpawnObject returned.

Usage
-----
    python scripts/probe_object_visible.py --port 30001 --asset BP_MBuilding01
    python scripts/probe_object_visible.py --port 30001 --asset SM_MBuilding01_Wall --altitude 150
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

try:
    import airsim
except ImportError:  # pragma: no cover
    airsim = None  # type: ignore[assignment]

SEG_ID = 42
FOV_DEG = 90.0


def enu_to_ned(enu: Sequence[float]) -> "airsim.Vector3r":
    return airsim.Vector3r(float(enu[1]), float(enu[0]), -float(enu[2]))


def capture(client, vehicle: str, camera: str, kind: str):
    """Return (rgb_uint8, depth_array, seg_array, width, height)."""
    if kind == "rgb":
        request = airsim.ImageRequest(camera, airsim.ImageType.Scene, False, True)
    elif kind == "depth":
        request = airsim.ImageRequest(camera, airsim.ImageType.DepthPlanar, True, False)
    else:
        request = airsim.ImageRequest(camera, airsim.ImageType.Segmentation, False, False)

    response = client.simGetImages([request], vehicle_name=vehicle)[0]
    if response is None:
        return None, None, None, 0, 0

    width, height = int(response.width), int(response.height)
    if kind == "rgb":
        return response.image_data_uint8, None, None, width, height
    if kind == "depth":
        array = np.asarray(response.image_data_float, dtype=np.float32).reshape(
            height, width
        )
        return None, array, None, width, height
    seg = np.asarray(response.image_data_uint8, dtype=np.uint8).reshape(
        height, width, -1
    )[:, :, 0]
    return None, None, seg, width, height


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Segmentation-based proof that an object is in the scene",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--asset", default="BP_MBuilding01")
    parser.add_argument("--camera", default="FrontCamera")
    parser.add_argument("--altitude", type=float, default=120.0,
                        help="camera and object altitude, above the city")
    parser.add_argument("--distance", type=float, default=40.0,
                        help="camera distance in front of the object")
    parser.add_argument("--out", type=Path, default=Path("runs/visible"))
    args = parser.parse_args(argv)

    if airsim is None:
        print("airsim Python client not installed")
        return 2

    client = airsim.MultirotorClient(port=args.port)
    client.confirmConnection()
    print(f"connected; vehicles={client.listVehicles()}")
    print(f"camera   : ENU (0, {-args.distance:.0f}, {args.altitude:.0f}), facing north")
    print(f"object   : ENU (0, 0, {args.altitude:.0f})")
    print(f"asset    : {args.asset}")
    print()

    args.out.mkdir(parents=True, exist_ok=True)

    # Camera high above the city, looking north at the spawn point.
    client.simSetVehiclePose(
        airsim.Pose(enu_to_ned([0.0, -args.distance, args.altitude]),
                    airsim.to_quaternion(0.0, 0.0, 0.0)),
        ignore_collision=True, vehicle_name=args.vehicle,
    )

    name = "probe_visible"

    # ---- before ----
    _, _, seg_before, width, height = capture(client, args.vehicle, args.camera, "seg")
    if seg_before is None:
        print("segmentation image unavailable; this AirSim build cannot prove visibility")
        return 3
    before_pixels = int((seg_before == SEG_ID).sum())

    # ---- spawn ----
    ok = client.simSpawnObject(
        object_name=name,
        asset_name=args.asset,
        pose=airsim.Pose(enu_to_ned([0.0, 0.0, args.altitude]),
                         airsim.to_quaternion(0.0, 0.0, 0.0)),
        scale=airsim.Vector3r(1, 1, 1),
        physics_enabled=False,
    )
    print(f"simSpawnObject -> {ok}")
    if not ok:
        print("this asset cannot be created at runtime")
        return 4

    try:
        tagged = client.simSetSegmentationObjectID(name, SEG_ID, is_name_regex=False)
        print(f"simSetSegmentationObjectID -> {tagged}")
    except Exception as exc:  # noqa: BLE001
        print(f"segmentation tagging failed: {exc}")

    # ---- after spawn ----
    rgb, _, _, width, height = capture(client, args.vehicle, args.camera, "rgb")
    if rgb is not None:
        airsim.write_file(str(args.out / f"{args.asset}_with_object.png"), rgb)

    _, depth, seg_after, _, _ = capture(client, args.vehicle, args.camera, "depth")
    _, _, seg_img, _, _ = capture(client, args.vehicle, args.camera, "seg")

    after_pixels = int((seg_img == SEG_ID).sum())
    print()
    print(f"image size            : {width}x{height}")
    print(f"segmentation id       : {SEG_ID}")
    print(f"pixels before spawn   : {before_pixels}")
    print(f"pixels after  spawn   : {after_pixels}")

    measured: Dict[str, float] = {}
    if after_pixels > 0:
        rows = np.where((seg_img == SEG_ID).any(axis=1))[0]
        cols = np.where((seg_img == SEG_ID).any(axis=0))[0]
        pixel_w = int(cols[-1] - cols[0] + 1)
        pixel_h = int(rows[-1] - rows[0] + 1)
        focal = (width / 2.0) / math.tan(math.radians(FOV_DEG) / 2.0)
        distances = depth[seg_img == SEG_ID] if depth is not None else None
        median_d = float(np.median(distances)) if distances is not None and distances.size else float("nan")
        measured = {
            "pixel_w": pixel_w,
            "pixel_h": pixel_h,
            "depth_m": round(median_d, 2),
            "width_m": round(pixel_w * median_d / focal, 2) if median_d == median_d else 0.0,
            "height_m": round(pixel_h * median_d / focal, 2) if median_d == median_d else 0.0,
        }
        print(f"bounding box in image : {pixel_w} x {pixel_h} px")
        print(f"distance to surface   : {measured['depth_m']} m")
        print(f"estimated size        : {measured['width_m']} x {measured['height_m']} m")
        print()
        print("CONCLUSION: the object IS in the scene and IS being rendered.")
    else:
        print()
        print("CONCLUSION: the object is NOT visible. Either it is not rendered at")
        print("this location, or this asset spawns without geometry (a manager shell).")

    # ---- remove and confirm ----
    try:
        client.simDestroyObject(name)
    except Exception as exc:  # noqa: BLE001
        print(f"destroy failed: {exc}")
    _, _, seg_removed, _, _ = capture(client, args.vehicle, args.camera, "seg")
    removed_pixels = int((seg_removed == SEG_ID).sum()) if seg_removed is not None else -1
    print(f"pixels after removal  : {removed_pixels}")

    rgb, _, _, _, _ = capture(client, args.vehicle, args.camera, "rgb")
    if rgb is not None:
        airsim.write_file(str(args.out / f"{args.asset}_after_removal.png"), rgb)

    print(f"\nimages written to {args.out}")
    return 0 if after_pixels > 0 else 1


if __name__ == "__main__":
    sys.exit(main())