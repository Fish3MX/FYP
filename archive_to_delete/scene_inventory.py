"""Export queryable scene objects and propose conservative free candidate points."""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import airsim


def xyz(v):
    return {"x": float(v.x_val), "y": float(v.y_val), "z": float(v.z_val)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--radius", type=float, default=3.0,
                    help="conservative horizontal clearance around each object")
    ap.add_argument("--min-x", type=float, default=-20)
    ap.add_argument("--max-x", type=float, default=20)
    ap.add_argument("--min-y", type=float, default=-20)
    ap.add_argument("--max-y", type=float, default=20)
    ap.add_argument("--step", type=float, default=2.0)
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("runs") / f"scene_inventory_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    client = airsim.MultirotorClient(ip=args.host, port=args.port)
    client.confirmConnection()
    names = client.simListSceneObjects(".*")
    objects = []
    for name in names:
        if re.search(r"Drone|Camera|Light|Sky|Sun|Weather|AirSim", name, re.I):
            continue
        try:
            pose = client.simGetObjectPose(name)
            scale = client.simGetObjectScale(name)
            objects.append({"name": name, "position": xyz(pose.position),
                            "scale": xyz(scale)})
        except Exception as exc:
            objects.append({"name": name, "query_error": f"{type(exc).__name__}: {exc}"})

    def occupied(x, y):
        for obj in objects:
            p = obj.get("position")
            if not p:
                continue
            # Scale is not a mesh bounding box, so this is intentionally
            # conservative and only proposes candidates for later validation.
            sx = max(abs(obj.get("scale", {}).get("x", 1.0)), 1.0)
            sy = max(abs(obj.get("scale", {}).get("y", 1.0)), 1.0)
            rx = args.radius * sx
            ry = args.radius * sy
            if ((x - p["x"]) / rx) ** 2 + ((y - p["y"]) / ry) ** 2 < 1.0:
                return True
        return False

    candidates = []
    x = args.min_x
    while x <= args.max_x + 1e-6:
        y = args.min_y
        while y <= args.max_y + 1e-6:
            if not occupied(x, y):
                candidates.append({"x": round(x, 2), "y": round(y, 2)})
            y += args.step
        x += args.step
    payload = {"started_utc": stamp, "object_count": len(objects),
               "objects": objects, "candidate_count": len(candidates),
               "candidates": candidates,
               "note": "Candidates use conservative pose/scale filtering and require AirSim validation."}
    (out_dir / "scene_inventory.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"objects": len(objects), "candidates": len(candidates),
                      "result": str(out_dir / "scene_inventory.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
