"""Evaluate a completed AirSim target task from its result JSON."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("result", type=Path); args = ap.parse_args()
    data = json.loads(args.result.read_text(encoding="utf-8")); limit = float(data.get("success_condition", {}).get("target_distance_m", 1.0))
    distance = data.get("target_distance"); collision = bool(data.get("collision", True))
    passed = distance is not None and float(distance) <= limit and not collision
    out = {"status": "passed" if passed else "failed", "target_distance": distance, "distance_limit": limit, "collision": collision, "collision_object": data.get("collision_object", "")}
    print(json.dumps(out, indent=2)); return 0 if passed else 1

if __name__ == "__main__": raise SystemExit(main())
