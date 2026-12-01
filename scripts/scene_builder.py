"""Build a validated scene specification using AirSim dynamic assets."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path
import airsim
from scene_spec import validate

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec", type=Path); ap.add_argument("--port", type=int, default=30001); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--out", type=Path)
    args = ap.parse_args(); spec = json.loads(args.spec.read_text(encoding="utf-8")); errors = validate(spec)
    if errors: raise SystemExit(json.dumps({"valid": False, "errors": errors}, indent=2))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"); out = args.out or Path("runs") / f"scene_build_{stamp}"; out.mkdir(parents=True, exist_ok=False)
    client = airsim.MultirotorClient(ip=args.host, port=args.port); client.confirmConnection(); generated = []
    entries = [("target", spec["target"])] + [(f"obstacle_{i}", x) for i, x in enumerate(spec.get("obstacles", []))]
    for role, item in entries:
        name = f"LLM_{role}_{stamp}_{len(generated)}"; p = item["position"]
        pose = airsim.Pose(airsim.Vector3r(float(p["x"]), float(p["y"]), float(p["z"])), airsim.to_quaternion(0, 0, 0))
        scale = item.get("scale", {"x": 1, "y": 1, "z": 1})
        spawned = client.simSpawnObject(name, item["asset"], pose, airsim.Vector3r(float(scale["x"]), float(scale["y"]), float(scale["z"])), bool(item.get("physics_enabled", False)))
        if not spawned: raise RuntimeError(f"simSpawnObject failed for {name}")
        actual = client.simGetObjectPose(name)
        generated.append({"role": role, "name": name, "asset": item["asset"], "position": {"x": actual.position.x_val, "y": actual.position.y_val, "z": actual.position.z_val}})
    payload = {"spec": spec, "generated": generated, "created_utc": stamp}
    (out / "generated_objects.json").write_text(json.dumps(payload, indent=2), encoding="utf-8"); print(json.dumps({"status": "passed", "result": str(out / "generated_objects.json")}, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
