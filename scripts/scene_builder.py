"""Build a validated scene specification using AirSim dynamic assets."""
from __future__ import annotations
import argparse, json, math, re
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
    # Snapshot every queryable scene actor before adding new objects.  This
    # includes the original city buildings and objects from earlier runs.
    occupied = []
    for existing_name in client.simListSceneObjects(".*"):
        if re.search(r"Drone|Camera|Light|Sky|Sun|Weather|AirSim|GroundModule|ReflectionCapture|PostProcess|NavMesh|Volume|WorldSettings", existing_name, re.I):
            continue
        try:
            ep = client.simGetObjectPose(existing_name).position
            es = client.simGetObjectScale(existing_name)
            occupied.append({"name": existing_name, "x": ep.x_val, "y": ep.y_val,
                             "rx": max(2.0, abs(es.x_val) * 2.0),
                             "ry": max(2.0, abs(es.y_val) * 2.0)})
        except Exception:
            continue
    entries = [("target", spec["target"])] + [(f"obstacle_{i}", x) for i, x in enumerate(spec.get("obstacles", []))]
    for role, item in entries:
        name = f"LLM_{role}_{stamp}_{len(generated)}"; p = item["position"]
        sx = float(item.get("scale", {}).get("x", 1.0)); sy = float(item.get("scale", {}).get("y", 1.0))
        conflicts = [o["name"] for o in occupied if ((float(p["x"])-o["x"])/(o["rx"]+sx))**2 + ((float(p["y"])-o["y"])/(o["ry"]+sy))**2 < 1.0]
        if conflicts:
            raise RuntimeError(f"placement conflict for {name}: {conflicts[:10]}")
        pose = airsim.Pose(airsim.Vector3r(float(p["x"]), float(p["y"]), float(p["z"])), airsim.to_quaternion(0, 0, 0))
        scale = item.get("scale", {"x": 1, "y": 1, "z": 1})
        spawned = client.simSpawnObject(name, item["asset"], pose, airsim.Vector3r(float(scale["x"]), float(scale["y"]), float(scale["z"])), bool(item.get("physics_enabled", False)))
        if not spawned: raise RuntimeError(f"simSpawnObject failed for {name}")
        actual = client.simGetObjectPose(name)
        generated.append({"role": role, "name": name, "asset": item["asset"], "position": {"x": actual.position.x_val, "y": actual.position.y_val, "z": actual.position.z_val}})
        occupied.append({"name": name, "x": float(p["x"]), "y": float(p["y"]), "rx": max(2.0, sx * 2.0), "ry": max(2.0, sy * 2.0)})
    payload = {"spec": spec, "generated": generated, "created_utc": stamp}
    (out / "generated_objects.json").write_text(json.dumps(payload, indent=2), encoding="utf-8"); print(json.dumps({"status": "passed", "result": str(out / "generated_objects.json")}, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
