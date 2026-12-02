"""Probe geometry/occupancy APIs exposed by the running AirSim server."""
from __future__ import annotations
import json, time
from datetime import datetime, timezone
from pathlib import Path
import airsim

def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path("runs") / f"geometry_api_probe_{stamp}"; out.mkdir(parents=True, exist_ok=False)
    result = {"started_utc": stamp, "stages": []}
    (out / "progress.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    client = airsim.VehicleClient(ip="127.0.0.1", port=30001); client.confirmConnection()
    def stage(name, fn):
        entry = {"name": name, "started": time.time()}; result["stages"].append(entry)
        (out / "progress.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        try:
            value = fn(); entry["status"] = "passed"
            if name == "scene_objects": entry["count"] = len(value); entry["sample"] = value[:20]
            elif name == "world_extents": entry["value"] = str(value)
            elif name == "mesh_vertices": entry["count"] = len(value); entry["sample_names"] = [getattr(x, "name", "") for x in value[:10]]
            elif name == "occupancy_grid": entry["shape"] = str(getattr(value, "shape", None)); entry["type"] = type(value).__name__
        except BaseException as exc:
            entry["status"] = "failed"; entry["error_type"] = type(exc).__name__; entry["error"] = str(exc)
        entry["finished"] = time.time(); (out / "progress.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    stage("scene_objects", lambda: client.simListSceneObjects(".*"))
    stage("world_extents", lambda: client.simGetWorldExtents())
    stage("mesh_vertices", lambda: client.simGetMeshPositionVertexBuffers())
    stage("occupancy_grid", lambda: client.simGetOccupancyGrid(airsim.Vector3r(0, 0, 0), 20, 20, 20, 1.0))
    result["finished_utc"] = datetime.now(timezone.utc).isoformat(); (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps({"status": "finished", "result": str(out / "result.json")}, indent=2))

if __name__ == "__main__": main()
