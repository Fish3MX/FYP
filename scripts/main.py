#!/usr/bin/env python3
"""Single entry point for the whole pipeline.

Stages, each isolatable and each writing its own artifact:

    spec       natural language or a file       -> task spec
    validate   structural checks                -> list of errors
    connect    AirSim client                    -> vehicle list
    occupancy  scan existing geometry           -> blocked-space model
    place      spawn target and obstacles       -> generated_objects.json
    capture    photograph the placed scene      -> images/
    fly        execute the route                -> evaluation.json
    evaluate   aggregate the metrics            -> metrics.json

Design rules
------------
* **A failing stage never hides the others.** Every stage runs through
  `src/pipeline.py`, which records status, error type, message and traceback in
  `stages.jsonl` and in the final `pipeline_result.json`.
* **Dependencies are explicit.** When a stage fails, the stages that need its
  output are recorded as *skipped with a reason*, not silently omitted.
* **The program does not assume open space.** Placement asks the occupancy model;
  the flight stage refuses a route that is blocked on the ground.

Usage
-----
    python scripts/main.py --spec specs/task_demo.json --port 30001
    python scripts/main.py --request "find a red car on a street" --port 30001
    python scripts/main.py --request "..." --offline --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# scripts/ first so `scene_builder` and `task_spec` resolve here; src/ second for
# the library modules that only exist there.
for candidate in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from pipeline import Pipeline                      # noqa: E402
from scene_occupancy import collect                # noqa: E402
from task_spec import validate                     # noqa: E402

LOG = logging.getLogger("main")

DEFAULT_CAMERAS = ("FrontCamera", "DownCamera", "LeftCamera", "RightCamera")

# Live objects cannot travel through a stage payload, which is written to JSON.
# The occupancy model and the AirSim client are parked here instead; stages
# return only plain data.
_OCCUPANCY: Dict[str, Any] = {}
_CLIENT: Dict[str, Any] = {}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def looks_like_scene_spec(spec: Dict[str, Any]) -> bool:
    """Tell a scene spec (objects + origin) from a task spec (target.position).

    Both formats are legitimate inputs: `tools/onboard_scene.py --emit-spec`
    writes a scene spec, while hand-written task files use the flat form. The
    entry point accepts either and converts when needed, so a stale example file
    is not a hard failure.
    """
    target = spec.get("target")
    has_objects = isinstance(spec.get("objects"), list) and bool(spec["objects"])
    target_is_local = isinstance(target, dict) and "object_id" in target
    return has_objects and target_is_local


def resolve_spec(args, out_dir: Path) -> Dict[str, Any]:
    """Return a task spec, from a file or from a natural-language request."""
    if args.spec:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if looks_like_scene_spec(spec):
            from scene_spec import parse_spec
            from spec_convert import scene_to_task

            parsed = parse_spec(spec)
            task = scene_to_task(parsed, drone_name=args.vehicle)
            task.setdefault("source", {})["resolved_from"] = str(args.spec)
            (out_dir / "scene_spec.json").write_text(
                json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return {"spec": task, "origin": f"file:{args.spec} (scene spec converted)"}

        spec.setdefault("source", {})["resolved_from"] = str(args.spec)
        return {"spec": spec, "origin": f"file:{args.spec}"}

    if not args.request:
        raise ValueError("either --spec or --request is required")

    import llm_compiler
    from scene_spec import parse_spec
    from spec_convert import scene_to_task

    if args.offline:
        scene_spec_dict = llm_compiler.template_spec(args.request)
    else:
        from llm_env import resolve_config

        config = resolve_config()
        if not config.configured:
            raise RuntimeError("no LLM_API_KEY configured; use --offline or --spec")
        scene_spec = llm_compiler.compile_request(
            args.request,
            base_url=config.base_url,
            api_key=config.api_key,
            model=config.model,
            max_attempts=args.max_attempts,
            # On a real map the pure-geometry verifier cannot see the map's own
            # buildings, so in-loop verification would reject valid scenes.
            verify_geometry=False,
        )
        scene_spec_dict = llm_compiler.spec_to_dict(scene_spec)

    parsed = parse_spec(scene_spec_dict)
    task = scene_to_task(parsed, drone_name=args.vehicle)
    (out_dir / "scene_spec.json").write_text(
        json.dumps(scene_spec_dict, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"spec": task, "origin": "offline-template" if args.offline else "llm"}


def make_client(host: str, port: int):
    import airsim

    client = airsim.MultirotorClient(ip=host, port=port)
    client.confirmConnection()
    return client


def capture_stage(spec: Dict[str, Any], client, cameras: Sequence[str],
                  out_dir: Path) -> Dict[str, Any]:
    """Photograph the target from two vantage points."""
    import airsim

    target = spec["target"]["position"]
    vehicle = spec.get("drone_name", "Drone_1")

    def yaw_towards(origin: Dict[str, float], goal: Dict[str, float]) -> float:
        north = goal["x"] - origin["x"]
        east = goal["y"] - origin["y"]
        return math.degrees(math.atan2(east, north))     # NED: 0 = north, clockwise

    # Capture temporarily moves the vehicle. Restore the simulator pose before
    # the flight stage, otherwise navigation would start from the last camera
    # pose instead of the configured AirSim start position.
    original_pose = client.simGetVehiclePose(vehicle_name=vehicle)
    start_position = original_pose.position
    start = {"x": float(start_position.x_val),
             "y": float(start_position.y_val),
             "z": float(start_position.z_val)}

    # Both views use the real AirSim start position. The second view changes
    # only yaw, so image capture cannot teleport the vehicle into a building
    # while trying to stand beside the generated target.
    poses = [
        ("01_start_view", dict(start)),
        ("02_target_direction_view", dict(start)),
    ]

    written: List[Dict[str, Any]] = []
    try:
        for label, pose in poses:
            yaw = math.radians(yaw_towards(pose, target))
            client.simSetVehiclePose(
                airsim.Pose(airsim.Vector3r(pose["x"], pose["y"], pose["z"]),
                            airsim.to_quaternion(0.0, 0.0, yaw)),
                ignore_collision=True, vehicle_name=vehicle,
            )
            requests = [
                airsim.ImageRequest(camera, airsim.ImageType.Scene, False, True)
                for camera in cameras
            ]
            responses = client.simGetImages(requests, vehicle_name=vehicle)
            shot_dir = out_dir / "images" / label
            shot_dir.mkdir(parents=True, exist_ok=True)
            for camera, response in zip(cameras, responses):
                if response is None or len(response.image_data_uint8) == 0:
                    LOG.warning("[%s] camera %s returned nothing", label, camera)
                    continue
                path = shot_dir / f"{camera}.png"
                airsim.write_file(str(path), response.image_data_uint8)
                written.append({"label": label, "camera": camera, "path": str(path)})
    finally:
        client.simSetVehiclePose(original_pose, ignore_collision=True,
                                 vehicle_name=vehicle)

    if not written:
        raise RuntimeError("no camera returned an image")
    return {"images": written, "count": len(written)}


def evaluate_stage(out_dir: Path) -> Dict[str, Any]:
    """Aggregate the flight result into a small metrics block."""
    path = out_dir / "evaluation.json"
    if not path.is_file():
        raise FileNotFoundError(f"no evaluation.json at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))

    metrics: Dict[str, Any] = {
        "success": data.get("status") == "passed",
        "target_distance_m": data.get("target_distance"),
        "distance_limit_m": data.get("distance_limit_m"),
        "collision": data.get("collision"),
        "collision_object": data.get("collision_object", ""),
        "path_length_m": data.get("path_length_m"),
        "flight_seconds": data.get("flight_seconds"),
        "waypoints_reached": data.get("waypoints_reached"),
        "route_checks_failed": [
            check["check"] for check in data.get("checks", [])
            if check.get("status") == "failed"
        ],
    }

    route = data.get("route") or []
    target = (data.get("target") or {}).get("position")
    if route and target and data.get("path_length_m"):
        straight = math.dist(
            (float(route[0].get("x", 0)), float(route[0].get("y", 0)), float(route[0].get("z", 0))),
            (float(target["x"]), float(target["y"]), float(target["z"])),
        )
        if straight > 1e-6:
            metrics["straight_line_m"] = round(straight, 2)
            metrics["path_efficiency"] = round(straight / float(data["path_length_m"]), 3)

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # A completed evaluation stage is different from a successful task.  The
    # pipeline summary must expose collision, timeout, and preflight rejection
    # as failures instead of reporting every returned JSON as PASS.
    if not metrics["success"]:
        reason = data.get("error") or data.get("status") or "task failed"
        raise RuntimeError(f"navigation task failed: {reason}")
    return metrics


def scan_occupancy(client, out_dir: Path) -> Dict[str, Any]:
    """Scan the scene and park the model for later stages."""
    model = collect(client)
    (out_dir / "occupancy.json").write_text(
        json.dumps(model.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = model.summary()
    if summary["entities"] == 0:
        raise RuntimeError("occupancy scan found no physical entities; check filters")
    _OCCUPANCY["model"] = model
    return summary


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="One entry point: spec -> validate -> place -> capture -> fly -> score",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--spec", default="", help="task spec JSON file")
    source.add_argument("--request", default="", help="natural-language request")

    parser.add_argument("--offline", action="store_true",
                        help="use the deterministic template instead of the model")
    parser.add_argument("--scene-profile", default="",
                        help="profile JSON from tools/onboard_scene.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--clearance", type=float, default=1.0,
                        help="extra margin when testing free space, metres")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true",
                        help="stop after validation; do not touch the simulator")
    parser.add_argument("--no-place", action="store_true")
    parser.add_argument("--no-capture", action="store_true")
    parser.add_argument("--no-fly", action="store_true")
    parser.add_argument("--skip-route-check", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    out_dir = args.out or (Path("runs") / f"pipeline_{utc_stamp()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "pipeline.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(file_handler)

    pipe = Pipeline("llm_scene_navigation", out_dir)
    LOG.info("output directory: %s", out_dir)

    # ---- optional scene profile: cameras, asset whitelist, port, vehicle ----
    cameras: Sequence[str] = DEFAULT_CAMERAS
    allowed_assets: Optional[Sequence[str]] = None
    if args.scene_profile:
        import scene_profile

        try:
            profile = scene_profile.load(args.scene_profile)
            allowed_assets = profile.assets or None
            cameras = list(profile.pick_capture_cameras()) or list(DEFAULT_CAMERAS)
            if args.port == parser.get_default("port"):
                args.port = profile.port
            if args.vehicle == parser.get_default("vehicle") and profile.vehicle:
                args.vehicle = profile.vehicle
            LOG.info(
                "scene profile %s: port %s, %d assets, cameras %s",
                profile.scene_id, args.port, profile.asset_count, list(cameras),
            )
        except Exception as exc:  # noqa: BLE001
            LOG.warning("cannot load scene profile (%s); continuing without it", exc)

    later_stages = ("connect", "occupancy", "place", "capture", "fly", "evaluate")

    # ---- 1. spec ----
    spec_result = pipe.stage("spec", lambda: resolve_spec(args, out_dir))
    if not spec_result.ok:
        for name in later_stages:
            pipe.skip(name, "spec stage failed")
        pipe.write()
        pipe.print_summary()
        return 1
    spec = spec_result.payload["spec"]
    (out_dir / "task_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 2. validate ----
    def do_validate() -> Dict[str, Any]:
        # Asset whitelist policy:
        #   profile given -> validate against the scene's real asset list
        #   no profile    -> structural checks only; the placement stage is the
        #                    real gate, since without a profile there is no way
        #                    to know what the scene exposes
        whitelist = allowed_assets if allowed_assets else _assets_in(spec)
        errors = validate(spec, whitelist)
        if errors:
            raise ValueError("; ".join(errors))
        return {
            "errors": [],
            "assets_allowed": "scene-profile" if allowed_assets else "structural-only",
            "objects": 1 + len(spec.get("obstacles", [])),
            "waypoints": len(spec.get("waypoints", [])),
        }

    validate_result = pipe.stage("validate", do_validate)
    if not validate_result.ok:
        for name in later_stages:
            pipe.skip(name, "spec validation failed")
        pipe.write()
        pipe.print_summary()
        return 1

    if args.dry_run:
        for name in later_stages:
            pipe.skip(name, "--dry-run")
        pipe.write()
        pipe.print_summary()
        return 0

    # ---- 3. connect ----
    connect_result = pipe.stage("connect", lambda: _connect(args))
    if not connect_result.ok:
        for name in later_stages[1:]:
            pipe.skip(name, "cannot connect to AirSim")
        pipe.write()
        pipe.print_summary()
        return 1
    client = _CLIENT["client"]

    # ---- 4. occupancy ----
    occupancy_result = pipe.stage("occupancy", lambda: scan_occupancy(client, out_dir))
    if not occupancy_result.ok:
        for name in later_stages[2:]:
            pipe.skip(name, "occupancy scan failed")
        pipe.write()
        pipe.print_summary()
        return 1
    occupancy = _OCCUPANCY["model"]

    # ---- 5. place ----
    if args.no_place:
        pipe.skip("place", "--no-place")
    else:
        import scene_builder

        place_result = pipe.stage(
            "place",
            lambda: scene_builder.build_scene(
                spec, client, out_dir,
                extra_clearance=args.clearance,
                allowed_assets=allowed_assets,
                occupancy=occupancy,
            ),
        )
        if not place_result.ok:
            for name in ("capture", "fly", "evaluate"):
                pipe.skip(name, "scene placement failed")
            pipe.write()
            pipe.print_summary()
            return 1

    # ---- 6. capture (non-fatal) ----
    if args.no_capture:
        pipe.skip("capture", "--no-capture")
    else:
        pipe.stage("capture", lambda: capture_stage(spec, client, cameras, out_dir))

    # ---- 7. fly ----
    if args.no_fly:
        pipe.skip("fly", "--no-fly")
        pipe.skip("evaluate", "--no-fly")
        pipe.write()
        pipe.print_summary()
        return 0 if not pipe.failed_stages() else 1

    import navigation_task

    generated_path = out_dir / "generated_objects.json"

    def do_fly() -> Dict[str, Any]:
        payload = json.loads(generated_path.read_text(encoding="utf-8"))
        return navigation_task.run_task(
            payload, client,
            vehicle=args.vehicle, speed=args.speed, timeout=args.timeout,
            occupancy=occupancy, extra_clearance=args.clearance,
            check_route_first=not args.skip_route_check, out_dir=out_dir,
        )

    fly_result = pipe.stage("fly", do_fly)
    if not fly_result.ok:
        pipe.skip("evaluate", "flight stage failed")
    else:
        pipe.stage("evaluate", lambda: evaluate_stage(out_dir))

    summary_path = pipe.write()
    pipe.print_summary()
    print(f"\nartifacts: {out_dir}")
    print(f"summary  : {summary_path}")
    print(f"log      : {log_file}")
    return 0 if not pipe.failed_stages() else 1


def _assets_in(spec: Dict[str, Any]) -> List[str]:
    """Every asset the spec references, used to skip the primitive whitelist.

    Without a scene profile there is no way to know what the scene exposes, so
    structural checks run and the placement stage becomes the real gate (it
    fails with the asset name if the simulator cannot spawn it).
    """
    names = {str((spec.get("target") or {}).get("asset", ""))}
    for obstacle in spec.get("obstacles", []) or []:
        names.add(str(obstacle.get("asset", "")))
    names.discard("")
    return sorted(names)


def _connect(args) -> Dict[str, Any]:
    """Connect and return only plain data; the client is parked in _CLIENT."""
    client = make_client(args.host, args.port)
    vehicles = [str(v) for v in client.listVehicles()]
    _CLIENT["client"] = client
    return {"host": args.host, "port": args.port, "vehicles": vehicles}


if __name__ == "__main__":
    sys.exit(main())
