#!/usr/bin/env python3
"""Convert a semantic scene spec into the pipeline's task spec.

Two formats exist in this project and they serve different masters:

* the **scene spec** (`scene_spec.SceneSpec`) is what the language model writes:
  objects with ENU positions relative to an origin, roles, and requirement
  assertions. It is rich and geometric.
* the **task spec** (`scripts/task_spec.py`) is what the flight stage consumes:
  one target, some obstacles, a list of waypoints, and a success radius. It is
  flat and expressed in absolute NED, because that is what AirSim returns.

Keeping both is fine as long as exactly one module converts between them. This
is that module: everything above the flight layer may speak scene specs, the
flight layer only ever sees task specs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from scene_spec import SceneSpec

# Roles that should become obstacles rather than the target.
OBSTACLE_ROLES = ("structure", "prop", "hazard")


def enu_to_ned(x: float, y: float, z: float) -> Dict[str, float]:
    """ENU metres (x=east, y=north, z=up) -> NED metres (x=north, y=east, z=down)."""
    return {"x": float(y), "y": float(x), "z": -float(z)}


def scene_to_task(
    spec: SceneSpec,
    *,
    drone_name: str = "Drone_1",
    waypoints: Optional[Sequence[Sequence[float]]] = None,
    success_radius: Optional[float] = None,
    max_duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a task spec from a scene spec.

    Positions in the scene spec are local to `origin`; the task spec needs world
    NED, so every point is translated by the origin and then converted.

    `waypoints`, if given, are **local ENU** points. When omitted the route is
    simply start -> target, which is the honest default: the flight stage checks
    that straight line and refuses to fly it if it is blocked.
    """
    if spec.target is None:
        raise ValueError("scene spec has no target")

    target_obj = spec.object_by_id(spec.target.object_id)
    if target_obj is None:
        raise ValueError(f"target object '{spec.target.object_id}' not found")

    def world_ned(local_enu: Sequence[float]) -> Dict[str, float]:
        wx, wy, wz = spec.world_point_enu(local_enu)
        return enu_to_ned(wx, wy, wz)

    target = {
        "asset": target_obj.asset,
        "position": world_ned(target_obj.pos),
        "scale": {
            "x": float(target_obj.scale[0]),
            "y": float(target_obj.scale[1]),
            "z": float(target_obj.scale[2]),
        },
        "physics_enabled": bool(target_obj.physics),
        "role": "target",
        "object_id": target_obj.id,
    }

    obstacles: List[Dict[str, Any]] = []
    for obj in spec.objects:
        if obj.id == target_obj.id:
            continue
        if obj.role not in OBSTACLE_ROLES:
            continue
        obstacles.append(
            {
                "asset": obj.asset,
                "position": world_ned(obj.pos),
                "scale": {
                    "x": float(obj.scale[0]),
                    "y": float(obj.scale[1]),
                    "z": float(obj.scale[2]),
                },
                "physics_enabled": bool(obj.physics),
                "role": obj.role,
                "object_id": obj.id,
            }
        )

    start_ned = world_ned(spec.spawn.pos) if spec.spawn else dict(target["position"])
    if waypoints:
        route = [world_ned(point) for point in waypoints]
        route.append(dict(target["position"]))
    else:
        route = [start_ned, dict(target["position"])]

    if success_radius is None:
        success_radius = spec.target.landing_radius_m
    if max_duration_s is None:
        for requirement in spec.requirements:
            if requirement.get("kind") == "max_time_s":
                max_duration_s = float(requirement.get("value", 0) or 0) or None

    return {
        "instruction": spec.instruction,
        "drone_name": drone_name,
        "start": start_ned,
        "target": target,
        "obstacles": obstacles,
        "waypoints": route,
        "success_condition": {
            "target_distance_m": float(success_radius),
            "max_duration_s": max_duration_s,
        },
        "source": {
            "scene_spec_name": spec.name,
            "seed": spec.seed,
            "origin_enu": list(spec.origin),
            "object_count": len(spec.objects),
            "converted_from": "scene_spec",
        },
    }


def task_to_scene_dict(task: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort inverse, for verification or debugging.

    Only the target and obstacles are recoverable: a task spec carries no roles,
    no requirements and no origin, so this produces a scene spec with origin at
    zero and every object expressed as an absolute ENU position.
    """
    def ned_to_enu(position: Dict[str, float]) -> List[float]:
        return [position["y"], position["x"], -position["z"]]

    objects = []
    target = task.get("target") or {}
    if target:
        objects.append({
            "id": target.get("object_id", "target"),
            "asset": target["asset"],
            "pos": ned_to_enu(target["position"]),
            "scale": [target.get("scale", {}).get(k, 1.0) for k in ("x", "y", "z")],
            "physics": bool(target.get("physics_enabled", False)),
            "role": "target",
        })
    for index, obstacle in enumerate(task.get("obstacles", [])):
        objects.append({
            "id": obstacle.get("object_id", f"obstacle_{index}"),
            "asset": obstacle["asset"],
            "pos": ned_to_enu(obstacle["position"]),
            "scale": [obstacle.get("scale", {}).get(k, 1.0) for k in ("x", "y", "z")],
            "physics": bool(obstacle.get("physics_enabled", False)),
            "role": obstacle.get("role", "prop"),
        })

    return {
        "version": "0.1",
        "name": task.get("source", {}).get("scene_spec_name", "converted"),
        "seed": int(task.get("source", {}).get("seed", 0) or 0),
        "origin": [0.0, 0.0, 0.0],
        "objects": objects,
        "target": {"object_id": objects[0]["id"] if objects else "target",
                   "landing_radius_m": float(
                       task.get("success_condition", {}).get("target_distance_m", 4.0))},
        "spawn": {"pos": ned_to_enu(task["start"]), "yaw_deg": 0.0},
        "requirements": [],
        "instruction": task.get("instruction", ""),
    }