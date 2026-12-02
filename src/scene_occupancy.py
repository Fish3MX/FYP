#!/usr/bin/env python3
"""Occupancy model of a live AirSim scene.

Why this exists
---------------
Earlier versions estimated obstacle size from `simGetObjectScale()`, which is a
transform scale rather than a mesh bounding box. That is a weak estimate, but it
is the best one AirSim exposes cheaply, so the honest approach is to use it
*conservatively* and to say so in the report.

Everything here works on NED coordinates, because that is what AirSim returns.
Converting to ENU happens only in the specification layer.

The client is duck-typed: any object exposing `simListSceneObjects`,
`simGetObjectPose` and `simGetObjectScale` works, which keeps this module
testable without a simulator.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Names that plausibly represent physical obstacles.
INCLUDE_PATTERN = re.compile(
    r"Building|Wall|Road|Bin|Tree|Rock|Fence|Barrier|Pillar|Column|House|"
    r"Facade|Roof|Floor|Stair|Balcony|Metro|Sign|Pole|Bench|Crate|Rubble|Car",
    re.I,
)

# Names that must never be treated as obstacles: lights, cameras, sky,
# reflection captures, post-process volumes, navigation data, ground tiles.
IGNORE_PATTERN = re.compile(
    r"Drone|Camera|Light|Sky|Sun|Weather|AirSim|GroundModule|ReflectionCapture|"
    r"PostProcess|NavMesh|Volume|WorldSettings|Landscape|Fog|ExponentialHeight|"
    r"SkyAtmosphere|PlayerStart|TargetPoint|Billboard|Arrow|TextRender|"
    r"SphereReflection|PlanarReflection|InstancedFoliage",
    re.I,
)

# Conservative defaults. A scale of 1 is assumed to span about 2 m; anything
# smaller is still given MIN_RADIUS so nothing is treated as a point.
MIN_RADIUS_M = 2.0
SCALE_TO_RADIUS = 2.0


@dataclass
class Entity:
    """One scene object that could block flight."""

    name: str
    north: float
    east: float
    down: float
    scale_x: float
    scale_y: float
    scale_z: float
    radius_x: float
    radius_y: float

    def blocks(self, north: float, east: float, extra: float = 0.0) -> bool:
        """Elliptical horizontal test with an extra clearance margin."""
        dx = (north - self.north) / (self.radius_x + extra)
        dy = (east - self.east) / (self.radius_y + extra)
        return dx * dx + dy * dy < 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "position_ned": {"x": self.north, "y": self.east, "z": self.down},
            "scale": {"x": self.scale_x, "y": self.scale_y, "z": self.scale_z},
            "radius_m": {"x": round(self.radius_x, 2), "y": round(self.radius_y, 2)},
        }


@dataclass
class OccupancyModel:
    """Blocked space in the horizontal plane plus bookkeeping about the query."""

    entities: List[Entity] = field(default_factory=list)
    scanned_names: int = 0
    queried: int = 0
    skipped_by_name: int = 0
    query_failures: int = 0
    truncated: bool = False

    # ---------- queries ----------
    def blockers(self, north: float, east: float, extra: float = 0.0) -> List[Entity]:
        return [e for e in self.entities if e.blocks(north, east, extra)]

    def is_free(self, north: float, east: float, extra: float = 0.0) -> bool:
        return not self.blockers(north, east, extra)

    def nearest_free(
        self,
        north: float,
        east: float,
        extra: float = 0.0,
        step: float = 2.0,
        max_ring: int = 20,
    ) -> Tuple[float, float, int, bool]:
        """Spiral outward for a free point.

        Returns (north, east, ring, found). Ring 0 means the request was free.
        """
        if self.is_free(north, east, extra):
            return north, east, 0, True

        for ring in range(1, max_ring + 1):
            radius = ring * step
            # Perimeter of the ring, sampled at roughly one step.
            samples = max(8, int(2 * math.pi * radius / step))
            for index in range(samples):
                angle = 2 * math.pi * index / samples
                cand_n = north + radius * math.cos(angle)
                cand_e = east + radius * math.sin(angle)
                if self.is_free(cand_n, cand_e, extra):
                    return cand_n, cand_e, ring, True
        return north, east, max_ring, False

    def segment_clear(
        self,
        start: Sequence[float],
        end: Sequence[float],
        extra: float = 0.0,
        sample_step: float = 1.0,
    ) -> Tuple[bool, Optional[Entity], Tuple[float, float]]:
        """Is the straight horizontal segment free of blockers?

        Returns (clear, first_blocker, first_blocking_point).
        """
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        steps = max(1, int(length / max(sample_step, 0.25)))

        for index in range(steps + 1):
            t = index / steps
            n = start[0] + dx * t
            e = start[1] + dy * t
            hits = self.blockers(n, e, extra)
            if hits:
                return False, hits[0], (n, e)
        return True, None, (end[0], end[1])

    # ---------- reporting ----------
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        if not self.entities:
            return {}
        norths = [e.north for e in self.entities]
        easts = [e.east for e in self.entities]
        return {
            "north": (min(norths), max(norths)),
            "east": (min(easts), max(easts)),
        }

    def summary(self) -> Dict[str, Any]:
        bounds = self.bounds()
        return {
            "entities": len(self.entities),
            "scanned_names": self.scanned_names,
            "queried": self.queried,
            "skipped_by_name": self.skipped_by_name,
            "query_failures": self.query_failures,
            "truncated": self.truncated,
            "bounds_ned": {k: list(v) for k, v in bounds.items()},
            "note": (
                "radii come from simGetObjectScale, not mesh bounds; they are "
                "deliberately conservative and may overestimate small props"
            ),
        }

    def to_dict(self, limit: int = 400) -> Dict[str, Any]:
        return {
            "summary": self.summary(),
            "entities": [e.to_dict() for e in self.entities[:limit]],
            "entities_truncated": len(self.entities) > limit,
        }


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def collect(
    client: Any,
    include: Optional[re.Pattern] = None,
    ignore: Optional[re.Pattern] = None,
    max_query: int = 1500,
) -> OccupancyModel:
    """Read the scene and build the occupancy model.

    Only names matching `include` are queried, because a city map contains
    thousands of helper actors and a pose query per actor is slow.
    """
    include = include or INCLUDE_PATTERN
    ignore = ignore or IGNORE_PATTERN

    model = OccupancyModel()
    names = list(client.simListSceneObjects(".*"))
    model.scanned_names = len(names)

    for name in names:
        if ignore.search(name) or not include.search(name):
            model.skipped_by_name += 1
            continue
        if model.queried >= max_query:
            model.truncated = True
            break
        try:
            pose = client.simGetObjectPose(name)
            scale = client.simGetObjectScale(name)
        except Exception:  # noqa: BLE001 - one bad actor must not stop the scan
            model.query_failures += 1
            continue

        model.queried += 1
        sx = abs(float(scale.x_val))
        sy = abs(float(scale.y_val))
        sz = abs(float(scale.z_val))
        model.entities.append(
            Entity(
                name=name,
                north=float(pose.position.x_val),
                east=float(pose.position.y_val),
                down=float(pose.position.z_val),
                scale_x=sx,
                scale_y=sy,
                scale_z=sz,
                radius_x=max(MIN_RADIUS_M, sx * SCALE_TO_RADIUS),
                radius_y=max(MIN_RADIUS_M, sy * SCALE_TO_RADIUS),
            )
        )
    return model


def register_spawned(model: OccupancyModel, name: str, north: float, east: float,
                     down: float, radius: float) -> None:
    """Add a freshly spawned object so later queries see it as an obstacle."""
    model.entities.append(
        Entity(
            name=name, north=north, east=east, down=down,
            scale_x=radius / SCALE_TO_RADIUS, scale_y=radius / SCALE_TO_RADIUS,
            scale_z=1.0, radius_x=max(MIN_RADIUS_M, radius),
            radius_y=max(MIN_RADIUS_M, radius),
        )
    )