#!/usr/bin/env python3
"""Tests for the unified pipeline pieces.

Everything here runs without a simulator: the occupancy model is driven by a
stub client, the stage runner is driven by functions that raise on purpose, and
the spec conversion is pure arithmetic.

What is being protected
-----------------------
* occupancy filtering: lights and cameras must never count as obstacles
* free-space queries and the outward search
* stage isolation: one failing stage must not raise, and must be reported
* scene-spec -> task-spec conversion, including the ENU to NED flip
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import scene_occupancy  # noqa: E402
import spec_convert  # noqa: E402
import task_spec  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from scene_spec import parse_spec  # noqa: E402


# --------------------------------------------------------------------------- #
# Stub client
# --------------------------------------------------------------------------- #
class _Vector:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x_val, self.y_val, self.z_val = x, y, z


class _Pose:
    def __init__(self, position: _Vector) -> None:
        self.position = position


class StubClient:
    """Minimal AirSim surface used by the occupancy model."""

    def __init__(self, objects: dict) -> None:
        self._objects = objects

    def simListSceneObjects(self, pattern: str = ".*"):
        return list(self._objects)

    def simGetObjectPose(self, name: str) -> _Pose:
        north, east, down = self._objects[name]
        return _Pose(_Vector(north, east, down))

    def simGetObjectScale(self, name: str) -> _Vector:
        return _Vector(5.0, 5.0, 5.0)


def scene_spec_dict() -> dict:
    return {
        "version": "0.1",
        "name": "unit_task",
        "seed": 7,
        "origin": [10.0, 0.0, 0.0],
        "objects": [
            {"id": "goal", "asset": "Cube", "pos": [0.0, 5.0, 2.0],
             "scale": [1, 1, 1], "physics": True, "role": "target"},
            {"id": "wall", "asset": "Cube", "pos": [0.0, 0.0, 1.0],
             "scale": [4, 0.2, 3], "physics": True, "role": "structure"},
        ],
        "target": {"object_id": "goal", "landing_radius_m": 3.0},
        "spawn": {"pos": [-10.0, 0.0, 5.0], "yaw_deg": 0.0},
        "requirements": [{"kind": "max_time_s", "value": 120}],
        "instruction": "fly to the box",
    }


# --------------------------------------------------------------------------- #
# Occupancy
# --------------------------------------------------------------------------- #
class TestOccupancy(unittest.TestCase):
    def setUp(self) -> None:
        self.client = StubClient({
            "Building_A": (0.0, 0.0, 0.0),
            "PointLight_1": (0.0, 0.0, 0.0),      # must be ignored
            "Building_B": (100.0, 0.0, 0.0),
        })
        self.model = scene_occupancy.collect(self.client)

    def test_ignores_lights_and_keeps_buildings(self) -> None:
        names = [e.name for e in self.model.entities]
        self.assertIn("Building_A", names)
        self.assertIn("Building_B", names)
        self.assertNotIn("PointLight_1", names)
        self.assertEqual(self.model.skipped_by_name, 1)

    def test_blocked_and_free_queries(self) -> None:
        self.assertFalse(self.model.is_free(0.0, 0.0))
        self.assertTrue(self.model.is_free(50.0, 50.0))

    def test_nearest_free_moves_outward(self) -> None:
        north, east, ring, found = self.model.nearest_free(0.0, 0.0, step=2.0)
        self.assertTrue(found)
        self.assertGreaterEqual(ring, 1)
        self.assertTrue(self.model.is_free(north, east))

    def test_nearest_free_reports_failure(self) -> None:
        # Every point within one ring is covered by a huge entity.
        model = scene_occupancy.OccupancyModel()
        model.entities.append(scene_occupancy.Entity(
            name="Mega", north=0.0, east=0.0, down=0.0,
            scale_x=100.0, scale_y=100.0, scale_z=10.0,
            radius_x=200.0, radius_y=200.0,
        ))
        _, _, _, found = model.nearest_free(0.0, 0.0, step=2.0, max_ring=3)
        self.assertFalse(found)

    def test_segment_clear_detects_blocker(self) -> None:
        clear, blocker, _ = self.model.segment_clear((0.0, 0.0), (200.0, 0.0))
        self.assertFalse(clear)
        self.assertIsNotNone(blocker)

    def test_segment_clear_when_empty(self) -> None:
        clear, blocker, _ = self.model.segment_clear((50.0, 50.0), (60.0, 60.0))
        self.assertTrue(clear)
        self.assertIsNone(blocker)

    def test_summary_is_serialisable(self) -> None:
        payload = self.model.to_dict()
        json.dumps(payload)          # must not raise
        self.assertIn("summary", payload)


# --------------------------------------------------------------------------- #
# Stage isolation
# --------------------------------------------------------------------------- #
class TestPipelineIsolation(unittest.TestCase):
    def test_failure_is_recorded_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            result = pipe.stage("explode", lambda: (_ for _ in ()).throw(ValueError("boom")))
            self.assertEqual(result.status, "failed")
            self.assertEqual(result.error_type, "ValueError")
            self.assertIn("boom", result.error)
            self.assertIn("Traceback", result.traceback)
            self.assertEqual([s.name for s in pipe.failed_stages()], ["explode"])
            self.assertEqual(pipe.summary()["status"], "failed")

    def test_passing_stage_carries_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            result = pipe.stage("ok", lambda: {"answer": 42})
            self.assertTrue(result.ok)
            self.assertEqual(result.payload["answer"], 42)
            self.assertEqual(pipe.summary()["status"], "passed")

    def test_skip_is_not_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            pipe.skip("later", "prerequisite failed")
            self.assertEqual(pipe.summary()["status"], "passed")
            self.assertEqual(pipe.stages[0].status, "skipped")

    def test_records_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            pipe.stage("a", lambda: {})
            pipe.stage("b", lambda: (_ for _ in ()).throw(RuntimeError("nope")))
            path = pipe.write()
            self.assertTrue(path.is_file())
            self.assertTrue((Path(tmp) / "stages.jsonl").is_file())
            lines = (Path(tmp) / "stages.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["status"], "failed")

    def test_payload_with_live_object_does_not_break_logging(self) -> None:
        """A stage returning a client must not kill the run at write time.

        Regression: the connect stage returned the AirSim client, and
        json.dumps raised TypeError *after* the stage had passed.
        """

        class Live:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            result = pipe.stage("connect", lambda: {"client": Live(), "port": 30001})
            self.assertTrue(result.ok)
            pipe.write()
            lines = (Path(tmp) / "stages.jsonl").read_text(encoding="utf-8").strip().splitlines()
            record = json.loads(lines[0])
            self.assertEqual(record["status"], "passed")
            self.assertEqual(record["payload"]["port"], 30001)
            self.assertIn("Live", record["payload"]["client"])

    def test_summary_survives_nested_unserialisable_payloads(self) -> None:
        class ArrayLike:
            """Stands in for a numpy array without importing numpy."""

            def tolist(self):
                return [0.0, 0.0, 0.0]

        with tempfile.TemporaryDirectory() as tmp:
            pipe = Pipeline("unit", Path(tmp))
            pipe.stage("metrics", lambda: {
                "array": ArrayLike(),
                "path": Path(tmp),
                "nested": {"set": {1, 2}},
            })
            summary = pipe.summary()
            self.assertEqual(summary["status"], "passed")
            json.dumps(summary)  # must not raise
            self.assertEqual(summary["stages"][0]["payload"]["array"], [0.0, 0.0, 0.0])
            self.assertEqual(summary["stages"][0]["payload"]["nested"]["set"], [1, 2])


# --------------------------------------------------------------------------- #
# Spec conversion
# --------------------------------------------------------------------------- #
class TestSpecConversion(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = parse_spec(scene_spec_dict())
        self.task = spec_convert.scene_to_task(self.spec, drone_name="Drone_1")

    def test_target_is_converted_to_absolute_ned(self) -> None:
        # local ENU (0, 5, 2) + origin (10, 0, 0) = world ENU (10, 5, 2)
        # NED: x = north = 5, y = east = 10, z = -up = -2
        position = self.task["target"]["position"]
        self.assertAlmostEqual(position["x"], 5.0)
        self.assertAlmostEqual(position["y"], 10.0)
        self.assertAlmostEqual(position["z"], -2.0)

    def test_structure_becomes_obstacle(self) -> None:
        self.assertEqual(len(self.task["obstacles"]), 1)
        self.assertEqual(self.task["obstacles"][0]["object_id"], "wall")

    def test_route_starts_at_spawn_and_ends_at_target(self) -> None:
        route = self.task["waypoints"]
        self.assertEqual(len(route), 2)
        # spawn local ENU (-10, 0, 5) + origin (10, 0, 0) -> world (0, 0, 5)
        self.assertAlmostEqual(route[0]["x"], 0.0)
        self.assertAlmostEqual(route[0]["z"], -5.0)
        self.assertEqual(route[-1]["z"], self.task["target"]["position"]["z"])

    def test_success_and_duration_are_carried_over(self) -> None:
        condition = self.task["success_condition"]
        self.assertAlmostEqual(condition["target_distance_m"], 3.0)
        self.assertAlmostEqual(condition["max_duration_s"], 120.0)

    def test_task_spec_validates(self) -> None:
        self.assertEqual(task_spec.validate(self.task), [])

    def test_task_spec_rejects_unknown_asset(self) -> None:
        broken = json.loads(json.dumps(self.task))
        broken["target"]["asset"] = "NotAnAsset"
        self.assertTrue(task_spec.validate(broken))

    def test_round_trip_back_to_scene_spec(self) -> None:
        back = spec_convert.task_to_scene_dict(self.task)
        reparsed = parse_spec(back)
        self.assertEqual(len(reparsed.objects), 2)
        self.assertEqual(reparsed.target.object_id, "goal")


class TestSpecFormatDetection(unittest.TestCase):
    """The entry point must accept both formats without being told which is which."""

    def test_scene_spec_is_detected(self) -> None:
        import main

        self.assertTrue(main.looks_like_scene_spec(scene_spec_dict()))

    def test_task_spec_is_not_mistaken_for_scene_spec(self) -> None:
        import main

        task = spec_convert.scene_to_task(parse_spec(scene_spec_dict()))
        self.assertFalse(main.looks_like_scene_spec(task))

    def test_task_spec_has_no_objects_key(self) -> None:
        task = spec_convert.scene_to_task(parse_spec(scene_spec_dict()))
        self.assertNotIn("objects", task)
        self.assertIn("position", task["target"])


if __name__ == "__main__":
    unittest.main(verbosity=2)