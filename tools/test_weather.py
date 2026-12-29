#!/usr/bin/env python3
"""Tests of weather.py and score_odometry.py, on synthetic records with a known motion.

python3 tools/test_weather.py
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from poses import rotation
from score_odometry import score
from weather import analyse, failures, make_reference

HEIGHT = 2.1  # metres from the road to the sensor


def drive(scans: int, seed: int, snow: int = 0, sink: float = 0.0) -> tuple[list[dict], dict]:
    """A car that turns and moves between 40 fixed objects. Each scan has `snow` clusters that are
    in no other scan, and the plane is `sink` metres too low."""
    random = np.random.default_rng(seed)
    objects = np.column_stack([random.uniform(-25, 25, (40, 2)), np.full(40, 0.8)])
    records, poses = [], {}
    for k in range(scans):
        time = 1_000_000 + 100_000 * k
        turn = rotation(*random.normal(0, 0.03, 2), 0.4 + 0.02 * k)
        position = np.array([1.2 * k, 0.4 * k, HEIGHT])
        poses[time] = (turn, position)
        centres = (objects - position) @ turn
        flakes = np.column_stack(
            [random.uniform(-12, 12, (snow, 2)), random.uniform(-1.8, -1.2, snow)]
        )
        boxes = [[*c, 1, 1, 1, 0, 50] for c in np.vstack([centres, flakes]).tolist()]
        normal = turn.T @ [0, 0, 1]
        plane = [*normal.tolist(), HEIGHT + sink]
        records.append(
            {"scan": f"{time}.bin", "ground": plane, "inliers": 900, "voxels": 1000, "boxes": boxes}
        )
    return records, poses


def odometry_score(scale: float) -> dict:
    """The score of a path of 900 m that has the correct shape and a wrong scale."""
    poses, lines = {}, []
    first = None
    for k in range(900):
        pose = np.eye(4)
        pose[:3, :3] = rotation(0.01 * np.sin(k), 0, 0.002 * k)
        pose[:3, 3] = [500 * np.sin(0.002 * k), 500 * (1 - np.cos(0.002 * k)), 0]
        poses[k] = (pose[:3, :3], pose[:3, 3])
        first = pose if first is None else first
        found = np.linalg.inv(first) @ pose
        found[:3, 3] *= scale
        lines.append(json.dumps({"scan": str(k), "pose": found[:3].ravel().tolist(), "tracked": 1}))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "result.jsonl"
        path.write_text("\n".join(lines))
        return score(poses, path)


class OdometryScoreTest(unittest.TestCase):
    def test_a_correct_path_has_no_error(self):
        result = odometry_score(1.0)
        self.assertLess(result["100_to_800m"]["shift_percent"], 1e-3)
        self.assertLess(result["100_to_800m"]["turn_deg_per_100m"], 1e-3)
        self.assertLess(result["end_error_m"], 1e-3)

    def test_a_scale_error_of_2_percent_gives_2_percent(self):
        result = odometry_score(1.02)
        self.assertAlmostEqual(result["10m"]["shift_percent"], 2.0, places=2)
        # The chord of a curve is shorter than its length.
        self.assertGreater(result["100_to_800m"]["shift_percent"], 1.8)
        self.assertLess(result["100_to_800m"]["shift_percent"], 2.0)


class WeatherTest(unittest.TestCase):
    def test_static_objects_repeat_and_the_plane_does_not_turn(self):
        rows = analyse(*drive(30, 1))
        self.assertTrue(all(r["repeated"] == r["clusters"] > 0 for r in rows[:-1]))
        self.assertLess(max(r["turn"] for r in rows[:-1]), 1e-6)
        self.assertIsNone(rows[-1]["turn"])  # it has no next scan
        self.assertTrue(all(r["height"] == HEIGHT for r in rows))

    def test_snow_is_counted_and_fails(self):
        reference = make_reference(analyse(*drive(30, 1)))
        rows = analyse(*drive(30, 2, snow=60))[:-1]
        # A few flakes are within 0.5 m of a cluster of the next scan by chance.
        self.assertGreater(np.mean([r["near_single"] for r in rows]), 45)
        self.assertTrue(all("objects: not repeated" in failures(r, reference) for r in rows))

    def test_a_wrong_height_and_a_missing_plane_fail(self):
        reference = make_reference(analyse(*drive(30, 1)))
        for row in analyse(*drive(5, 3, sink=0.4)):
            self.assertIn("ground: height", failures(row, reference))
        for row in analyse(*drive(5, 3, sink=0.2)):
            self.assertNotIn("ground: height", failures(row, reference))
        records, poses = drive(3, 4)
        records[1]["inliers"] = 0
        rows = analyse(records, poses)
        self.assertEqual(failures(rows[1], reference), ["ground: no plane"])
        self.assertIsNone(rows[0]["clusters"])  # no comparison with a scan that has no plane

    def test_a_plane_that_turns_fails(self):
        reference = make_reference(analyse(*drive(30, 1)))
        records, poses = drive(3, 5)
        normal = rotation(np.radians(4), 0, 0) @ records[1]["ground"][:3]
        records[1]["ground"][:3] = normal.tolist()
        rows = analyse(records, poses)
        self.assertAlmostEqual(rows[0]["turn"], 4, places=2)
        self.assertIn("ground: turn", failures(rows[0], reference))

    def test_missing_scans_missing_poses_and_errors(self):
        records, poses = drive(6, 6)
        del poses[int(records[4]["scan"][:-4])]
        records[2] = {"scan": records[2]["scan"], "error": "capacity"}
        rows = analyse(records, poses)
        reference = make_reference(analyse(*drive(30, 1)))
        self.assertEqual(failures(rows[2], reference), ["detector: capacity"])
        self.assertEqual([r["turn"] is None for r in rows], [False, True, True, True, True, True])


if __name__ == "__main__":
    unittest.main()
