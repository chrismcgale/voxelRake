#!/usr/bin/env python3
"""Tests of the measures in weather.py, on synthetic records with a known motion.

python3 tools/test_weather.py
"""

import unittest

import numpy as np
from weather import analyse, failures, make_reference, rotation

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
