"""Tests of the Python module. They need a GPU and NumPy.

ctest --preset release -R Python      with -DVR_PYTHON=ON
"""

import threading
import unittest

import numpy as np
import voxelrake


def street(seed: int = 0) -> np.ndarray:
    """A flat road 2 m below the sensor, and two boxes of 4 m by 2 m by 1.5 m on it."""
    random = np.random.default_rng(seed)
    road = np.column_stack([random.uniform(-40, 40, (60000, 2)), random.normal(-2, 0.02, 60000)])
    parts = [road]
    for x, y in ((10, 5), (-12, -6)):
        car = random.uniform((-2, -1, 0), (2, 1, 1.5), (6000, 3))
        side = random.integers(0, 2, 6000)
        car[side == 0, 1] = -1  # one long side and one short side, as a LiDAR sees them
        car[side == 1, 0] = -2
        parts.append(car + (x, y, -2))
    points = np.vstack(parts).astype(np.float32)
    return np.column_stack([points, np.zeros(len(points), np.float32)])


def assert_same(test: unittest.TestCase, a: dict, b: dict) -> None:
    test.assertEqual(a.keys(), b.keys())
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


class VoxelFilter(unittest.TestCase):
    def test_against_numpy(self):
        scan = street()
        scan[0, 0] = np.nan
        out = voxelrake.VoxelFilter(0.5).run(scan)
        cells = np.floor(scan[1:, :3] / np.float32(0.5)).astype(int)
        unique, inverse, counts = np.unique(
            cells[:, ::-1], axis=0, return_inverse=True, return_counts=True
        )
        self.assertEqual(out["non_finite"], 1)
        np.testing.assert_array_equal(out["counts"], counts)
        for axis in range(3):
            mean = np.bincount(inverse.ravel(), scan[1:, axis].astype(float)) / counts
            np.testing.assert_allclose(out["centroids"][:, axis], mean, atol=1e-5)
        self.assertEqual(len(unique), len(out["centroids"]))

    def test_backends_are_equal(self):
        scan = street()
        gpu = voxelrake.VoxelFilter(0.2).run(scan)
        assert_same(self, gpu, voxelrake.VoxelFilter(0.2, backend="cpu").run(scan))

    def test_array_on_the_gpu(self):
        """The output on the GPU is the input of the next filter, without a copy to the host."""
        first = voxelrake.VoxelFilter(0.1)
        fine = first.run(street())["centroids"]
        second = voxelrake.VoxelFilter(0.5)
        assert_same(self, second.run(first.device_centroids), second.run(fine))
        with self.assertRaises(ValueError):
            voxelrake.VoxelFilter(0.5, backend="cpu").run(first.device_centroids)

    def test_view_keeps_the_filter(self):
        view = voxelrake.VoxelFilter(0.1)
        fine = view.run(street())["centroids"]
        view = view.device_centroids  # now only the view refers to the filter
        out = voxelrake.VoxelFilter(0.5).run(view)
        assert_same(self, out, voxelrake.VoxelFilter(0.5).run(fine))

    def test_output_does_not_change_later(self):
        voxels = voxelrake.VoxelFilter(0.5)
        out = voxels.run(street())["centroids"]
        copy = out.copy()
        voxels.run(street(1))
        np.testing.assert_array_equal(out, copy)

    def test_bad_input(self):
        voxels = voxelrake.VoxelFilter(0.5, max_points=100)
        good = np.zeros((10, 4), np.float32)
        for bad in (good[:, :3], good.astype(float), good[:, ::-1], good.T, None):
            with self.assertRaises(TypeError):
                voxels.run(bad)
        with self.assertRaisesRegex(voxelrake.CapacityError, "101"):
            voxels.run(np.zeros((101, 4), np.float32))
        self.assertEqual(len(voxels.run(good[:0])["centroids"]), 0)
        with self.assertRaises(ValueError):
            voxelrake.VoxelFilter(0)
        with self.assertRaises(ValueError):
            voxelrake.VoxelFilter(0.5, backend="tpu")

    def test_threads(self):
        """One object in four threads: each result is complete and correct."""
        voxels = voxelrake.VoxelFilter(0.2)
        scans = [street(i) for i in range(4)]
        expected = [voxels.run(s) for s in scans]
        wrong = []

        def work(i: int) -> None:
            for _ in range(20):
                out = voxels.run(scans[i])
                if not np.array_equal(out["centroids"], expected[i]["centroids"]):
                    wrong.append(i)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(wrong, [])


class ObjectDetector(unittest.TestCase):
    def test_two_boxes(self):
        out = voxelrake.ObjectDetector().run(street())
        self.assertEqual(out["boxes"].shape, (2, 7))
        order = np.argsort(out["boxes"][:, 0])
        np.testing.assert_allclose(out["boxes"][order, :2], [(-12, -6), (10, 5)], atol=0.1)
        np.testing.assert_allclose(out["boxes"][:, 3:5], [(4, 2)] * 2, atol=0.2)
        self.assertAlmostEqual(out["ground"][3], 2, delta=0.02)
        for k, count in enumerate(out["box_points"]):
            self.assertEqual((out["labels"] == k).sum(), count)
        self.assertEqual(len(out["labels"]), len(out["points"]))

    def test_backends_are_equal(self):
        gpu = voxelrake.ObjectDetector().run(street())
        assert_same(self, gpu, voxelrake.ObjectDetector(backend="cpu").run(street()))

    def test_no_ground(self):
        out = voxelrake.ObjectDetector().run(np.zeros((0, 4), np.float32))
        self.assertIsNone(out["ground"])
        self.assertEqual(out["boxes"].shape, (0, 7))


class Odometry(unittest.TestCase):
    def test_known_motion(self):
        random = np.random.default_rng(3)
        world = np.vstack(
            [
                np.column_stack([random.uniform(-40, 40, (30000, 2)), np.full(30000, -2.0)]),
                np.column_stack(
                    [random.uniform(-40, 40, 9000), np.full(9000, 8), random.uniform(-2, 4, 9000)]
                ),
                np.column_stack(
                    [np.full(9000, 20), random.uniform(-9, 9, 9000), random.uniform(-2, 4, 9000)]
                ),
            ]
        )
        results = {}
        for backend in ("gpu", "cpu"):
            odometry = voxelrake.Odometry(backend=backend)
            for k in range(5):
                scan = np.zeros((len(world), 4), np.float32)
                # Without noise, a wall exactly on a voxel border finds no voxel.
                noise = np.random.default_rng(k).normal(0, 0.02, world.shape)
                scan[:, :3] = world - (0.5 * k, 0, 0) + noise
                out = odometry.run(scan, 0.1 * k)
                self.assertTrue(out["tracked"])
            np.testing.assert_allclose(out["pose"][:3, 3], (2, 0, 0), atol=0.03)
            np.testing.assert_allclose(out["pose"][:3, :3], np.eye(3), atol=0.002)
            results[backend] = out
        assert_same(self, results["gpu"], results["cpu"])

    def test_times(self):
        odometry = voxelrake.Odometry()
        scan = street()
        odometry.run(scan, 0.0, np.zeros(len(scan), np.float32))
        with self.assertRaises(ValueError):
            odometry.run(scan, 0.1, np.zeros(5, np.float32))


if __name__ == "__main__":
    unittest.main()
