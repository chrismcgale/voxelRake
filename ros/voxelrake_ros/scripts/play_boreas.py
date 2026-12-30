#!/usr/bin/env python3
"""Publishes Boreas scans as PointCloud2 and records the odometry of the node.

ros2 run voxelrake_ros play_boreas.py directory [--count 70] [--period 0.1] [--out odometry.jsonl]

With --out, it sends the next scan only after the pose of the last scan arrives. Each scan thus gets
a pose, also on a slow computer.
"""

import argparse
import json
import sys
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField

NAMES = ("x", "y", "z", "intensity", "laser", "time")
STEP = 4 * len(NAMES)


def message(path: Path, frame: str) -> PointCloud2:
    out = PointCloud2()
    microseconds = int(path.stem)
    out.header.stamp.sec = microseconds // 1_000_000
    out.header.stamp.nanosec = microseconds % 1_000_000 * 1000
    out.header.frame_id = frame
    data = path.read_bytes()
    out.width, out.height = len(data) // STEP, 1
    out.point_step, out.row_step = STEP, len(data) // STEP * STEP
    out.fields = [
        PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, name in enumerate(NAMES)
    ]
    out.data = data[: out.row_step]
    out.is_dense = True
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--period", type=float, default=0.1, help="seconds between two scans")
    parser.add_argument("--frame", default="lidar")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("*.bin"), key=lambda p: int(p.stem))[: args.count]
    if not paths:
        raise SystemExit(f"no scans in {args.directory}")

    rclpy.init()
    node = rclpy.create_node("play_boreas")
    publisher = node.create_publisher(PointCloud2, "points", 5)  # reliable
    poses = {}

    def keep(msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec * 1_000_000 + msg.header.stamp.nanosec // 1000
        poses[stamp] = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]

    node.create_subscription(Odometry, "/voxelrake/odometry", keep, 100)
    for _ in range(100):
        if publisher.get_subscription_count() and node.count_publishers("/voxelrake/odometry"):
            break
        rclpy.spin_once(node, timeout_sec=0.1)
    for _ in range(20):  # the two directions do not connect at the same time
        rclpy.spin_once(node, timeout_sec=0.05)
    missing = 0
    for path in paths:
        publisher.publish(message(path, args.frame))
        end = node.get_clock().now().nanoseconds * 1e-9 + (20 if args.out else args.period)
        while node.get_clock().now().nanoseconds * 1e-9 < end:
            rclpy.spin_once(node, timeout_sec=0.01)
            if args.out and int(path.stem) in poses:
                break
        missing += int(path.stem) not in poses
    print(f"{len(paths)} scans sent, {missing} without a pose")
    if args.out:
        lines = [json.dumps({"scan": str(k), "pose": poses[k]}) for k in sorted(poses)]
        args.out.write_text("\n".join(lines) + "\n")
    rclpy.shutdown()
    return 1 if args.out and missing else 0


if __name__ == "__main__":
    sys.exit(main())
