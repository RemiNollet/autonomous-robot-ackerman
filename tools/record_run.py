#!/usr/bin/env python3
"""
Record one closed-loop run for tools/render_demo_video.py: the camera
frames perception_node receives, odometry, /lane_state and the steering
command, all in one .npz.

A read-only observer, like control/mpc/chain_monitor.py. Times are
simulation seconds from header.stamp (ADR-13). /carsim/cmd has no stamp,
so each command is filed under the latest odometry stamp seen.

Run on the VM with the chain up, from the repository root:
    python3 tools/record_run.py --laps 1.05 --out /tmp/run.npz
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from carsim_msgs.msg import LaneState  # noqa: E402
from perception.dataset.track_definitions import (  # noqa: E402
    REFERENCE_TRACK,
)


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class RunRecorder(Node):

    def __init__(self, laps: float):
        super().__init__("run_recorder")
        self.laps = laps
        self.driven = 0.0
        self.last_s = None
        self.frames, self.frame_t = [], []
        self.odom, self.lane, self.cmd = [], [], []
        sensor = QoSProfile(depth=100,
                            reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, "carsim/image_raw", self.on_image,
                                 sensor)
        self.create_subscription(Odometry, "carsim/odom", self.on_odom,
                                 sensor)
        self.create_subscription(LaneState, "lane_state", self.on_lane, 100)
        self.create_subscription(Twist, "carsim/cmd", self.on_cmd, 100)

    @property
    def done(self) -> bool:
        return self.driven >= self.laps * REFERENCE_TRACK.total_length

    def on_image(self, msg: Image):
        self.frames.append(np.frombuffer(bytes(msg.data), np.uint8).reshape(
            msg.height, msg.width, 3))
        self.frame_t.append(seconds(msg.header.stamp))

    def on_odom(self, msg: Odometry):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom.append((seconds(msg.header.stamp), p.x, p.y, yaw,
                          msg.twist.twist.linear.x))
        s = REFERENCE_TRACK.project(p.x, p.y)
        if self.last_s is not None:
            total = REFERENCE_TRACK.total_length
            self.driven += (s - self.last_s + total / 2) % total - total / 2
        self.last_s = s

    def on_lane(self, msg: LaneState):
        self.lane.append((seconds(msg.header.stamp), msg.lateral_error,
                          msg.heading_error, msg.curvature, msg.confidence,
                          float(msg.valid)))

    def on_cmd(self, msg: Twist):
        if self.odom:
            self.cmd.append((self.odom[-1][0], msg.angular.z))

    def save(self, path: str):
        np.savez_compressed(
            path, frames=np.stack(self.frames),
            frame_t=np.array(self.frame_t), odom=np.array(self.odom),
            lane=np.array(self.lane), cmd=np.array(self.cmd))
        self.get_logger().info(
            f"saved {len(self.frames)} frames, {len(self.lane)} lane states, "
            f"{self.driven / REFERENCE_TRACK.total_length:.2f} laps to {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--laps", type=float, default=1.05)
    ap.add_argument("--out", default="/tmp/run.npz")
    args = ap.parse_args()

    rclpy.init()
    node = RunRecorder(args.laps)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=1.0)
    except KeyboardInterrupt:
        pass
    finally:
        if node.frames:
            node.save(args.out)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
