#!/usr/bin/env python3
"""
Real-time 10 Hz Matplotlib bar-chart visualizer for /rov/pose_cov uncertainty.
Displays position standard deviations (cm, 0-5) and orientation standard deviations (deg, 0-90).
"""

import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped


class CovVisualizerNode(Node):
    def __init__(self):
        super().__init__("cov_visualizer_node")
        self._lock = threading.Lock()
        self.pos_std_cm = np.zeros(3, dtype=np.float64)
        self.rot_std_deg = np.zeros(3, dtype=np.float64)

        self.declare_parameter("topic", "rov/cam1/pose_cov")
        self.topic = str(self.get_parameter("topic").value)
        self.create_subscription(
            PoseWithCovarianceStamped,
            self.topic,
            self._cov_callback,
            10,
        )
        self.get_logger().info(f"Subscribed to {self.topic}. Plotting at 10 Hz...")

    def _cov_callback(self, msg: PoseWithCovarianceStamped):
        cov = np.asarray(msg.pose.covariance, dtype=np.float64).reshape(6, 6)
        diag = np.maximum(0.0, np.diag(cov))
        pos_cm = np.sqrt(diag[:3]) * 100.0
        rot_deg = np.rad2deg(np.sqrt(diag[3:]))

        with self._lock:
            self.pos_std_cm = pos_cm
            self.rot_std_deg = rot_deg

    def get_latest(self):
        with self._lock:
            return self.pos_std_cm.copy(), self.rot_std_deg.copy()


def main(args=None):
    rclpy.init(args=args)
    node = CovVisualizerNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, (ax_pos, ax_rot) = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle(f"Real-Time PnP Covariance Uncertainty ({node.topic})", fontsize=12)

    pos_labels = ["X", "Y", "Z"]
    rot_labels = ["Roll", "Pitch", "Yaw"]

    bars_pos = ax_pos.bar(pos_labels, [0.0, 0.0, 0.0], color=["#e74c3c", "#2ecc71", "#3498db"])
    ax_pos.set_ylim(0.0, 5.0)
    ax_pos.set_ylabel("Std Dev (cm)")
    ax_pos.set_title("Position Uncertainty (0 - 5 cm)")
    ax_pos.grid(axis="y", linestyle="--", alpha=0.4)

    bars_rot = ax_rot.bar(rot_labels, [0.0, 0.0, 0.0], color=["#e67e22", "#9b59b6", "#1abc9c"])
    ax_rot.set_ylim(0.0, 35.0)
    ax_rot.set_ylabel("Std Dev (deg)")
    ax_rot.set_title("Orientation Uncertainty (0 - 35 deg)")
    ax_rot.grid(axis="y", linestyle="--", alpha=0.4)

    def update(_frame):
        pos_cm, rot_deg = node.get_latest()
        for bar, val in zip(bars_pos, pos_cm):
            bar.set_height(float(val))
        for bar, val in zip(bars_rot, rot_deg):
            bar.set_height(float(val))
        return list(bars_pos) + list(bars_rot)

    _ani = FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)
    plt.tight_layout()

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
