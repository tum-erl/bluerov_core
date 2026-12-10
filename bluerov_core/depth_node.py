#!/usr/bin/env python3
"""
Converts /mavros/imu/static_pressure (sensor_msgs/FluidPressure) into:
  - /rov/depth_pose (geometry_msgs/PoseWithCovarianceStamped) for EKF differential Z fusion
  - /rov/depth_m (std_msgs/Float64) for human-readable depth monitoring (meters below reference)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import FluidPressure
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_msgs.msg import Float64


class DepthNode(Node):
    def __init__(self):
        super().__init__("depth_node")

        # Parameters
        # fluid_density: 1000.0 kg/m^3 (freshwater tank), 1025.0 (seawater), 1.225 (air)
        self.declare_parameter("fluid_density", 1225.0)
        self.declare_parameter("gravity", 9.80665)
        self.declare_parameter("reference_pressure", 0.0)  # <= 0.0: auto-calibrate from first msg
        self.declare_parameter("depth_variance", 0.0004)   # (0.02 m)^2
        self.declare_parameter("world_frame_id", "world")

        self.rho = float(self.get_parameter("fluid_density").value)
        self.g = float(self.get_parameter("gravity").value)
        ref_p = float(self.get_parameter("reference_pressure").value)
        self.p0 = ref_p if ref_p > 0.0 else None
        self.depth_var = float(self.get_parameter("depth_variance").value)
        self.world_frame = str(self.get_parameter("world_frame_id").value)

        # Publishers
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "rov/depth_pose", 10)
        self.depth_pub = self.create_publisher(Float64, "rov/depth_m", 10)

        # Subscriber
        self.create_subscription(
            FluidPressure,
            "/mavros/imu/static_pressure",
            self._pressure_callback,
            10,
        )

        self.get_logger().info(
            f"DepthNode started (rho={self.rho} kg/m^3, var={self.depth_var} m^2, "
            f"p0={'auto' if self.p0 is None else f'{self.p0:.1f} Pa'})"
        )

    def _pressure_callback(self, msg: FluidPressure):
        p = float(msg.fluid_pressure)
        if self.p0 is None:
            self.p0 = p
            self.get_logger().info(f"Auto-calibrated reference pressure P0 = {self.p0:.2f} Pa")

        # Positive depth (m) below reference; FLU world Z is positive UP
        depth_m = (p - self.p0) / (self.rho * self.g)
        z_world = -depth_m

        depth_msg = Float64()
        depth_msg.data = depth_m
        self.depth_pub.publish(depth_msg)

        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.stamp = msg.header.stamp
        pose_msg.header.frame_id = self.world_frame
        pose_msg.pose.pose.position.z = z_world
        pose_msg.pose.pose.orientation.w = 1.0
        pose_msg.pose.covariance[14] = self.depth_var
        self.pose_pub.publish(pose_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DepthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
