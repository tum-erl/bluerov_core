#!/usr/bin/env python3
"""
System Container Runner (system_container)
Instantiates the modular BlueROV2 nodes in a single process using a MultiThreadedExecutor.
Enables instant zero-copy in-RAM frame sharing while keeping code strictly modularized.
"""

import os
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

from bluerov_core.common import (
    SharedContext, TAG_MAP, R_OPTICAL_TO_BODY,
    rpy_to_rotation_matrix, rotation_matrix_to_quaternion
)
from bluerov_core.camera1_node import Camera1Node
from bluerov_core.camera2_node import Camera2Node
from bluerov_core.localization1_node import Localization1Node
from bluerov_core.localization2_node import Localization2Node
from bluerov_core.annotated_publisher_node import AnnotatedPublisherNode
from bluerov_core.depth_node import DepthNode


class TagMapPublisherNode(Node):
    """Publishes static world -> tag_X TFs and 3D RViz markers for all mapped AprilTags."""
    def __init__(self, world_frame="world"):
        super().__init__("tag_map_publisher_node")
        self.world_frame = world_frame
        self.tag_marker_pub = self.create_publisher(MarkerArray, "rov/tags_markers", 10)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tag_tfs()
        self._publish_tag_markers()
        self.create_timer(3.0, self._publish_tag_markers)

    def _publish_static_tag_tfs(self):
        now = self.get_clock().now().to_msg()
        static_transforms = []
        for tag_id, tag_data in TAG_MAP.items():
            pos_flu = R_OPTICAL_TO_BODY @ np.array(tag_data["pos"], dtype=np.float64).reshape(3, 1)
            R_tw = rpy_to_rotation_matrix(tag_data["rpy"])
            R_tw_flu = R_OPTICAL_TO_BODY @ R_tw @ R_OPTICAL_TO_BODY.T
            qx_t, qy_t, qz_t, qw_t = rotation_matrix_to_quaternion(R_tw_flu)

            t_tag = TransformStamped()
            t_tag.header.stamp = now
            t_tag.header.frame_id = self.world_frame
            t_tag.child_frame_id = f"tag_{tag_id}"
            t_tag.transform.translation.x = float(pos_flu[0])
            t_tag.transform.translation.y = float(pos_flu[1])
            t_tag.transform.translation.z = float(pos_flu[2])
            t_tag.transform.rotation.x = float(qx_t)
            t_tag.transform.rotation.y = float(qy_t)
            t_tag.transform.rotation.z = float(qz_t)
            t_tag.transform.rotation.w = float(qw_t)
            static_transforms.append(t_tag)
        self.static_tf_broadcaster.sendTransform(static_transforms)

    def _publish_tag_markers(self):
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        clear_marker = Marker()
        clear_marker.header.stamp = now
        clear_marker.header.frame_id = self.world_frame
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for tag_id, tag_data in TAG_MAP.items():
            pos_flu = R_OPTICAL_TO_BODY @ np.array(tag_data["pos"], dtype=np.float64).reshape(3, 1)
            R_tw = rpy_to_rotation_matrix(tag_data["rpy"])
            R_tw_flu = R_OPTICAL_TO_BODY @ R_tw @ R_OPTICAL_TO_BODY.T
            qx, qy, qz, qw = rotation_matrix_to_quaternion(R_tw_flu)
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = self.world_frame
            m.ns = "apriltags"
            m.id = int(tag_id)
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = float(pos_flu[0])
            m.pose.position.y = float(pos_flu[1])
            m.pose.position.z = float(pos_flu[2])
            m.pose.orientation.x = float(qx)
            m.pose.orientation.y = float(qy)
            m.pose.orientation.z = float(qz)
            m.pose.orientation.w = float(qw)
            m.scale.x = 0.01
            m.scale.y = float(tag_data["size"])
            m.scale.z = float(tag_data["size"])
            m.color.a = 0.85
            m.color.g = 1.0
            marker_array.markers.append(m)
        self.tag_marker_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)

    # 1. Initialize shared zero-copy in-RAM context
    shared_ctx = SharedContext()

    # 2. Instantiate individual modular nodes
    cam1_node = Camera1Node(shared_buffer=shared_ctx.cam1_buffer)
    cam2_node = Camera2Node(shared_buffer=shared_ctx.cam2_buffer)
    loc1_node = Localization1Node(
        cam1_buffer=shared_ctx.cam1_buffer,
        cam1_detections=shared_ctx.cam1_detections
    )
    loc2_node = Localization2Node(
        cam2_buffer=shared_ctx.cam2_buffer,
        cam2_detections=shared_ctx.cam2_detections
    )
    tag_map_node = TagMapPublisherNode()
    annotated_node = AnnotatedPublisherNode(
        cam1_buffer=shared_ctx.cam1_buffer,
        cam1_detections=shared_ctx.cam1_detections,
        cam2_buffer=shared_ctx.cam2_buffer,
        cam2_detections=shared_ctx.cam2_detections
    )
    depth_node = DepthNode()

    # 3. Add all nodes to a MultiThreadedExecutor
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(cam1_node)
    executor.add_node(cam2_node)
    executor.add_node(loc1_node)
    executor.add_node(loc2_node)
    executor.add_node(tag_map_node)
    executor.add_node(annotated_node)
    executor.add_node(depth_node)

    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        cam1_node.destroy_node()
        cam2_node.destroy_node()
        loc1_node.destroy_node()
        loc2_node.destroy_node()
        tag_map_node.destroy_node()
        annotated_node.destroy_node()
        depth_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
