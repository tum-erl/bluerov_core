#!/usr/bin/env python3
"""
Localization Node (LocalizationNode)
Consumes raw frames from Camera 1 via shared RAM buffer, detects AprilTags,
solves Dual-Engine PnP (Multi-Tag SQPNP & Single-Tag IPPE_SQUARE),
publishes /rov/pose, TFs, and updates shared detection metadata for the annotator.
"""

import threading
import time
import numpy as np
import cv2
import pupil_apriltags as apriltag

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from bluerov_core.common import (
    REFERENCE_TAG_ID, TAG_FAMILY, BIG_TAG_SIZE,
    TAG_MAP, K, D, CAMERA_TO_BODY_OFFSET, R_OPTICAL_TO_BODY,
    GLOBAL_TAG_CORNERS, LOCAL_TAG_CORNERS, TAG_TRANSFORMS,
    rpy_to_rotation_matrix, rotation_matrix_to_rpy,
    rotation_matrix_to_quaternion, quaternion_nlerp,
    ippe_solution_to_world_pos
)


class LocalizationNode(Node):
    def __init__(self, cam1_buffer, cam1_detections):
        super().__init__("localization_node")
        self.cam1_buffer = cam1_buffer
        self.cam1_detections = cam1_detections

        # Parameters
        self.declare_parameter("quad_decimate", 2.0)
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("cov_base_pos", 0.0001)     # (0.01 m)^2
        self.declare_parameter("cov_base_rot", 0.0004)     # (~2 deg)^2
        self.declare_parameter("cov_dist_k", 0.4)          # distance^2 scaling factor

        self.declare_parameter("world_frame_id", "world")
        self.declare_parameter("rov_frame_id", "rov")
        self.declare_parameter("camera_frame_id", "camera_optical_frame")
        self.declare_parameter("camera2_frame_id", "camera2_optical_frame")

        self.quad_decimate = float(self.get_parameter("quad_decimate").value)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)
        self.cov_base_pos = float(self.get_parameter("cov_base_pos").value)
        self.cov_base_rot = float(self.get_parameter("cov_base_rot").value)
        self.cov_dist_k = float(self.get_parameter("cov_dist_k").value)

        self.world_frame = self.get_parameter("world_frame_id").value
        self.rov_frame = self.get_parameter("rov_frame_id").value
        self.camera_frame = self.get_parameter("camera_frame_id").value
        self.camera2_frame = self.get_parameter("camera2_frame_id").value

        # Publishers
        self.pose_pub = self.create_publisher(PoseStamped, "rov/pose", 10)
        self.pose_cov_pub = self.create_publisher(PoseWithCovarianceStamped, "rov/pose_cov", 10)
        self.human_pub = self.create_publisher(String, "rov/pose_human_readable", 10)
        self.tag_marker_pub = self.create_publisher(MarkerArray, "rov/tags_markers", 10)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        self.publish_static_transforms()
        self.publish_tag_markers()
        self.marker_timer = self.create_timer(3.0, self.publish_tag_markers)

        # AprilTag Detector
        self.detector = apriltag.Detector(
            families=TAG_FAMILY,
            nthreads=4,
            quad_decimate=self.quad_decimate, # Decimation factor for image pyramid
            quad_sigma=0.0, # No Gaussian blur
            refine_edges=1 # Refine edges for better accuracy
        )

        # State tracking
        self.is_running = True
        self.frame_count = 0
        self.prev_world_pos = None
        self.prev_R_wc = None
        self.current_pose = None
        self.last_R_wb_flu = None

        self.last_fps_time = time.time()
        self.fps_frame_count = 0
        self.pose_pub_count = 0
        self.current_fps = 0.0

        # Processing thread
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        self.get_logger().info("Localization worker loop started.")

    def publish_static_transforms(self):
        """Broadcasts static transforms for camera frames and all tags in TAG_MAP."""
        static_transforms = []
        now = self.get_clock().now().to_msg()

        # Primary Camera: rov -> camera_optical_frame
        t_cam1 = TransformStamped()
        t_cam1.header.stamp = now
        t_cam1.header.frame_id = self.rov_frame
        t_cam1.child_frame_id = self.camera_frame
        cam_off_flu = R_OPTICAL_TO_BODY @ CAMERA_TO_BODY_OFFSET.reshape(3, 1)
        t_cam1.transform.translation.x = float(cam_off_flu[0])
        t_cam1.transform.translation.y = float(cam_off_flu[1])
        t_cam1.transform.translation.z = float(cam_off_flu[2])
        qx_c, qy_c, qz_c, qw_c = rotation_matrix_to_quaternion(R_OPTICAL_TO_BODY)
        t_cam1.transform.rotation.x = float(qx_c)
        t_cam1.transform.rotation.y = float(qy_c)
        t_cam1.transform.rotation.z = float(qz_c)
        t_cam1.transform.rotation.w = float(qw_c)
        static_transforms.append(t_cam1)

        # Secondary Camera: rov -> camera2_optical_frame
        t_cam2 = TransformStamped()
        t_cam2.header.stamp = now
        t_cam2.header.frame_id = self.rov_frame
        t_cam2.child_frame_id = self.camera2_frame
        t_cam2.transform.translation.x = 0.0
        t_cam2.transform.translation.y = 0.0
        t_cam2.transform.translation.z = 0.0
        t_cam2.transform.rotation.x = float(qx_c)
        t_cam2.transform.rotation.y = float(qy_c)
        t_cam2.transform.rotation.z = float(qz_c)
        t_cam2.transform.rotation.w = float(qw_c)
        static_transforms.append(t_cam2)

        # Static Tags: world -> tag_X
        for tag_id, tag_data in TAG_MAP.items():
            pos = tag_data["pos"]
            rpy = tag_data["rpy"]
            pos_flu = R_OPTICAL_TO_BODY @ np.array(pos, dtype=np.float64).reshape(3, 1)
            R_tw = rpy_to_rotation_matrix(rpy)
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

    def publish_tag_markers(self):
        """Publishes clean 3D cubes for all mapped tags, with DELETEALL header."""
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()

        clear_marker = Marker()
        clear_marker.header.stamp = now
        clear_marker.header.frame_id = self.world_frame
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for tag_id, tag_data in TAG_MAP.items():
            pos = tag_data["pos"]
            rpy = tag_data["rpy"]
            size = tag_data.get("size", BIG_TAG_SIZE)

            pos_flu = R_OPTICAL_TO_BODY @ np.array(pos, dtype=np.float64).reshape(3, 1)
            R_tw = rpy_to_rotation_matrix(rpy)
            R_tw_flu = R_OPTICAL_TO_BODY @ R_tw @ R_OPTICAL_TO_BODY.T
            qx_t, qy_t, qz_t, qw_t = rotation_matrix_to_quaternion(R_tw_flu)

            square_marker = Marker()
            square_marker.header.stamp = now
            square_marker.header.frame_id = self.world_frame
            square_marker.ns = "apriltag_squares"
            square_marker.id = int(tag_id)
            square_marker.type = Marker.CUBE
            square_marker.action = Marker.ADD

            square_marker.pose.position.x = float(pos_flu[0])
            square_marker.pose.position.y = float(pos_flu[1])
            square_marker.pose.position.z = float(pos_flu[2])
            square_marker.pose.orientation.x = float(qx_t)
            square_marker.pose.orientation.y = float(qy_t)
            square_marker.pose.orientation.z = float(qz_t)
            square_marker.pose.orientation.w = float(qw_t)

            square_marker.scale.x = 0.005
            square_marker.scale.y = float(size)
            square_marker.scale.z = float(size)

            square_marker.color.r = 0.1
            square_marker.color.g = 0.1
            square_marker.color.b = 0.1
            square_marker.color.a = 0.9

            marker_array.markers.append(square_marker)

        self.tag_marker_pub.publish(marker_array)

    def _compute_covariance(self, used_tag_ids, t_wc_candidate, is_multi_tag):
        """
        Computes a dynamic 6x6 diagonal covariance matrix (36 floats) based on:
          1. Number of visible tags used in PnP (divides variance by N, plus single-tag penalty).
          2. Mean Euclidean distance d from camera to the used tags: scale = 1 + k * d^2.
        """
        n_tags = max(1, len(used_tag_ids))

        # Mean distance from camera to used tags in optical world frame
        cam_pos = t_wc_candidate.reshape(3)
        dists = [
            float(np.linalg.norm(cam_pos - np.array(TAG_MAP[tid]["pos"], dtype=np.float64)))
            for tid in used_tag_ids
            if tid in TAG_MAP
        ]
        mean_dist = float(np.mean(dists)) if dists else 1.0

        dist_scale = 1.0 + self.cov_dist_k * (mean_dist ** 2)
        pos_mult = 1.0 if is_multi_tag else 4.0
        rot_mult = 1.0 if is_multi_tag else 5.0

        pos_var = (self.cov_base_pos * dist_scale * pos_mult) / float(n_tags)
        rot_var = (self.cov_base_rot * dist_scale * rot_mult) / float(n_tags)

        cov = [0.0] * 36
        cov[0] = pos_var    # X
        cov[7] = pos_var    # Y
        cov[14] = pos_var   # Z
        cov[21] = rot_var   # Roll
        cov[28] = rot_var   # Pitch
        cov[35] = rot_var   # Yaw
        return cov

    def _process_loop(self):
        last_seq = -1
        while rclpy.ok() and self.is_running:
            bgr_frame, recv_time, seq = self.cam1_buffer.get_latest(last_seen_seq=last_seq, timeout=0.1)
            if bgr_frame is None or seq == last_seq:
                continue
            last_seq = seq

            self.frame_count += 1
            now_stamp = self.get_clock().now().to_msg()

            # 1. AprilTag Detection
            gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            detected_tags = {}
            for r in self.detector.detect(gray):
                if r.tag_id in GLOBAL_TAG_CORNERS:
                    detected_tags[r.tag_id] = r.corners

            # Share detection results with AnnotatedPublisherNode in zero-copy RAM
            self.cam1_detections.put(detected_tags, seq)

            # 2. Dual-Engine PnP Solver
            num_tags = len(detected_tags)
            solved_new_pose = False
            used_tag_ids = []
            is_multi_tag = False
            R_wc_candidate = None
            t_wb_candidate = None
            t_wc_candidate = None
            mode_str = "NONE"

            # Engine A: Multi-Tag PnP (>= 2 tags)
            if num_tags >= 2:
                obj_pts = np.vstack([GLOBAL_TAG_CORNERS[tid] for tid in detected_tags.keys()]).astype(np.float64)
                img_pts = np.vstack([detected_tags[tid] for tid in detected_tags.keys()]).astype(np.float64)

                ok, rvec, tvec = False, None, None
                try:
                    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_SQPNP)
                except Exception:
                    ok = False

                if not ok:
                    try:
                        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_EPNP)
                    except Exception:
                        ok = False

                if ok and rvec is not None and tvec is not None:
                    try:
                        rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, D, rvec, tvec)
                    except Exception:
                        pass

                    R_cw, _ = cv2.Rodrigues(rvec)
                    R_wc = R_cw.T
                    t_wc = -R_wc @ tvec.reshape(3, 1)
                    t_wb = t_wc + R_wc @ CAMERA_TO_BODY_OFFSET.reshape(3, 1)

                    R_wc_candidate = R_wc
                    t_wb_candidate = t_wb
                    t_wc_candidate = t_wc
                    solved_new_pose = True
                    used_tag_ids = list(detected_tags.keys())
                    is_multi_tag = True
                    mode_str = f"MULTI (tags {sorted(used_tag_ids)})"

            # Engine B: Single-Tag PnP (1 tag or fallback)
            if not solved_new_pose and num_tags >= 1:
                tag_id = REFERENCE_TAG_ID if REFERENCE_TAG_ID in detected_tags else list(detected_tags.keys())[0]
                corners = detected_tags[tag_id]
                R_tw, t_tw = TAG_TRANSFORMS[tag_id]

                candidate_solutions = []
                try:
                    retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                        LOCAL_TAG_CORNERS[tag_id], corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )
                    if retval > 0 and len(rvecs) > 0:
                        for rv, tv in zip(rvecs, tvecs):
                            candidate_solutions.append((rv, tv))
                except Exception:
                    pass

                if not candidate_solutions:
                    try:
                        ok, rv, tv = cv2.solvePnP(LOCAL_TAG_CORNERS[tag_id], corners, K, D, flags=cv2.SOLVEPNP_IPPE)
                        if ok:
                            candidate_solutions.append((rv, tv))
                    except Exception:
                        pass

                if candidate_solutions:
                    valid_candidates = []
                    for rv, tv in candidate_solutions:
                        R_wc, t_wb, t_wc = ippe_solution_to_world_pos(rv, tv, R_tw, t_tw)
                        pos_cost = float(np.linalg.norm(t_wb - self.prev_world_pos)) if self.prev_world_pos is not None else 0.0
                        rot_cost = float(np.linalg.norm(R_wc - self.prev_R_wc)) if self.prev_R_wc is not None else -float(R_wc[2, 2])
                        total_cost = pos_cost + 0.35 * rot_cost
                        valid_candidates.append((total_cost, R_wc, t_wb, t_wc))

                    if valid_candidates:
                        valid_candidates.sort(key=lambda item: item[0])
                        _, R_wc_candidate, t_wb_candidate, t_wc_candidate = valid_candidates[0]
                        solved_new_pose = True
                        used_tag_ids = [tag_id]
                        is_multi_tag = False
                        mode_str = f"SINGLE (tag {tag_id})"

            # 3. Raw Pose Extraction & Transformation (Direct measurements for EKF)
            if solved_new_pose and t_wb_candidate is not None:
                self.prev_world_pos = t_wb_candidate.copy()
                self.prev_R_wc = R_wc_candidate.copy()

                t_wb_flu = R_OPTICAL_TO_BODY @ t_wb_candidate
                t_wc_flu = R_OPTICAL_TO_BODY @ t_wc_candidate
                R_wb_flu = R_OPTICAL_TO_BODY @ R_wc_candidate @ R_OPTICAL_TO_BODY.T
                R_wc_flu = R_OPTICAL_TO_BODY @ R_wc_candidate

                qx_r, qy_r, qz_r, qw_r = rotation_matrix_to_quaternion(R_wb_flu)
                qx_c, qy_c, qz_c, qw_c = rotation_matrix_to_quaternion(R_wc_flu)

                raw_pos = np.array([float(t_wb_flu[0]), float(t_wb_flu[1]), float(t_wb_flu[2])])
                raw_quat = [float(qx_r), float(qy_r), float(qz_r), float(qw_r)]
                self.current_pose = (raw_pos, raw_quat)
                self.last_R_wb_flu = R_wb_flu

                # 4. Publish Pose & TF only when tags are visible (no holding)
                x_b, y_b, z_b = raw_pos

                pose_msg = PoseStamped()
                pose_msg.header.stamp = now_stamp
                pose_msg.header.frame_id = self.world_frame
                pose_msg.pose.position.x = float(x_b)
                pose_msg.pose.position.y = float(y_b)
                pose_msg.pose.position.z = float(z_b)
                pose_msg.pose.orientation.x = float(qx_r)
                pose_msg.pose.orientation.y = float(qy_r)
                pose_msg.pose.orientation.z = float(qz_r)
                pose_msg.pose.orientation.w = float(qw_r)
                self.pose_pub.publish(pose_msg)

                # Dynamic 6x6 covariance for EKF (PoseWithCovarianceStamped)
                pose_cov_msg = PoseWithCovarianceStamped()
                pose_cov_msg.header = pose_msg.header
                pose_cov_msg.pose.pose = pose_msg.pose
                pose_cov_msg.pose.covariance = self._compute_covariance(
                    used_tag_ids, t_wc_candidate, is_multi_tag
                )
                self.pose_cov_pub.publish(pose_cov_msg)
                self.pose_pub_count += 1

                if self.publish_tf:
                    # TF: world -> rov
                    t_stamped_rov = TransformStamped()
                    t_stamped_rov.header.stamp = now_stamp
                    t_stamped_rov.header.frame_id = self.world_frame
                    t_stamped_rov.child_frame_id = self.rov_frame
                    t_stamped_rov.transform.translation.x = float(x_b)
                    t_stamped_rov.transform.translation.y = float(y_b)
                    t_stamped_rov.transform.translation.z = float(z_b)
                    t_stamped_rov.transform.rotation.x = float(qx_r)
                    t_stamped_rov.transform.rotation.y = float(qy_r)
                    t_stamped_rov.transform.rotation.z = float(qz_r)
                    t_stamped_rov.transform.rotation.w = float(qw_r)

                    # TF: rov -> camera_optical_frame
                    qx_c_cam, qy_c_cam, qz_c_cam, qw_c_cam = rotation_matrix_to_quaternion(R_OPTICAL_TO_BODY)
                    cam_off_flu = R_OPTICAL_TO_BODY @ CAMERA_TO_BODY_OFFSET.reshape(3, 1)
                    t_stamped_cam = TransformStamped()
                    t_stamped_cam.header.stamp = now_stamp
                    t_stamped_cam.header.frame_id = self.rov_frame
                    t_stamped_cam.child_frame_id = self.camera_frame
                    t_stamped_cam.transform.translation.x = float(cam_off_flu[0])
                    t_stamped_cam.transform.translation.y = float(cam_off_flu[1])
                    t_stamped_cam.transform.translation.z = float(cam_off_flu[2])
                    t_stamped_cam.transform.rotation.x = float(qx_c_cam)
                    t_stamped_cam.transform.rotation.y = float(qy_c_cam)
                    t_stamped_cam.transform.rotation.z = float(qz_c_cam)
                    t_stamped_cam.transform.rotation.w = float(qw_c_cam)

                    self.tf_broadcaster.sendTransform([t_stamped_rov, t_stamped_cam])

                roll, pitch, yaw = rotation_matrix_to_rpy(self.last_R_wb_flu)
                rpy_str = f"RPY: R={roll:+.1f}° P={pitch:+.1f}° Y={yaw:+.1f}°"
                msg_str = f"[TRACKING | {mode_str}] ROV: X={x_b:+.3f}, Y={y_b:+.3f}, Z={z_b:+.3f} | {rpy_str}"
                self.human_pub.publish(String(data=msg_str))
            else:
                self.current_pose = None
                self.last_R_wb_flu = None

            # Periodic terminal print & Live Pose Hz measurement (1 Hz)
            self.fps_frame_count += 1
            now_time = time.time()
            dt = now_time - self.last_fps_time
            if dt >= 1.0:
                self.current_fps = self.fps_frame_count / dt
                pose_hz = self.pose_pub_count / dt
                self.fps_frame_count = 0
                self.pose_pub_count = 0
                self.last_fps_time = now_time
                if self.current_pose is not None:
                    raw_pos, _ = self.current_pose
                    x_b, y_b, z_b = raw_pos
                    print(
                        f"[Pose: {pose_hz:4.1f} Hz] Tags: {num_tags} | "
                        f"ROV FLU: X={x_b:+.3f}, Y={y_b:+.3f}, Z={z_b:+.3f} | {mode_str}",
                        flush=True,
                    )
                else:
                    print(f"[Pose: {pose_hz:4.1f} Hz] Tags: {num_tags} | ROV FLU: NO POSE", flush=True)

    def destroy_node(self):
        self.is_running = False
        super().destroy_node()
