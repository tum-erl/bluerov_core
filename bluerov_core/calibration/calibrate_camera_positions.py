#!/usr/bin/env python3
"""
Extrinsic Camera 2 Calibrator (calibrate_camera_positions.py)
Simultaneously receives live streams from Camera 1 (port 5600) and Camera 2 (port 5604).
Using the known TAG_MAP and Camera 1 extrinsics from common.py, it computes the exact:
  - CAMERA2_TO_BODY_OFFSET (in Camera 2 optical frame, meters)
  - R_CAM2_OPT_TO_BODY     (3x3 rotation matrix: Cam2 optical -> ROV body FLU)
and prints them ready to paste into bluerov_core/common.py.
"""

import os
import sys
import time

os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import cv2
import numpy as np
import pupil_apriltags as apriltag

from bluerov_core.camera1_node import GstVideoReceiver
from bluerov_core.common import (
    TAG_FAMILY,
    K1, D1,
    K2, D2,
    CAMERA1_TO_BODY_OFFSET,
    R_OPTICAL_TO_BODY,
    R_CAM1_OPT_TO_BODY,
    TAG_MAP,
    build_tag_tables,
    ippe_solution_to_world_pos,
)

# ==============================================================================
# ΡΥΘΜΙΣΕΙΣ & ΠΡΟΣΩΡΙΝΟ TAG_MAP ΓΙΑ ΤΟ EXTRINSIC CALIBRATION
# ==============================================================================
CAM1_PORT = 5600
CAM2_PORT = 5604
TARGET_SAMPLES = 60     # Αριθμός συγχρονισμένων δειγμάτων (ή πατήστε 'q' νωρίτερα)
QUAD_DECIMATE = 1.0     # 1.0 για μέγιστη ακρίβεια

SMALL_TAG_SIZE = 0.027777
BIG_TAG_SIZE = 0.07

CALIBRATION_TAG_MAP = {
    0: {"pos": [-0.5036, 0.6719, -0.6923], "rpy": [-90.14, 23.73, 0.07], "size": BIG_TAG_SIZE},  # via 1 (28 frames, std=8.7mm)
    1: {"pos": [0.2274, 0.2709, 0.0120], "rpy": [-86.55, 85.52, -86.09], "size": BIG_TAG_SIZE},  # via 2 (19 frames, std=8.0mm)
    2: {"pos": [0.0000, 0.0000, 0.0000], "rpy": [0.00, -0.00, 0.00], "size": BIG_TAG_SIZE},  # ORIGIN
    3: {"pos": [-0.3072, 0.1367, -0.0472], "rpy": [119.28, 89.22, 119.53], "size": BIG_TAG_SIZE},  # via 1 (36 frames, std=7.2mm)
    6: {"pos": [-0.8106, 0.6725, -0.5635], "rpy": [-90.28, 28.90, 0.14], "size": BIG_TAG_SIZE},  # via 1 (27 frames, std=9.5mm)
    9: {"pos": [-0.0109, 0.5594, 0.0656], "rpy": [-87.86, 0.39, 0.79], "size": BIG_TAG_SIZE},  # via 2 (13 frames, std=6.9mm)
}


GLOBAL_TAG_CORNERS, LOCAL_TAG_CORNERS, TAG_TRANSFORMS = build_tag_tables(CALIBRATION_TAG_MAP)


def solve_camera_world_pose(detector, frame, K, D):
    """Returns (R_wc, t_wc, num_tags) in world optical frame, or (None, None, 0)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = {}
    for r in detector.detect(gray):
        if r.tag_id in GLOBAL_TAG_CORNERS:
            detected[r.tag_id] = r.corners

    num_tags = len(detected)
    if num_tags == 0:
        return None, None, 0

    if num_tags >= 2:
        obj_pts = np.vstack([GLOBAL_TAG_CORNERS[tid] for tid in detected]).astype(np.float64)
        img_pts = np.vstack([detected[tid] for tid in detected]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None, None, 0
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, K, D, rvec, tvec)
        except Exception:
            pass
        R_cw, _ = cv2.Rodrigues(rvec)
        R_wc = R_cw.T
        t_wc = -R_wc @ tvec.reshape(3, 1)
        return R_wc, t_wc, num_tags

    # Single-tag IPPE_SQUARE (keep only unambiguous frames)
    tid = next(iter(detected))
    corners = detected[tid]
    R_tw, t_tw = TAG_TRANSFORMS[tid]
    retval, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        LOCAL_TAG_CORNERS[tid], corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if retval < 1 or len(rvecs) == 0:
        return None, None, 0
    if len(errs) >= 2 and float(errs[1]) < 2.0 * max(1e-6, float(errs[0])):
        return None, None, 0  # Ambiguous planar flip

    R_wc, _, t_wc = ippe_solution_to_world_pos(rvecs[0], tvecs[0], R_tw, t_tw)
    return R_wc, t_wc, 1


def average_rotations_svd(rot_list):
    """Computes the closest proper rotation matrix to the mean of rot_list via SVD."""
    M = np.mean(rot_list, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def main():
    print(f"[*] Εκκίνηση Cam1 ({CAM1_PORT}) & Cam2 ({CAM2_PORT})...")
    print(f"[*] Στόχος: {TARGET_SAMPLES} συγχρονισμένα frames όπου και οι 2 κάμερες βλέπουν tags.")
    print("[*] Πατήστε 'q' ή 'ESC' για να υπολογιστεί το αποτέλεσμα νωρίτερα.")

    detector = apriltag.Detector(
        families=TAG_FAMILY,
        nthreads=4,
        quad_decimate=QUAD_DECIMATE,
        quad_sigma=0.0,
        refine_edges=1,
    )

    vid1 = GstVideoReceiver(port=CAM1_PORT, name="ext_cam1")
    vid2 = GstVideoReceiver(port=CAM2_PORT, name="ext_cam2")

    win = "Extrinsic Calibration (Cam1 | Cam2)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    offsets = []
    rotations = []

    try:
        while len(offsets) < TARGET_SAMPLES:
            f1, _ = vid1.get_latest_frame_blocking(timeout=0.05)
            f2, _ = vid2.get_latest_frame_blocking(timeout=0.05)
            if f1 is None or f2 is None:
                time.sleep(0.01)
                continue

            R_wc1, t_wc1, n1 = solve_camera_world_pose(detector, f1, K1, D1)
            R_wc2, t_wc2, n2 = solve_camera_world_pose(detector, f2, K2, D2)

            if R_wc1 is not None and R_wc2 is not None:
                # ROV body pose in world FLU from Cam1
                R_wb_flu = (R_OPTICAL_TO_BODY @ R_wc1) @ R_CAM1_OPT_TO_BODY.T
                t_wb_opt = t_wc1 + R_wc1 @ CAMERA1_TO_BODY_OFFSET.reshape(3, 1)
                t_wb_flu = R_OPTICAL_TO_BODY @ t_wb_opt

                # Cam2 optical pose in world FLU
                R_wc2_flu = R_OPTICAL_TO_BODY @ R_wc2
                t_wc2_flu = R_OPTICAL_TO_BODY @ t_wc2

                # Relative extrinsics of Cam2 w.r.t. ROV body
                R_cam2_opt_to_body = R_wb_flu.T @ R_wc2_flu
                cam2_to_body_opt = (R_wc2_flu.T @ (t_wb_flu - t_wc2_flu)).reshape(3)

                rotations.append(R_cam2_opt_to_body)
                offsets.append(cam2_to_body_opt)
                print(
                    f"[+] Sample {len(offsets):3d}/{TARGET_SAMPLES} "
                    f"(Cam1:{n1} tags, Cam2:{n2} tags) | "
                    f"offset=[{cam2_to_body_opt[0]:+.3f}, {cam2_to_body_opt[1]:+.3f}, {cam2_to_body_opt[2]:+.3f}]",
                    flush=True,
                )

            # Side-by-side preview
            p1 = cv2.resize(f1, (640, 360))
            p2 = cv2.resize(f2, (640, 360))
            cv2.putText(p1, f"Cam1 Tags: {n1}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(p2, f"Cam2 Tags: {n2} | Samples: {len(offsets)}/{TARGET_SAMPLES}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, np.hstack([p1, p2]))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("\n[*] Διακοπή από τον χρήστη (Ctrl+C).")
    finally:
        vid1.stop()
        vid2.stop()
        cv2.destroyAllWindows()

    if not offsets:
        print("[!] Δεν συλλέχθηκαν καθόλου συγχρονισμένα δείγματα.")
        sys.exit(1)

    med_offset = np.median(np.vstack(offsets), axis=0)
    mean_R = average_rotations_svd(rotations)

    print("\n" + "=" * 70)
    print(f"RESULT ({len(offsets)} synchronized samples) — Paste into bluerov_core/common.py:")
    print("=" * 70)
    print(
        f"CAMERA2_TO_BODY_OFFSET = np.array("
        f"[{med_offset[0]:.4f}, {med_offset[1]:.4f}, {med_offset[2]:.4f}], dtype=np.float64)\n"
    )
    print("R_CAM2_OPT_TO_BODY = np.array([")
    for row in mean_R:
        print(f"    [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}],")
    print("], dtype=np.float64)")
    print("=" * 70)


if __name__ == "__main__":
    main()
