#!/usr/bin/env python3
"""
Automatic AprilTag Map Calibrator (0calibrate_tag_map.py)
Estimates the exact 3D TAG_MAP (pos + rpy in the exact coordinate convention of common.py)
directly from a recorded .mp4 video where tags appear in overlapping pairs.

Features:
  - Uses the exact K, D, TAG_FAMILY, tag sizes, and RPY convention from bluerov_core/common.py.
  - Filters out ambiguous IPPE_SQUARE planar-flip frames using reprojection error ratio.
  - Aggregates hundreds of pairwise observations using median + inlier averaging (translation)
    and quaternion averaging + SVD orthogonalization (rotation).
  - Supports multi-hop chaining (e.g. Tag 2 -> Tag 1 -> Tag 9) preferring edges with the most
    co-visible frames.
  - Prints a ready-to-paste TAG_MAP dictionary for bluerov_core/common.py.

Usage:
  python3 bluerov_core/0calibrate_tag_map.py --video recordings/rec_.../video.mp4
  python3 bluerov_core/0calibrate_tag_map.py --video recordings/video.mp4 --ref_tag 2 --step 2
"""

import argparse
import glob
import os
import sys
from collections import defaultdict
import heapq
import cv2
import numpy as np
import pupil_apriltags as apriltag

# Ensure package import works whether run from repo root or inside bluerov_core/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from bluerov_core.common import (
    REFERENCE_TAG_ID,
    TAG_FAMILY,
    BIG_TAG_SIZE,
    SMALL_TAG_SIZE,
    TAG_MAP,
    K1, D1,
    K2, D2,
    rotation_matrix_to_rpy,
    rotation_matrix_to_quaternion,
)

# ==============================================================================
# SETTINGS
# ==============================================================================
CAMERA_ID = 1       # 1 -> (K1, D1), 2 -> (K2, D2) from common.py
DEFAULT_IMAGES_DIR = "recordings/calibration_new_tag_map"  # empty = automatically the most recent calibration_* dir

K, D = (K1, D1) if CAMERA_ID == 1 else (K2, D2)


def find_latest_images_dir():
    candidates = sorted(
        d for d in glob.glob(os.path.join("recordings", "calibration_*")) if os.path.isdir(d)
    )
    return candidates[-1] if candidates else None


def make_transform(R, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def invert_transform(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def quaternion_to_rotation_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z),     2 * (x * y - z * w),     2 * (x * z + y * w)],
        [    2 * (x * y + z * w), 1 - 2 * (x * x + z * z),     2 * (y * z - x * w)],
        [    2 * (x * z - y * w),     2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def average_transforms_robust(T_list, inlier_thresh_m=0.03):
    """
    Computes a robust average 4x4 transform from a list of pairwise observations.
    Uses median translation to reject outliers, then averages inlier translations
    and rotations (via sign-aligned quaternion averaging + SVD projection).
    """
    ts = np.array([T[:3, 3] for T in T_list], dtype=np.float64)
    med_t = np.median(ts, axis=0)
    dists = np.linalg.norm(ts - med_t, axis=1)
    inlier_mask = dists <= inlier_thresh_m
    if np.sum(inlier_mask) < 3:
        inlier_mask = np.ones(len(T_list), dtype=bool)

    inlier_ts = ts[inlier_mask]
    mean_t = np.mean(inlier_ts, axis=0)
    std_t = float(np.mean(np.std(inlier_ts, axis=0))) if len(inlier_ts) > 1 else 0.0

    # Average rotations via sign-aligned quaternions
    quats = []
    q_ref = None
    for idx, T in enumerate(T_list):
        if not inlier_mask[idx]:
            continue
        q = np.array(rotation_matrix_to_quaternion(T[:3, :3]), dtype=np.float64)
        if q_ref is None:
            q_ref = q
        elif np.dot(q_ref, q) < 0.0:
            q = -q
        quats.append(q)

    q_mean = np.mean(quats, axis=0)
    q_mean /= np.linalg.norm(q_mean)
    R_raw = quaternion_to_rotation_matrix(q_mean)

    # Project onto SO(3) via SVD to guarantee exact orthogonality
    U, _, Vt = np.linalg.svd(R_raw)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1
        R_mean = U @ Vt

    return make_transform(R_mean, mean_t), int(np.sum(inlier_mask)), std_t


def get_tag_size(tag_id):
    if tag_id in TAG_MAP:
        return TAG_MAP[tag_id]["size"]
    # Fallback convention: IDs >= 1000 are small tags, others are big tags
    return SMALL_TAG_SIZE if tag_id >= 1000 else BIG_TAG_SIZE


def get_size_symbol(size):
    if abs(size - BIG_TAG_SIZE) < 1e-6:
        return "BIG_TAG_SIZE"
    if abs(size - SMALL_TAG_SIZE) < 1e-6:
        return "SMALL_TAG_SIZE"
    return f"{size:.6f}"


def solve_tag_pose_unambiguous(tag_id, corners, max_reproj_err=1.5, min_err_ratio=1.8):
    """
    Solves single-tag pose T_{cam <- tag} using IPPE_SQUARE.
    Rejects frames with high reprojection error or planar-flip ambiguity.
    """
    s = get_tag_size(tag_id) / 2.0
    local_corners = np.array(
        [[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]],
        dtype=np.float64,
    )

    try:
        retval, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
            local_corners, corners.astype(np.float64), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
    except Exception:
        return None

    if retval <= 0 or len(rvecs) == 0:
        return None

    err0 = float(reproj_errs[0][0]) if reproj_errs is not None else 0.0
    if err0 > max_reproj_err:
        return None

    if len(rvecs) >= 2 and reproj_errs is not None:
        err1 = float(reproj_errs[1][0])
        if err1 / max(err0, 1e-6) < min_err_ratio:
            return None

    R_ct, _ = cv2.Rodrigues(rvecs[0])
    return make_transform(R_ct, tvecs[0])


def main():
    parser = argparse.ArgumentParser(description="Calibrate 3D AprilTag TAG_MAP from calibration images.")
    parser.add_argument("--images", type=str, default="", help="Path to directory with .png/.jpg images")
    parser.add_argument("--ref_tag", type=int, default=REFERENCE_TAG_ID, help=f"Reference origin tag ID (default: {REFERENCE_TAG_ID})")
    parser.add_argument("--step", type=int, default=1, help="Process every N-th image (default: 1)")
    parser.add_argument("--quad_decimate", type=float, default=1.0, help="AprilTag quad_decimate (1.0 = max accuracy)")
    parser.add_argument("--min_pairs", type=int, default=5, help="Minimum co-visible frames required per tag pair (default: 5)")
    args = parser.parse_args()

    images_dir = args.images or DEFAULT_IMAGES_DIR or find_latest_images_dir()
    if not images_dir or not os.path.isdir(images_dir):
        print("[!] No images directory found. Pass --images <path_to_dir> or set DEFAULT_IMAGES_DIR.", file=sys.stderr)
        sys.exit(1)

    image_paths = sorted(
        glob.glob(os.path.join(images_dir, "*.png"))
        + glob.glob(os.path.join(images_dir, "*.[jJ][pP]*[gG]"))
    )
    if not image_paths:
        print(f"[!] No .png/.jpg images found in: {images_dir}", file=sys.stderr)
        sys.exit(1)

    total_frames = len(image_paths)
    print(f"[+] Analyzing '{images_dir}' ({total_frames} images, step={args.step}, ref_tag={args.ref_tag})...")
    print(f"[+] Using Cam{CAMERA_ID} intrinsics FX={K[0,0]:.2f}, FY={K[1,1]:.2f} from common.py")

    detector = apriltag.Detector(
        families=TAG_FAMILY,
        nthreads=4,
        quad_decimate=args.quad_decimate,
        quad_sigma=0.0,
        refine_edges=1,
    )

    # pairwise_obs[(A, B)] = list of T_{A <- B}
    pairwise_obs = defaultdict(list)
    seen_tags = set()
    frame_idx = 0
    processed = 0

    for frame_idx, img_path in enumerate(image_paths):
        if frame_idx % args.step != 0:
            continue
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        processed += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = detector.detect(gray)

        tag_poses_cam = {}
        for d in detections:
            T_ct = solve_tag_pose_unambiguous(d.tag_id, d.corners)
            if T_ct is not None:
                tag_poses_cam[d.tag_id] = T_ct
                seen_tags.add(d.tag_id)

        tag_ids = sorted(tag_poses_cam.keys())
        for i in range(len(tag_ids)):
            for j in range(i + 1, len(tag_ids)):
                a, b = tag_ids[i], tag_ids[j]
                T_ca = tag_poses_cam[a]
                T_cb = tag_poses_cam[b]
                T_ab = invert_transform(T_ca) @ T_cb
                pairwise_obs[(a, b)].append(T_ab)
                pairwise_obs[(b, a)].append(invert_transform(T_ab))

        if processed % 100 == 0:
            print(f"    Processed {frame_idx + 1}/{total_frames} images | Seen tags: {sorted(seen_tags)}")

    print(f"[+] Finished scanning {total_frames} images. Detected tags: {sorted(seen_tags)}")

    if args.ref_tag not in seen_tags:
        print(f"[!] Reference tag {args.ref_tag} was never unambiguously detected in the video!", file=sys.stderr)
        sys.exit(1)

    # Build weighted adjacency graph (prefer edges with more inlier observations)
    adj = defaultdict(list)
    edge_stats = {}
    print("\n--- Pairwise Co-Visibility Summary ---")
    for (a, b), obs_list in sorted(pairwise_obs.items()):
        if len(obs_list) < args.min_pairs:
            continue
        T_ab, n_inliers, std_m = average_transforms_robust(obs_list)
        adj[a].append((b, T_ab, n_inliers, std_m))
        if a < b:
            edge_stats[(a, b)] = (n_inliers, std_m)
            print(f"  Pair ({a:4d} <-> {b:4d}): {n_inliers:4d}/{len(obs_list):4d} inliers | pos std = {std_m*1000:5.2f} mm")

    # Dijkstra / Best-Path Chaining from ref_tag (cost = 1 / n_inliers)
    world_poses = {args.ref_tag: np.eye(4, dtype=np.float64)}
    parent_info = {args.ref_tag: "ORIGIN"}
    pq = [(0.0, args.ref_tag)]
    best_cost = {args.ref_tag: 0.0}

    while pq:
        cost, u = heapq.heappop(pq)
        if cost > best_cost.get(u, float("inf")):
            continue
        T_wu = world_poses[u]
        for v, T_uv, n_inliers, std_m in adj[u]:
            new_cost = cost + (1.0 / max(1, n_inliers))
            if new_cost < best_cost.get(v, float("inf")):
                best_cost[v] = new_cost
                world_poses[v] = T_wu @ T_uv
                parent_info[v] = f"via {u} ({n_inliers} frames, std={std_m*1000:.1f}mm)"
                heapq.heappush(pq, (new_cost, v))

    # Print calibrated TAG_MAP ready for copy-paste into common.py
    print("\n" + "=" * 72)
    print("CALIBRATED TAG_MAP (Copy-paste directly into bluerov_core/common.py):")
    print("=" * 72)
    print("TAG_MAP = {")
    for tid in sorted(world_poses.keys()):
        T_wt = world_poses[tid]
        pos = T_wt[:3, 3]
        rpy = rotation_matrix_to_rpy(T_wt[:3, :3])
        size_sym = get_size_symbol(get_tag_size(tid))
        print(
            f"    {tid}: {{\"pos\": [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}], "
            f"\"rpy\": [{rpy[0]:.2f}, {rpy[1]:.2f}, {rpy[2]:.2f}], "
            f"\"size\": {size_sym}}},  # {parent_info[tid]}"
        )
    print("}")
    print("=" * 72)

    missing = seen_tags - set(world_poses.keys())
    if missing:
        print(f"\n[!] Warning: Tags {sorted(missing)} were seen but had no chain connecting them to tag {args.ref_tag}.")


if __name__ == "__main__":
    main()
