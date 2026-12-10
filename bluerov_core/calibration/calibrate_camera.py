#!/usr/bin/env python3
"""
Camera Calibration Script for BlueROV2 Underwater Imagery
- Διαβάζει εικόνες από το απόλυτο path: /root/ros2_ws/BLUEROV_PHOTOS/selected_photos
- Υπολογίζει K (FX, FY, CX, CY) και D (distortion coefficients)
- Αποθηκεύει το αποτέλεσμα σε 'calibration_params.txt' στον ίδιο φάκελο με το script
"""

import glob
import os
import cv2
import numpy as np

# ==============================================================================
# ΡΥΘΜΙΣΕΙΣ CHECKERBOARD & PATHS
# ==============================================================================
CAMERA_ID = 2                           # Change to 1 or 2 depending on which camera is being calibrated
CHECKERBOARD_INTERNAL_CORNERS = (7, 5)  # Number of internal corners in the checkerboard pattern (columns, rows)
SQUARE_SIZE_METERS = 0.040              # Size of the square in meters

# If it stays empty (""), it will use the most recent directory in recordings/calibration_*
CALIBRATION_SOURCE = "recordings/calibration_cam2"

# Αποθήκευση του txt αρχείου στον ίδιο φάκελο όπου βρίσκεται το τρέχον script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_TXT_FILE = os.path.join(SCRIPT_DIR, f"calibration_params_cam{CAMERA_ID}.txt")


def main():
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    cols, rows = CHECKERBOARD_INTERNAL_CORNERS
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * SQUARE_SIZE_METERS

    objpoints = []
    imgpoints = []

    images_dir = CALIBRATION_SOURCE
    if not images_dir:
        calib_dirs = sorted(
            d for d in glob.glob(os.path.join("recordings", "calibration_*")) if os.path.isdir(d)
        )
        if not calib_dirs:
            print("[!] Δεν βρέθηκε φάκελος recordings/calibration_*. Όρισε το CALIBRATION_SOURCE.")
            return
        images_dir = calib_dirs[-1]

    images = sorted(
        glob.glob(os.path.join(images_dir, "*.png"))
        + glob.glob(os.path.join(images_dir, "*.[jJ][pP]*[gG]"))
    )

    if not images:
        print(f"[!] Δεν βρέθηκαν εικόνες (.png/.jpg) στο: {images_dir}")
        return

    print(f"[*] Βρέθηκαν {len(images)} εικόνες στο {images_dir} (Cam{CAMERA_ID}). Έναρξη επεξεργασίας...")

    gray_shape = None
    successful_frames = 0

    for idx, fname in enumerate(images):
        img = cv2.imread(fname)
        if img is None:
            continue

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        if gray_shape is None:
            gray_shape = gray.shape[::-1]  # (width, height)

        ret, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD_INTERNAL_CORNERS,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        if ret:
            successful_frames += 1
            corners_subpix = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )
            objpoints.append(objp)
            imgpoints.append(corners_subpix)
            print(f"  [{idx+1}/{len(images)}] OK: {os.path.basename(fname)}")
        else:
            print(f"  [{idx+1}/{len(images)}] FAILED: {os.path.basename(fname)}")

    print(f"\n[*] Επιτυχής εντοπισμός σε {successful_frames}/{len(images)} εικόνες.")

    if successful_frames < 10:
        print("[!] ΠΡΟΕΙΔΟΠΟΙΗΣΗ: Απαιτούνται τουλάχιστον 10-15 εικόνες για αξιόπιστο calibration.")
        if successful_frames == 0:
            return

    # Υπολογισμός Calibration
    print("[*] Εκτέλεση cv2.calibrateCamera...")
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray_shape, None, None
    )

    # Υπολογισμός Mean Reprojection Error
    total_error = 0.0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, D)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        total_error += error

    mean_error = total_error / len(objpoints)
    w_calib, h_calib = gray_shape
    print(f"[*] Calibration Resolution: {w_calib}x{h_calib}")
    print(f"[*] Mean Reprojection Error: {mean_error:.4f} pixels")

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    d_vals = ", ".join([f"{val:.8f}" for val in D.ravel()])

    # Δομή κειμένου για το txt αρχείο
    cid = CAMERA_ID
    output_content = (
        f"# Camera {cid} | Resolution: {w_calib}x{h_calib}\n"
        f"# Mean Reprojection Error: {mean_error:.4f} px\n\n"
        f"FRAME{cid}_WIDTH = {w_calib}\n"
        f"FRAME{cid}_HEIGHT = {h_calib}\n\n"
        f"FX{cid} = {fx:.4f}\n"
        f"FY{cid} = {fy:.4f}\n"
        f"CX{cid} = {cx:.4f}\n"
        f"CY{cid} = {cy:.4f}\n\n"
        f"K{cid} = np.array([\n"
        f"    [FX{cid}, 0.0, CX{cid}],\n"
        f"    [0.0, FY{cid}, CY{cid}],\n"
        f"    [0.0, 0.0, 1.0]\n"
        f"], dtype=np.float64)\n\n"
        f"D{cid} = np.array([{d_vals}], dtype=np.float64)\n"
    )

    # Εγγραφή στο txt αρχείο
    with open(OUTPUT_TXT_FILE, "w", encoding="utf-8") as f:
        f.write(output_content)

    print(f"\n[+] Τα αποτελέσματα αποθηκεύτηκαν στο:\n    {OUTPUT_TXT_FILE}\n")
    print(output_content)


if __name__ == "__main__":
    main()