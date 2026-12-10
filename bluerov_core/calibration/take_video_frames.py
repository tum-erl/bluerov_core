#!/usr/bin/env python3
"""
Calibration Frame Capture Script (take_video.py)
Receives live H.264 UDP stream from Camera 1 (port 5600) or Camera 2 (port 5604),
shows a live preview, and saves frames at SAVE_HZ into recordings/calibration_<YYYYMMDD_HHMMSS>/.
"""

import os
import sys
import time
from datetime import datetime

os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import cv2
from bluerov_core.camera1_node import GstVideoReceiver

# ==============================================================================
# ΡΥΘΜΙΣΕΙΣ
# ==============================================================================
CAMERA_ID = 1           # 1 -> port 5600 (Cam1), 2 -> port 5604 (Cam2)
SAVE_HZ = 2.0           # Συχνότητα αποθήκευσης frames (Hz)
OUTPUT_BASE_DIR = "recordings"

CAM_PORTS = {1: 5600, 2: 5604}


def main():
    port = CAM_PORTS.get(CAMERA_ID, 5600)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUTPUT_BASE_DIR, f"calibration_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[*] Cam{CAMERA_ID} (UDP port {port}) | Save rate: {SAVE_HZ} Hz")
    print(f"[*] Output directory: {out_dir}")
    print("[*] Πατήστε 'q' ή 'ESC' στο παράθυρο προβολής για έξοδο.")

    video = GstVideoReceiver(port=port, name=f"calib_cam{CAMERA_ID}")
    window_name = f"Calibration Capture - Cam{CAMERA_ID} ({port})"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    save_interval = 1.0 / max(0.01, float(SAVE_HZ))
    last_save_t = 0.0
    saved_count = 0

    try:
        while True:
            frame, _ = video.get_latest_frame_blocking(timeout=0.1)
            if frame is None:
                continue

            now = time.monotonic()
            if now - last_save_t >= save_interval:
                img_path = os.path.join(out_dir, f"frame_{saved_count:04d}.png")
                cv2.imwrite(img_path, frame)
                saved_count += 1
                last_save_t = now
                print(f"[+] Saved {img_path}", flush=True)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("\n[*] Διακοπή από τον χρήστη (Ctrl+C).")
    finally:
        print(f"[*] Τερματισμός... Συνολικά αποθηκεύτηκαν {saved_count} frames.")
        video.stop()
        cv2.destroyAllWindows()
        sys.exit(0)


if __name__ == "__main__":
    main()
