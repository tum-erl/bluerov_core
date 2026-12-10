#!/usr/bin/env python3
"""
BlueROV2 Direct Video Stream Viewer with AprilTag Detection
- Λαμβάνει H.264 stream μέσω UDP απευθείας σε GRAY8.
- Εντοπίζει AprilTags χρησιμοποιώντας τη βιβλιοθήκη pupil_apriltags.
- Σχεδιάζει πράσινο τετράγωνο γύρω από κάθε tag και αναγράφει το Tag ID.
"""

import os
import sys
import threading
import time

os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import cv2
import gi
import numpy as np
import pupil_apriltags as apriltag

gi.require_version("Gst", "1.0")
from gi.repository import Gst

# ==============================================================================
# ΡΥΘΜΙΣΕΙΣ APRILTAG
# ==============================================================================
# Επίλεξε την οικογένεια των tags σου:
# Επιλογές: 'tagStandard41h12', 'tag36h11', 'tag25h9', 'tag16h5', 'tagCircle21h7', κ.λπ.
TAG_FAMILY = "tagStandard41h12"

CAM1_PORT = 5600
CAM2_PORT = 5604


# ==============================================================================
# BLUEROV2 VIDEO CAPTURE CLASS
# ==============================================================================
class Video:
    """BlueROV video capture class με βελτιστοποιημένο GRAY8 GStreamer pipeline."""

    def __init__(self, port=5600):
        Gst.init(None)

        self.port = port
        self.latest_frame = None
        self.running = True
        self.condition = threading.Condition()

        self.video_source = (
            f"udpsrc port={self.port} "
            f'caps="application/x-rtp, media=video, clock-rate=90000, encoding-name=H264, payload=96" ! '
            f"rtpjitterbuffer latency=0 drop-on-latency=true"
        )
        self.video_codec = "! rtph264depay ! h264parse ! avdec_h264 max-threads=2"
        self.video_decode = "! videoconvert ! video/x-raw, format=GRAY8"
        self.video_sink_conf = (
            "! appsink name=appsink0 emit-signals=true sync=false max-buffers=1 drop=true"
        )

        self.video_pipe = None
        self.video_sink = None

        self.run()

    def start_gst(self, config=None):
        if not config:
            config = [
                "videotestsrc",
                "! videoconvert ! video/x-raw, format=GRAY8",
                "! appsink name=appsink0",
            ]

        command = " ".join(config)
        self.video_pipe = Gst.parse_launch(command)
        self.video_sink = self.video_pipe.get_by_name("appsink0")
        self.video_pipe.set_state(Gst.State.PLAYING)

    @staticmethod
    def gst_to_opencv(sample):
        """Εξάγει απευθείας 2D uint8 NumPy array (H, W) για Grayscale εικόνα."""
        buf = sample.get_buffer()
        caps_structure = sample.get_caps().get_structure(0)
        h = caps_structure.get_value("height")
        w = caps_structure.get_value("width")

        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            return None

        try:
            frame = np.ndarray((h, w), buffer=map_info.data, dtype=np.uint8).copy()
            return frame
        finally:
            buf.unmap(map_info)

    def run(self):
        self.start_gst([
            self.video_source,
            self.video_codec,
            self.video_decode,
            self.video_sink_conf,
        ])
        self.video_sink.connect("new-sample", self.callback)

    def callback(self, sink):
        sample = sink.emit("pull-sample")
        if sample:
            frame = self.gst_to_opencv(sample)
            if frame is not None:
                with self.condition:
                    self.latest_frame = frame
                    self.condition.notify()

        return Gst.FlowReturn.OK

    def get_latest_frame_blocking(self):
        """Μπλοκάρει αποδοτικά μέχρι να φτάσει νέο frame."""
        with self.condition:
            while self.latest_frame is None and self.running:
                self.condition.wait(timeout=0.1)

            if not self.running:
                return None

            frame = self.latest_frame
            self.latest_frame = None  # Consume frame
            return frame

    def get_latest_frame_nowait(self):
        """Επιστρέφει το τελευταίο frame αν υπάρχει, αλλιώς None χωρίς να μπλοκάρει."""
        with self.condition:
            if self.latest_frame is None:
                return None
            frame = self.latest_frame
            self.latest_frame = None
            return frame

    def stop(self):
        self.running = False
        with self.condition:
            self.condition.notify_all()
        if self.video_pipe:
            self.video_pipe.set_state(Gst.State.NULL)


# ==============================================================================
# MAIN SCRIPT
# ==============================================================================
def main():
    print(f"[*] Εκκίνηση ανιχνευτή AprilTag για οικογένεια: '{TAG_FAMILY}'")
    detector = apriltag.Detector(
        families=TAG_FAMILY,
        nthreads=4,
        quad_decimate=2.0,  # Υποδειγματοληψία για ταχύτερο εντοπισμό (μειώστε σε 1.0 για μακρινά tags)
        quad_sigma=0.0,
        refine_edges=1,
    )

    print(f"[*] Αναμονή για ροή βίντεο στις θύρες UDP {CAM1_PORT} (Cam1) & {CAM2_PORT} (Cam2)...")
    print("[*] Πατήστε 'q' ή 'ESC' στο παράθυρο προβολής για έξοδο.")

    streams = []
    for label, port in [("Cam1", CAM1_PORT), ("Cam2", CAM2_PORT)]:
        try:
            vid = Video(port=port)
            win = f"BlueROV2 {label} ({port}) - {TAG_FAMILY}"
            streams.append({
                "label": label,
                "port": port,
                "video": vid,
                "window": win,
                "first_frame": True,
                "window_created": False,
            })
        except Exception as e:
            print(f"[!] Αδυναμία εκκίνησης {label} (port {port}): {e}")

    def _draw_tags(gray_frame):
        tags = detector.detect(gray_frame)
        display_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        for tag in tags:
            corners = tag.corners.astype(int)
            cv2.polylines(
                display_frame,
                [corners.reshape((-1, 1, 2))],
                isClosed=True,
                color=(0, 255, 0),
                thickness=3,
            )
            cx, cy = int(tag.center[0]), int(tag.center[1])
            cv2.circle(display_frame, (cx, cy), 5, (0, 0, 255), -1)
            text_origin = (corners[0][0], max(0, corners[0][1] - 10))
            cv2.putText(
                display_frame,
                f"ID: {tag.tag_id}",
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        return display_frame

    try:
        while True:
            any_frame = False
            for s in streams:
                gray_frame = s["video"].get_latest_frame_nowait()
                if gray_frame is None:
                    continue
                any_frame = True

                if s["first_frame"]:
                    print(f"[+] {s['label']} ({s['port']}): Ελήφθησαν δεδομένα! Ανάλυση: {gray_frame.shape[1]}x{gray_frame.shape[0]}")
                    s["first_frame"] = False

                if not s["window_created"]:
                    cv2.namedWindow(s["window"], cv2.WINDOW_NORMAL)
                    s["window_created"] = True

                cv2.imshow(s["window"], _draw_tags(gray_frame))

            if not any_frame:
                time.sleep(0.01)

            if any(s["window_created"] for s in streams):
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
            else:
                time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n[*] Διακοπή από τον χρήστη (Ctrl+C).")
    finally:
        print("[*] Τερματισμός GStreamer και κλείσιμο παραθύρων...")
        for s in streams:
            s["video"].stop()
        cv2.destroyAllWindows()
        sys.exit(0)


if __name__ == "__main__":
    main()