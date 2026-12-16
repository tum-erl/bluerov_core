# BlueROV2 Core

ROS 2 Jazzy visual-inertial localization pipeline (AprilTags + MAVROS IMU + EKF) for BlueROV2.

## Key Features
- **Specialized Modular Nodes**: The vision pipeline is split into 4 clear, single-purpose nodes:
  - `Camera1Node`: Captures the primary camera video stream from UDP port `5600` via GStreamer.
  - `Camera2Node`: Captures the secondary camera video stream from UDP port `5604` via GStreamer (auxiliary inspection feed).
  - `LocalizationNode`: Detects AprilTags (`tagStandard41h12`), computes the 3D ROV pose using OpenCV PnP (Multi-tag SQPNP + Single-tag IPPE_SQUARE), and publishes `/rov/pose_cov` with dynamic distance & tag-count covariance.
  - `AnnotatedPublisherNode`: Draws tag overlays on the video and publishes lightweight JPEG frames only when a subscriber is actively listening (0% idle CPU overhead).
- **Zero-Copy RAM Sharing**: All 4 vision nodes run inside a single process (`MultiThreadedExecutor`) and exchange raw frames directly through thread-safe in-RAM ring buffers, keeping zero network or ROS serialization latency.
- **Sensor Fusion (EKF + IMU)**: Uses `robot_localization` (`ekf_node`) to fuse AprilTag visual poses (`/rov/pose_cov`) with Pixhawk IMU telemetry via MAVROS (`/mavros/imu/data`) for smooth 30 Hz state estimation (`/rov/odometry/filtered`) even during temporary tag occlusions.
- **Synchronized Record & Offline Replay**: Record live Camera 1 video and MAVROS IMU data simultaneously (`record_data`) and replay them offline (`replay_data`) to test the full EKF pipeline without the physical robot.
- **Foxglove Studio Integration**: Zero-latency JPEG-compressed video streaming (960x540 downscaled) with 1MB websocket buffer limits and full 3D URDF model tracking.

---

## 1. Quick Start with Docker

### A. Build the Docker Image
From the repository root:
```bash
cd docker
docker build -t bluerov_core .
```

### B. Launch the Container
```bash
./run.sh
```
*(This mounts your workspace inside the container at `/root/ros2_ws`).*

### C. Build the Workspace
Inside the container terminal:
```bash
colcon build --packages-select bluerov_core --symlink-install
source install/setup.bash
```

To open additional terminals inside the same running container, run inside the new terminal:
```bash
docker exec -it ros2_container bash
```
```bash
source install/setup.bash
```

---

## 2. Live Operation with EKF (Connected to BlueROV2)

When connected to the physical BlueROV2, run the full visual-inertial + depth EKF pipeline:

1. **Terminal 1** (MAVROS link to BlueROV2 autopilot over UDP `14550`:
   ```bash
   ros2 launch bluerov_core mavros.launch.py
   ```

2. **Terminal 2** (Vision, Dual-Camera AprilTag Localization, Depth Bridge, URDF & Foxglove Bridge):
   ```bash
   ros2 launch bluerov_core system.launch.py
   ```

3. **Terminal 3** (Extended Kalman Filter — fuses `/rov/cam1/pose_cov`, `/rov/cam2/pose_cov`, `/rov/depth_pose`, and `/mavros/imu/data`):
   ```bash
   ros2 launch bluerov_core ekf.launch.py
   ```

4. **Foxglove Studio**: Open Foxglove Studio and connect to `ws://localhost:8765` (or `ws://<HOST_IP>:8765`).

> **Note (Decoupled Launch):** Instead of `system.launch.py`, you can launch vision and visualization separately using `ros2 launch bluerov_core localization.launch.py` and `ros2 launch bluerov_core visualization.launch.py`.

> **Note (Running without IMU or Depth Sensor):** If IMU or depth telemetry is unavailable, open `config/ekf.yaml` and set all entries of `imu0_config` (for IMU) or `pose1_config` (for depth) to `false`. The EKF will cleanly continue fusing the remaining active sensors.

---

## 3. Offline Replay with EKF

Replays a recorded dataset (`video1.mp4`, `video2.mp4`, `imu.csv`, `pressure.csv`) synchronously on a shared timeline so you can test the full EKF pipeline offline:

1. **Terminal 1** (Synchronized Replayer — automatically picks the latest `recordings/rec_*` folder):
   ```bash
   ros2 run bluerov_core replay_data --ros-args -p loop:=true
   ```
   *(To specify a recording: `-p data_dir:=recordings/rec_foldername`)*

2. **Terminal 2** (Vision, Dual-Camera AprilTag Localization, Depth Bridge, URDF & Foxglove Bridge):
   ```bash
   ros2 launch bluerov_core system.launch.py
   ```

3. **Terminal 3** (Extended Kalman Filter):
   ```bash
   ros2 launch bluerov_core ekf.launch.py
   ```

4. **Foxglove Studio**: Open Foxglove Studio and connect to `ws://localhost:8765` (or `ws://<HOST_IP>:8765`).

> **Note:** As in live operation, you can replace `system.launch.py` with `localization.launch.py` + `visualization.launch.py`, and disable any missing sensor in `config/ekf.yaml` by setting its `*_config` array to `false`.

---

## 4. Calibration & Offline Tools

### Calibration Scripts (`bluerov_core/calibration/`)
- **Live Dual-Camera AprilTag Preview** (ports `5600` & `5604`, safe if one camera is disconnected):
  ```bash
  python3 bluerov_core/calibration/activate_cameras.py
  ```
- **Capture Video Frames for Calibration** (set `CAMERA_ID = 1` or `2` and `SAVE_HZ` at the top of the script; saves to `recordings/calibration_<YYYYMMDD_HHMMSS>/`):
  ```bash
  python3 bluerov_core/calibration/take_video_frames.py
  ```
- **Camera Intrinsics Calibration** (set `CAMERA_ID = 1` or `2` and `CALIBRATION_SOURCE` at the top; outputs intrinsics to `.txt` ready for copy-paste to `common.py`):
  ```bash
  python3 bluerov_core/calibration/calibrate_camera.py
  ```
- **Automatic 3D Tag-Map Calibration** (set `CAMERA_ID = 1` or `2` and `DEFAULT_VIDEO` at the top, or pass `--video`):
  ```bash
  python3 bluerov_core/calibration/calibrate_tag_map.py --video recordings/rec_.../video.mp4
  ```
- **Camera 2 Extrinsics Calibration (`CAMERA2_TO_BODY_OFFSET` & `R_CAM2_OPT_TO_BODY`)**:
  1. Place a large AprilTag grid and find it's tag map with **Camera 1** using calibrate_tag_map.py. Copy-paste this tag map to the CALIBRATION_TAG_MAP inside find_camera2_position.py.
  2. Run
     ```bash
     python3 bluerov_core/calibration/find_camera2_position.py
     ```
     and move the BlueROV so that **Camera 1** and **Camera 2** see tags from that same tag map simultaneously. After capturing 60 frames that both cameras see the tag map, the cameras stop, and the extrinsics of camera 2 are calculated. 
  3. Copy the printed `CAMERA2_TO_BODY_OFFSET` and `R_CAM2_OPT_TO_BODY` values into `bluerov_core/common.py`.

### Offline & Visualization Tools
- **Synchronized Data Recorder** (records Cam1 `5600`, Cam2 `5604`, MAVROS IMU, and Bar30 pressure into `recordings/rec_<YYYYMMDD_HHMMSS>/`):
  ```bash
  ros2 run bluerov_core record_data
  ```
- **Synchronized Data Replayer**:
  ```bash
  ros2 run bluerov_core replay_data --ros-args -p loop:=true
  ```
- **Real-Time Covariance Bar Chart (10 Hz)** (displays position std dev in cm and orientation std dev in deg):
  ```bash
  ros2 run bluerov_core cov_matrix
  # Or for Camera 2:
  ros2 run bluerov_core cov_matrix --ros-args -p topic:=/rov/cam2/pose_cov
  ```

> **Note:** Before running Live Operation or Offline Replay, make sure you have selected the appropriate camera calibration parameters (**air** vs **water**) inside `bluerov_core/common.py`.

---

## 4. Foxglove Studio Configuration

1. Open **Foxglove Studio** and connect to `ws://localhost:8765` (or `ws://<HOST_IP>:8765`).
2. Add panels:
   - **Image Panel 1**: Subscribe to `/camera/image_annotated` (Primary navigation camera with detected tags).
   - **Image Panel 2**: Subscribe to `/camera2/image_annotated` (Secondary camera feed with tag overlays).
   - **3D Panel**: 
     - Set Fixed Frame: `world`
     - Enable **URDF** (`/robot_description`)
     - Enable **Markers** (`/rov/tags_markers`)
     - Enable **Pose** (`/rov/pose`)
   - **Teleplot / State**: Subscribe to `/rov/pose_human_readable` for live text telemetry.

---

## 5. Topics Summary

| Topic | Type | Description |
|---|---|---|
| `/camera/image_annotated` | `sensor_msgs/CompressedImage` | Primary camera feed with multi-colored AprilTag overlays (on-demand) |
| `/camera2/image_annotated` | `sensor_msgs/CompressedImage` | Secondary inspection feed with green tag outlines (on-demand) |
| `/rov/pose` | `geometry_msgs/PoseStamped` | Raw 6-DoF AprilTag pose in FLU world coordinates (published only when tags are visible) |
| `/rov/pose_cov` | `geometry_msgs/PoseWithCovarianceStamped` | Raw 6-DoF AprilTag pose with dynamic distance & tag-count covariance (input to EKF) |
| `/mavros/imu/data` | `sensor_msgs/Imu` | IMU orientation, angular velocity, and linear acceleration from MAVROS / `replay_data` |
| `/mavros/imu/static_pressure` | `sensor_msgs/FluidPressure` | Raw Bar30 static pressure (Pa) from MAVROS |
| `/rov/depth_pose` | `geometry_msgs/PoseWithCovarianceStamped` | Depth pose (Z) derived from static pressure (differential input to EKF) |
| `/rov/depth_m` | `std_msgs/Float64` | Depth in meters relative to reference pressure $P_0$ |
| `/rov/odometry/filtered` | `nav_msgs/Odometry` | Fused 30 Hz 6-DoF state estimation output from `robot_localization` (`ekf_node`) |
| `/rov/tags_markers` | `visualization_msgs/MarkerArray` | 3D visual cubes of active AprilTags in the world |
| `/rov/pose_human_readable`| `std_msgs/String` | Human-readable XYZ (m) and RPY (degrees) telemetry string |
| `/robot_description` | `std_msgs/String` | BlueROV2 URDF description for 3D visualizers |
| `/tf` / `/tf_static` | `tf2_msgs/TFMessage` | Dynamic ROV transforms and static tag locations |

**Quick Pressure & Depth Monitoring:**
```bash
ros2 topic echo /mavros/imu/static_pressure   # Raw pressure (Pa)
ros2 topic echo /rov/depth_m                  # Depth (m)
```

---

## 6. Experimental Setup & Results

Live water tank experiments demonstrating real-time AprilTag visual localization, tracking, and dual-camera monitoring:

<p align="center">
  <img src="image1.jpg" alt="Experiment Setup" width="48%">
  <img src="image2.jpg" alt="Foxglove Studio View" width="48%">
</p>
