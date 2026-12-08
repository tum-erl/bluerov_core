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
*(This mounts your workspace inside the container at `/root/ros2_ws` and forwards network/X11 graphics).*

### C. Build the Workspace
Inside the container terminal:
```bash
colcon build --packages-select bluerov_core --symlink-install
source install/setup.bash
```

To open additional terminals inside the same running container, run:
```bash
docker exec -it ros2_container bash
```
And inside the new terminal:
```bash
source install/setup.bash
```

---

## 2. Live Operation (Connected to BlueROV2)

When connected to the physical BlueROV2, you can launch the system according to your operational needs:

### Option A: All-in-One Master Launch (Recommended for full operation)
Starts the entire system (Core Localization + 3D URDF + Foxglove Bridge) in a single command:
```bash
ros2 launch bluerov_core system.launch.py
```

### Option B: Decoupled Operation (Headless & On-Demand UI)

#### Terminal 1: Core Localization (Headless)
Runs only the cameras, AprilTag PnP localization, and pose publishing:
```bash
ros2 launch bluerov_core localization.launch.py
```
*Optional parameters:*
```bash
ros2 launch bluerov_core localization.launch.py cam1_port:=5600 cam2_port:=5604 enable_cam2:=true
```

#### Terminal 2: Visualization & Foxglove Bridge
Publishes the robot URDF model and starts the Foxglove WebSocket bridge (`ws://localhost:8765`):
```bash
ros2 launch bluerov_core visualization.launch.py
```

### Option C: Full Sensor Fusion (AprilTags + MAVROS IMU + EKF)

1. **Terminal 1** (MAVROS link to BlueROV2 autopilot over UDP `14550`):
   ```bash
   ros2 launch bluerov_core mavros.launch.py
   ```
   *(Optional: verify live IMU telemetry in another terminal with `ros2 run bluerov_core imu_checker`)*

2. **Terminal 2** (Vision & AprilTags — disable vision TF so EKF is the sole `world -> rov` TF broadcaster):
   ```bash
   ros2 launch bluerov_core localization.launch.py publish_tf:=false
   ```

3. **Terminal 3** (Extended Kalman Filter — fuses `/rov/pose_cov` + `/mavros/imu/data`):
   ```bash
   ros2 launch bluerov_core ekf.launch.py
   ```

4. **Terminal 4** (Optional — 3D URDF & Foxglove Bridge):
   ```bash
   ros2 launch bluerov_core visualization.launch.py
   ```

---

## 3. Recording & Offline Testing

### A. Synchronized Camera 1 + IMU Recording (on the BlueROV2)
Records Camera 1 video (`video.mp4`), frame timestamps (`frames.csv`), and MAVROS IMU telemetry (`imu.csv`) on a common clock into `recordings/rec_<YYYYMMDD_HHMMSS>/`:

1. **Terminal 1** (Start MAVROS):
   ```bash
   ros2 launch bluerov_core mavros.launch.py
   ```
2. **Terminal 2** (Start synchronized recorder — press `Ctrl+C` to stop & save):
   ```bash
   ros2 run bluerov_core record_data
   ```

### B. Full EKF Offline Replay (Camera 1 + IMU)
Replays a recorded session synchronously — streaming H.264 UDP video to `127.0.0.1:5600` and publishing `/mavros/imu/data` — so you can test the entire EKF pipeline offline:

1. **Terminal 1** (Start synchronized replayer — automatically picks the latest `recordings/rec_*` folder):
   ```bash
   ros2 run bluerov_core replay_data --ros-args -p loop:=true
   ```
   *(To specify a recording: `-p data_dir:=recordings/rec_YYYYMMDD_HHMMSS`)*

2. **Terminal 2** (Vision & AprilTags with `publish_tf:=false`):
   ```bash
   ros2 launch bluerov_core localization.launch.py enable_cam2:=false publish_tf:=false
   ```

3. **Terminal 3** (Extended Kalman Filter):
   ```bash
   ros2 launch bluerov_core ekf.launch.py
   ```

4. **Terminal 4** (Optional — Foxglove Visualization):
   ```bash
   ros2 launch bluerov_core visualization.launch.py
   ```

### C. Camera-Only Offline Replay (Vision Only)
You can also replay any standalone `.mp4` video *(captured with `bluerov_core/0take_video.py`)* without IMU/EKF:

1. **Terminal 1** (Start simulated Camera 1 stream):
   ```bash
   ros2 run bluerov_core replay_camera --loop
   ```
   *(Or specify a file: `ros2 run bluerov_core replay_camera --video recordings/video_tag2_only.mp4 --loop`)*

2. **Terminal 2** (Launch vision & Foxglove):
   ```bash
   ros2 launch bluerov_core system.launch.py enable_cam2:=false
   ```

> **Note:** Before running either Live Operation or Offline Testing, make sure you have selected the appropriate camera calibration parameters (**air** vs **water**) inside `bluerov_core/common.py`.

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
