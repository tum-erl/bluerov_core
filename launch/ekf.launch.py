import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('bluerov_core')
    ekf_config_path = os.path.join(pkg_share, 'config', 'ekf.yaml')

    return LaunchDescription([
        # 1. Static TF: rov -> base_link (frame_id του MAVROS IMU)
        # Επιτρέπει στο EKF να μετασχηματίζει τις μετρήσεις του /mavros/imu/data στο rov frame
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='rov_to_imu_tf',
            arguments=['0', '0', '0', '0', '0', '0', 'rov', 'base_link']
        ),

        # 2. Depth Bridge Node (μετατρέπει /mavros/imu/static_pressure -> /rov/depth_pose)
        Node(
            package='bluerov_core',
            executable='depth_node',
            name='depth_node',
            output='screen',
            parameters=[{
                'fluid_density': 1000.0,   # 1000.0 (δεξαμενή), 1025.0 (θάλασσα), 1.225 (αέρας)
                'depth_variance': 0.0004,
            }]
        ),

        # 3. Extended Kalman Filter (EKF) Node από το robot_localization
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[ekf_config_path],
            remappings=[
                ('odometry/filtered', '/rov/odometry/filtered')
            ]
        )
    ])
