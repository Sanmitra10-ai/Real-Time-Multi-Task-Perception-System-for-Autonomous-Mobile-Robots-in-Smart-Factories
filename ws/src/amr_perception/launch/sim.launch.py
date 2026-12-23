"""Start the factory, spawn the AMR, bridge its topics and show its camera."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('amr_perception')
    world = os.path.join(pkg, 'worlds', 'factory.sdf')
    # gui:=false runs Gazebo without its window, which saves GPU memory
    gz_args = PythonExpression([
        "'-r ' + ('' if '", LaunchConfiguration('gui'),
        f"' == 'true' else '-s --headless-rendering ') + '{world}'"])

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('view', default_value='true'),
        DeclareLaunchArgument('image', default_value='/camera/image'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items()),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-world', 'factory', '-name', 'amr',
                        '-file', os.path.join(pkg, 'models', 'amr', 'model.sdf'),
                        '-x', '-8', '-y', '0', '-z', '0.02']),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             parameters=[{'config_file': os.path.join(pkg, 'config', 'bridge.yaml'),
                          'use_sim_time': True}]),
        # Camera position on the robot, in the usual optical axes (z forward)
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--x', '0.33', '--z', '0.62', '--roll', '-1.5708', '--yaw', '-1.5708',
                        '--frame-id', 'base_link', '--child-frame-id', 'camera_optical_frame'],
             parameters=[{'use_sim_time': True}]),
        Node(package='rqt_image_view', executable='rqt_image_view',
             arguments=[LaunchConfiguration('image')],
             condition=IfCondition(LaunchConfiguration('view'))),
    ])
