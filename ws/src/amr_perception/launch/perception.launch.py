"""Start the simulation together with the perception nodes."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('amr_perception')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('view', default_value='true'),
        DeclareLaunchArgument('floor', default_value='true'),
        DeclareLaunchArgument('weights', default_value='/ws/weights/yolo11n.pt'),
        DeclareLaunchArgument('floor_weights', default_value='/ws/weights/floor_yolo11n-seg.pt'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'sim.launch.py')),
            launch_arguments={'gui': LaunchConfiguration('gui'),
                              'view': LaunchConfiguration('view'),
                              'image': '/perception/image'}.items()),
        Node(package='amr_perception', executable='detector_node.py', output='screen',
             parameters=[{'use_sim_time': True, 'weights': LaunchConfiguration('weights')}]),
        Node(package='amr_perception', executable='floor_node.py', output='screen',
             parameters=[{'use_sim_time': True, 'weights': LaunchConfiguration('floor_weights')}],
             condition=IfCondition(LaunchConfiguration('floor'))),
        Node(package='amr_perception', executable='viewer_node.py', output='screen',
             parameters=[{'use_sim_time': True}]),
    ])
