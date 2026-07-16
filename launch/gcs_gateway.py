from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory

import os

def generate_launch_description():
    # Argumento para el Namespace (por defecto vacío)
    ns_arg = DeclareLaunchArgument('robot_ns', default_value='robot_hmi')
    config = os.path.join(get_package_share_directory('muav_gcs_offboard'), 'config', 'topics.yaml')


    gateway_node = Node(
        package='muav_gcs_offboard',
        executable='hmi_gateway_node.py',
        namespace=LaunchConfiguration('robot_ns'),
        parameters=[config],
        output='screen'
    )

    return LaunchDescription([
        ns_arg,
        gateway_node
    ])