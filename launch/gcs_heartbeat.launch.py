from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Simulation only: fakes the GCS heartbeat PX4 needs to arm when NAV_DLL_ACT > 0
    namespace = LaunchConfiguration('namespace', default='uav_1')

    return LaunchDescription([
        DeclareLaunchArgument(
            'namespace',
            default_value='uav_1',
            description='Namespace of the PX4 instance (uXRCE-DDS namespace)'
        ),
        Node(
            package='muav_px4_offboard',
            namespace=namespace,
            executable='gcs_heartbeat',
            name='gcs_heartbeat',
            output='screen',
            parameters=[{'namespace': namespace}]
        )
    ])
