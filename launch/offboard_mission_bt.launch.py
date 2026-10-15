from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # Misión con behavior tree. Usa los mismos servicios que offboard_mission: lanzar UNO de los dos por dron.
    namespace = LaunchConfiguration('namespace')
    mav_sys_id = LaunchConfiguration('mav_sys_id')
    source = LaunchConfiguration('source')
    params_file = os.path.join(get_package_share_directory('muav_px4_offboard'), 'config', 'bt_mission.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='uav_1', description='Namespace of the PX4 instance'),
        DeclareLaunchArgument('mav_sys_id', default_value='1', description='MAVLink system ID'),
        DeclareLaunchArgument('source', default_value='auto',
                              description='Obstacle source: auto | lidar | cones'),
        Node(
            package='muav_px4_offboard',
            namespace=namespace,
            executable='offboard_mission_bt',
            name='offboard_mission_bt',
            output='screen',
            parameters=[params_file, {'namespace': namespace, 'MAV_SYS_ID': mav_sys_id}],
        ),
        Node(
            package='muav_px4_offboard',
            namespace=namespace,
            executable='perception_node',
            name='perception',
            output='screen',
            parameters=[params_file, {'namespace': namespace, 'source': source}],
        ),
        Node(
            package='muav_px4_offboard',
            namespace=namespace,
            executable='local_planner_node',
            name='local_planner',
            output='screen',
            parameters=[params_file, {'namespace': namespace}],
        ),
    ])
