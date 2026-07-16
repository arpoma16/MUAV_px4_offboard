from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    namespace = LaunchConfiguration('namespace', default='px4_3')
    mav_sys_id = LaunchConfiguration('mav_sys_id', default='3')
    home_lat = LaunchConfiguration('home_lat', default='37.193646')
    home_lon = LaunchConfiguration('home_lon', default='-6.702930')
    home_alt = LaunchConfiguration('home_alt', default='0.0')
    media_path = LaunchConfiguration('media_path', default='/root/ros2_ws/src/external/uav_media')

    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='px4_3',
                              description='Namespace of the nodes'),
        DeclareLaunchArgument('mav_sys_id', default_value='3',
                              description='MAVLink system ID'),
        DeclareLaunchArgument('home_lat', default_value='37.193646',
                              description='Home latitude (deg)'),
        DeclareLaunchArgument('home_lon', default_value='-6.702930',
                              description='Home longitude (deg)'),
        DeclareLaunchArgument('home_alt', default_value='0.0',
                              description='Home altitude AMSL (m)'),
        DeclareLaunchArgument('media_path', default_value='/root/ros2_ws/src/external/uav_media',
                              description='Carpeta simulada de medios del UAV '
                                          '(carpeta "mission" de origen compartida)'),
        Node(
            package='muav_gcs_offboard',
            namespace=namespace,
            executable='uav_mock',
            name='uav_mock',
            output='screen',
            parameters=[
                {'MAV_SYS_ID': mav_sys_id},
                {'namespace': namespace},
                {'home_lat': home_lat},
                {'home_lon': home_lon},
                {'home_alt': home_alt},
                {'media_path': media_path},
            ]
        )
    ])
