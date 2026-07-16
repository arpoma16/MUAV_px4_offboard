from launch import LaunchDescription
from launch_ros.actions import Node


# Definicion de los UAV mock a levantar. Posiciones tomadas del launch
# ROS1 de aerialcore_gui (uavServices.py). El campo 'category' de DJI no
# aplica en px4_msgs, se omite; el sys_id se deriva del numero de UAV.
UAVS = [
    {'ns': 'uav_1', 'sys_id': 1, 'lat': 37.193646,        'lon': -6.70293},
    {'ns': 'uav_2', 'sys_id': 2, 'lat': 37.13420794229263, 'lon': -6.472052460750604},
    {'ns': 'uav_3', 'sys_id': 3, 'lat': 37.134207942,      'lon': -6.472052460750604},
]

# Carpeta simulada de medios del UAV: mismo default que uav_mock.launch.py.
# 'mission' (origen) queda compartida entre los 3 mocks; el destino de
# descarga se separa por namespace dentro del nodo.
MEDIA_PATH = '/root/ros2_ws/src/external/uav_media'


def generate_launch_description():
    nodes = []
    for uav in UAVS:
        nodes.append(Node(
            package='muav_gcs_offboard',
            namespace=uav['ns'],
            executable='uav_mock',
            name='uav_mock',
            output='screen',
            parameters=[{
                'MAV_SYS_ID': uav['sys_id'],
                'namespace': uav['ns'],
                'home_lat': uav['lat'],
                'home_lon': uav['lon'],
                'home_alt': 0.0,
                'media_path': MEDIA_PATH,
            }]
        ))

    return LaunchDescription(nodes)
