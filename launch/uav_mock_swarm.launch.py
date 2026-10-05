from launch import LaunchDescription
from launch_ros.actions import Node


# Definicion de los UAV mock a levantar. Posiciones tomadas del launch
# ROS1 de aerialcore_gui (uavServices.py). El campo 'category' de DJI no
# aplica en px4_msgs, se omite; el sys_id se deriva del numero de UAV.
UAVS = [
    {'ns': 'uav_1', 'sys_id': 1, 'lat': 41.68803777954027, 'lon': -8.84789936476065},
    {'ns': 'uav_2', 'sys_id': 2, 'lat': 41.68688865617263, 'lon': -8.847684469963049},
    {'ns': 'uav_6', 'sys_id': 6, 'lat': 37.41018408795705, 'lon': -6.036974571187756},
    {'ns': 'uav_7', 'sys_id': 7, 'lat': 37.41012047069897, 'lon': -6.036972750925855},
]
UAVS_winturbine = [
    {'ns': 'uav_1', 'sys_id': 1, 'lat': 41.68803777954027, 'lon': -8.84789936476065},
    {'ns': 'uav_2', 'sys_id': 2, 'lat': 41.68688865617263, 'lon': -8.847684469963049},
    {'ns': 'uav_3', 'sys_id': 3, 'lat': 41.68763451789778, 'lon': -8.847828073485317},
    {'ns': 'uav_4', 'sys_id': 4, 'lat': 41.68721477592135, 'lon': -8.847738382105177},
]
UAVS_BUILINGS = [
    {'ns': 'uav_5', 'sys_id': 5, 'lat': 37.41024770516164, 'lon': -6.036976391450395},
    {'ns': 'uav_6', 'sys_id': 6, 'lat': 37.41018408795705, 'lon': -6.036974571187756},
    {'ns': 'uav_7', 'sys_id': 7, 'lat': 37.41012047069897, 'lon': -6.036972750925855},
]
UAVS_Donana = [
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
            package='muav_px4_offboard',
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
