"""Parameters of the ``mqtt_client`` node that bridges one PX4 UAV to the GCS broker.

The topic layout is the contract with the GCS (see ``px4_ros2.yaml`` in multiuav_gcs):

    muav/<device>/pub/<slot>                  telemetry, UAV -> GCS (JSON, rosbridge shape)
    muav/<device>/cmd/<key>                   fire-and-forget commands, GCS -> UAV (JSON envelope)
    muav/<device>/srv/<name>/request|response service calls, GCS -> UAV and back
    muav/<device>/status                      presence ('online' retained, 'offline' as last will)
"""

from muav_px4_offboard.core.px4_topics import fmu_out_topic
from muav_gcs_interfaces.msg import ObstacleInfo
from px4_msgs.msg import (
    BatteryStatus,
    GimbalDeviceAttitudeStatus,
    VehicleCommand,
    VehicleCommandAck,
    VehicleGlobalPosition,
    VehicleLocalPosition,
    VehicleStatus,
)

# slot -> (ROS topic base name under fmu/out, message class, rate limited, MQTT QoS, ROS queue size)
# vehicle_command_ack is an event, not a stream: it is never rate limited and keeps a deeper queue.
_FMU_TELEMETRY = {
    'position_global': ('vehicle_global_position', VehicleGlobalPosition, True, 0, 1),
    'local_position': ('vehicle_local_position', VehicleLocalPosition, True, 0, 1),
    'battery': ('battery_status', BatteryStatus, True, 0, 1),
    'vehicle_status': ('vehicle_status', VehicleStatus, True, 1, 1),
    'vehicle_command_ack': ('vehicle_command_ack', VehicleCommandAck, False, 1, 10),
    'gimbal': ('gimbal_device_attitude_status', GimbalDeviceAttitudeStatus, True, 0, 1),
}

# command key (GCS publishers:) -> (topic relative to the UAV namespace, message class, ROS QoS)
_COMMANDS = {
    'vehicle_command': ('fmu/in/vehicle_command', VehicleCommand, 'best_effort', 'volatile', 10),
}

# service key (GCS services:) -> (service relative to the UAV namespace, ROS service type)
_SERVICES = {
    'configure_mission': ('offboard/mission_load', 'muav_gcs_interfaces/srv/LoadMission'),
    'command_mission': ('offboard/mission/start_stop', 'std_srvs/srv/SetBool'),
    'offboard_command': ('offboard/command', 'muav_gcs_interfaces/srv/OffboardCommand'),
}

SERVICE_TIMEOUT_S = 5.0
DEFAULT_TTL_MS = 5000


def _ros_type(msg_cls) -> str:
    return f'{msg_cls.__module__.split(".")[0]}/msg/{msg_cls.__name__}'


def build_parameters(namespace: str, device: str, broker_host: str = 'localhost',
                     broker_port: int = 1883, telemetry_hz: float = 2.0) -> dict:
    """Return the (nested) parameter dict for the ``mqtt_client`` node of one UAV.

    ``namespace`` is the ROS namespace of the PX4 instance (e.g. ``uav_1``), ``device`` the name of
    the device in the GCS database. ``telemetry_hz`` caps every telemetry stream; 0 disables the cap.
    """
    ns = namespace.strip('/')
    prefix = f'/{ns}' if ns else ''
    if not device:
        raise ValueError('device must not be empty')
    if any(c in device for c in '+#/ '):
        raise ValueError(f"device '{device}' is not a valid MQTT topic segment")
    if telemetry_hz < 0:
        raise ValueError('telemetry_hz must be >= 0')

    ros2mqtt = {}
    for slot, (name, msg_cls, limited, qos, queue_size) in _FMU_TELEMETRY.items():
        ros2mqtt[fmu_out_topic(prefix, name, msg_cls)] = {
            'mqtt_topic': f'muav/{device}/pub/{slot}',
            'ros_type': _ros_type(msg_cls),
            'json': True,
            'advanced': {
                'ros': {'queue_size': queue_size},
                'mqtt': {'qos': qos, 'max_rate': float(telemetry_hz) if limited else 0.0},
            },
        }
    ros2mqtt[f'{prefix}/obstacle_info'] = {
        'mqtt_topic': f'muav/{device}/pub/obstacle_info',
        'ros_type': _ros_type(ObstacleInfo),
        'json': True,
        'advanced': {'mqtt': {'qos': 0, 'max_rate': float(telemetry_hz)}},
    }

    cmd = {}
    for key, (topic, msg_cls, reliability, durability, queue_size) in _COMMANDS.items():
        cmd[key] = {
            'ros_topic': f'{prefix}/{topic}',
            'ros_type': _ros_type(msg_cls),
            'mqtt_topic': f'muav/{device}/cmd/{key}',
            'default_ttl_ms': DEFAULT_TTL_MS,
            'advanced': {
                'mqtt': {'qos': 1},
                'ros': {
                    'queue_size': queue_size,
                    'qos': {'reliability': reliability, 'durability': durability},
                },
            },
        }

    srv = {}
    for name, (service, ros_type) in _SERVICES.items():
        srv[name] = {
            'ros_service': f'{prefix}/{service}',
            'ros_type': ros_type,
            'request_topic': f'muav/{device}/srv/{name}/request',
            'response_topic': f'muav/{device}/srv/{name}/response',
            'timeout': SERVICE_TIMEOUT_S,
            'default_ttl_ms': DEFAULT_TTL_MS,
            'advanced': {'mqtt': {'qos': 1}},
        }

    return {
        'broker': {'host': broker_host, 'port': int(broker_port)},
        'client': {
            'id': f'muav-{device}',
            # a clean session: the broker must not queue commands for an offline UAV
            'clean_session': True,
            # no offline buffering; the persistence files must not end up in the current directory
            'buffer': {'size': 0, 'directory': '/tmp/muav_mqtt_buffer'},
            'last_will': {
                'topic': f'muav/{device}/status',
                'message': 'offline',
                'online_message': 'online',
                'qos': 1,
                'retained': True,
            },
        },
        'bridge': {
            'ros2mqtt': {'ros_topics': list(ros2mqtt), **ros2mqtt},
            'cmd': {'commands': list(cmd), **cmd},
            'srv': {'services': list(srv), **srv},
        },
    }
