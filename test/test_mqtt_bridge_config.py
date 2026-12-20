import pytest

from muav_px4_offboard.gcs.mqtt_bridge_config import build_parameters


def params(**kwargs):
    return build_parameters(**{'namespace': 'uav_1', 'device': 'dron1', **kwargs})


def test_telemetry_topics_follow_gcs_contract_and_px4_versions():
    ros2mqtt = params()['bridge']['ros2mqtt']
    slots = {ros2mqtt[t]['mqtt_topic'] for t in ros2mqtt['ros_topics']}
    assert slots == {f'muav/dron1/pub/{s}' for s in (
        'position_global', 'local_position', 'battery', 'vehicle_status',
        'vehicle_command_ack', 'gimbal', 'obstacle_info')}
    # versioned names come from the installed px4_msgs (see px4_topics.fmu_out_topic)
    assert '/uav_1/fmu/out/vehicle_status_v4' in ros2mqtt['ros_topics']
    assert '/uav_1/fmu/out/vehicle_global_position' in ros2mqtt['ros_topics']
    assert '/uav_1/fmu/out/gimbal_device_attitude_status' in ros2mqtt['ros_topics']
    assert all(ros2mqtt[t]['json'] and ros2mqtt[t]['ros_type'] for t in ros2mqtt['ros_topics'])


def test_every_stream_is_capped_except_command_ack():
    ros2mqtt = params(telemetry_hz=5.0)['bridge']['ros2mqtt']
    rates = {ros2mqtt[t]['mqtt_topic'].rsplit('/', 1)[1]: ros2mqtt[t]['advanced']['mqtt']['max_rate']
             for t in ros2mqtt['ros_topics']}
    assert rates.pop('vehicle_command_ack') == 0.0
    assert set(rates.values()) == {5.0}


def test_commands_use_px4_qos_and_gcs_topics():
    cmd = params()['bridge']['cmd']
    assert cmd['commands'] == ['vehicle_command']
    vc = cmd['vehicle_command']
    assert vc['ros_topic'] == '/uav_1/fmu/in/vehicle_command'
    assert vc['ros_type'] == 'px4_msgs/msg/VehicleCommand'
    assert vc['mqtt_topic'] == 'muav/dron1/cmd/vehicle_command'
    assert vc['default_ttl_ms'] == 5000
    assert vc['advanced']['mqtt']['qos'] == 1
    assert vc['advanced']['ros']['queue_size'] == 10
    assert vc['advanced']['ros']['qos'] == {
        'reliability': 'best_effort',
        'durability': 'volatile',
    }


def test_services_use_namespace_and_gcs_topics():
    srv = params()['bridge']['srv']
    assert srv['services'] == ['configure_mission', 'command_mission', 'offboard_command']
    assert srv['command_mission']['ros_service'] == '/uav_1/offboard/mission/start_stop'
    assert srv['command_mission']['ros_type'] == 'std_srvs/srv/SetBool'
    assert srv['configure_mission']['request_topic'] == 'muav/dron1/srv/configure_mission/request'
    assert srv['configure_mission']['response_topic'] == 'muav/dron1/srv/configure_mission/response'
    assert srv['configure_mission']['timeout'] < 8.0  # shorter than the GCS timeout
    assert srv['configure_mission']['default_ttl_ms'] == 5000
    assert srv['offboard_command']['ros_service'] == '/uav_1/offboard/command'
    assert srv['offboard_command']['ros_type'] == 'muav_gcs_interfaces/srv/OffboardCommand'


def test_presence_and_clean_session():
    client = params()['client']
    assert client['clean_session'] is True
    assert client['buffer']['size'] == 0  # never queue messages for an offline UAV
    assert client['last_will']['topic'] == 'muav/dron1/status'
    assert client['last_will']['message'] == 'offline'
    assert client['last_will']['online_message'] == 'online'
    assert client['last_will']['retained'] is True


def test_empty_namespace_gives_root_topics():
    bridge = params(namespace='')['bridge']
    assert '/fmu/out/vehicle_global_position' in bridge['ros2mqtt']['ros_topics']
    assert bridge['cmd']['vehicle_command']['ros_topic'] == '/fmu/in/vehicle_command'
    assert bridge['srv']['command_mission']['ros_service'] == '/offboard/mission/start_stop'


@pytest.mark.parametrize('device', ['', 'a/b', 'a b', 'a+', 'a#'])
def test_invalid_device_is_rejected(device):
    with pytest.raises(ValueError):
        params(device=device)
