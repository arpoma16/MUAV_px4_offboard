import pytest

from muav_px4_offboard.gcs.mqtt_bridge_config import build_parameters


def params(**kwargs):
    return build_parameters(**{'namespace': 'uav_1', 'device': 'dron1', **kwargs})


def test_telemetry_topics_follow_gcs_contract_and_px4_versions():
    ros2mqtt = params()['bridge']['ros2mqtt']
    slots = {ros2mqtt[t]['mqtt_topic'] for t in ros2mqtt['ros_topics']}
    assert slots == {f'muav/dron1/pub/{s}' for s in (
        'position_global', 'local_position', 'battery', 'vehicle_status',
        'vehicle_command_ack', 'obstacle_info')}
    # versioned names come from the installed px4_msgs (see px4_topics.fmu_out_topic)
    assert '/uav_1/fmu/out/vehicle_status_v4' in ros2mqtt['ros_topics']
    assert '/uav_1/fmu/out/vehicle_global_position' in ros2mqtt['ros_topics']
    assert all(ros2mqtt[t]['json'] and ros2mqtt[t]['ros_type'] for t in ros2mqtt['ros_topics'])


def test_every_stream_is_capped_except_command_ack():
    ros2mqtt = params(telemetry_hz=5.0)['bridge']['ros2mqtt']
    rates = {ros2mqtt[t]['mqtt_topic'].rsplit('/', 1)[1]: ros2mqtt[t]['advanced']['mqtt']['max_rate']
             for t in ros2mqtt['ros_topics']}
    assert rates.pop('vehicle_command_ack') == 0.0
    assert set(rates.values()) == {5.0}


def test_services_use_namespace_and_gcs_topics():
    srv = params()['bridge']['srv']
    assert srv['services'] == ['configureMission', 'commandMission']
    assert srv['commandMission']['ros_service'] == '/uav_1/offboard/mission/start_stop'
    assert srv['commandMission']['ros_type'] == 'std_srvs/srv/SetBool'
    assert srv['configureMission']['request_topic'] == 'muav/dron1/srv/configureMission/request'
    assert srv['configureMission']['response_topic'] == 'muav/dron1/srv/configureMission/response'
    assert srv['configureMission']['timeout'] < 8.0  # shorter than the GCS timeout


def test_presence_and_clean_session():
    client = params()['client']
    assert client['clean_session'] is True
    assert client['buffer']['size'] == 0  # never queue messages for an offline UAV
    assert client['last_will']['topic'] == 'muav/dron1/status'
    assert client['last_will']['message'] == 'offline'
    assert client['last_will']['online_message'] == 'online'
    assert client['last_will']['retained'] is True


def test_empty_namespace_gives_root_topics():
    ros2mqtt = params(namespace='')['bridge']['ros2mqtt']
    assert '/fmu/out/vehicle_global_position' in ros2mqtt['ros_topics']


@pytest.mark.parametrize('device', ['', 'a/b', 'a b', 'a+', 'a#'])
def test_invalid_device_is_rejected(device):
    with pytest.raises(ValueError):
        params(device=device)
