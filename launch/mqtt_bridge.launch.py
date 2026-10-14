from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from muav_px4_offboard.gcs.mqtt_bridge_config import build_parameters


def _launch_bridge(context):
    namespace = LaunchConfiguration('namespace').perform(context)
    # by default the device name in the GCS database is the namespace of the UAV
    device = LaunchConfiguration('device').perform(context) or namespace.strip('/')

    parameters = build_parameters(
        namespace=namespace,
        device=device,
        broker_host=LaunchConfiguration('broker_host').perform(context),
        broker_port=int(LaunchConfiguration('broker_port').perform(context)),
        telemetry_hz=float(LaunchConfiguration('telemetry_hz').perform(context)),
    )

    return [Node(
        package='mqtt_client',
        executable='mqtt_client',
        namespace=namespace,
        name='mqtt_client',
        output='screen',
        parameters=[parameters],
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='uav_1',
                              description='Namespace of the PX4 instance'),
        DeclareLaunchArgument('device', default_value='',
                              description='Device name in the GCS database '
                                          '(MQTT topics are muav/<device>/...); defaults to the namespace'),
        DeclareLaunchArgument('broker_host', default_value='localhost',
                              description='Host of the MQTT broker'),
        DeclareLaunchArgument('broker_port', default_value='1883',
                              description='Port of the MQTT broker'),
        DeclareLaunchArgument('telemetry_hz', default_value='2.0',
                              description='Maximum rate (Hz) of every telemetry stream sent to MQTT '
                                          '(0 = unlimited)'),
        OpaqueFunction(function=_launch_bridge),
    ])
