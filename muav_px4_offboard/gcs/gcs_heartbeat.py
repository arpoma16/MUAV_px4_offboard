#!/usr/bin/env python3
# Simulated GCS heartbeat for PX4 SITL.
# PX4 refuses to arm when NAV_DLL_ACT > 0 and no GCS is connected (Commander::dataLinkCheck sets
# gcs_connection_lost until a telemetry_status with heartbeat_type_gcs arrives). Over uXRCE-DDS we cannot
# send a MAVLink HEARTBEAT, but /fmu/in/telemetry_status feeds the same check.
# SIMULATION ONLY: on a real vehicle a real GCS provides this.

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import TelemetryStatus


class GcsHeartbeat(Node):
    """Publish telemetry_status with heartbeat_type_gcs=True so PX4 sees a connected GCS."""

    def __init__(self) -> None:
        super().__init__('gcs_heartbeat')

        self.declare_parameter('namespace', '')
        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        # Must stay well below COM_DL_LOSS_T (10 s by default), where PX4 declares the GCS lost.
        self.declare_parameter('rate_hz', 1.0)
        rate_hz = float(self.get_parameter('rate_hz').value)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.publisher = self.create_publisher(
            TelemetryStatus, f'{self.ns}/fmu/in/telemetry_status', qos_profile)
        self.timer = self.create_timer(1.0 / rate_hz, self.publish_heartbeat)
        self.get_logger().info(f'Publishing GCS heartbeat on {self.ns}/fmu/in/telemetry_status at {rate_hz} Hz')

    def publish_heartbeat(self) -> None:
        msg = TelemetryStatus()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)

        # Link: a wired link is not special-cased by PX4 (USB and Iridium are)
        msg.type = TelemetryStatus.LINK_TYPE_WIRE
        msg.mode = 0
        msg.flow_control = True
        msg.forwarding = True
        msg.mavlink_v2 = True
        msg.ftp = True
        msg.streams = 0

        msg.data_rate = 57600.0
        msg.rate_multiplier = 1.0
        msg.tx_rate_avg = 2000.0
        msg.tx_error_rate_avg = 0.0
        msg.tx_message_count = 100
        msg.tx_buffer_overruns = 0
        msg.rx_rate_avg = 2000.0
        msg.rx_message_count = 100
        msg.rx_message_lost_count = 0
        msg.rx_buffer_overruns = 0
        msg.rx_parse_errors = 0
        msg.rx_packet_drop_count = 0
        msg.rx_message_lost_rate = 0.0

        # This is the flag Commander reads to clear gcs_connection_lost
        msg.heartbeat_type_gcs = True
        msg.heartbeat_type_onboard_controller = False
        msg.heartbeat_type_camera = False
        msg.heartbeat_component_telemetry_radio = False
        msg.heartbeat_component_udp_bridge = False

        msg.open_drone_id_system_healthy = True
        msg.parachute_system_healthy = True

        self.publisher.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GcsHeartbeat()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
