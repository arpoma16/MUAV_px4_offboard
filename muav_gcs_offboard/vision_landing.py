#!/usr/bin/env python3
"""
@Description: Autonomous vision-based landing. Assumes the vehicle starts sitting on
    top of the ArUco marker. On start it arms, engages OFFBOARD, climbs to a
    launch-configured altitude, then descends under velocity control while
    aruco_pose_estimator's filtered marker pose (in the downward-facing camera
    frame) is used to null out horizontal error, keeping the marker centered
    under the vehicle. Final touchdown is handed off to VEHICLE_CMD_NAV_LAND
    once low and centered enough. If the marker is lost, the vehicle hovers in
    place (zero horizontal velocity, holds altitude) and waits for it to
    reappear instead of guessing.
@Input Topics: <ns>/fmu/out/vehicle_local_position, <ns>/fmu/out/vehicle_status,
    <ns>/fmu/out/vehicle_command_ack, <ns>/aruco_estimated/pose (geometry_msgs/PoseStamped),
    <ns>/aruco_estimated/detected (std_msgs/Bool)
@Output Topics: <ns>/fmu/in/offboard_control_mode, <ns>/fmu/in/trajectory_setpoint,
    <ns>/fmu/in/vehicle_command
"""

import math
from enum import Enum

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLocalPosition,
    VehicleStatus,
)


def fmt_float(val):
    """Format a float to 2 decimal places as string."""
    return f'{val:.2f}'


class LandingState(Enum):
    """Enumeration for the vision-landing state machine."""
    IDLE = 0
    TAKEOFF = 1
    DESCENDING = 2
    LANDING = 3
    DONE = 4
    EMERGENCY = 5


STATUS_LOG_PERIOD_SEC = 1.0


class VisionLanding(Node):
    """Node for autonomous ArUco vision-based landing under velocity control."""

    def __init__(self) -> None:
        super().__init__('vision_landing')

        # --- Parameters ---
        self.declare_parameter('namespace', 'px4_3')
        self.declare_parameter('MAV_SYS_ID', 1)
        self.declare_parameter('takeoff_height', 5.0)          # [m] climb before starting the vision descent
        self.declare_parameter('descent_speed', 0.5)            # [m/s] constant downward speed while centering
        self.declare_parameter('max_horizontal_speed', 1.0)     # [m/s] clamp for the centering velocity command
        self.declare_parameter('xy_kp', 0.8)                    # proportional gain, marker horizontal error -> velocity
        self.declare_parameter('centered_xy_tolerance', 0.15)   # [m] horizontal error considered "centered"
        self.declare_parameter('land_height', 0.6)              # [m] AGL below which final NAV_LAND is triggered
        self.declare_parameter('marker_lost_timeout_sec', 3.0)  # [s] hover once the marker has been lost this long
        self.declare_parameter('camera_roll_offset', -math.pi / 2)  # camera-optical -> body(FRD) fixed rotation

        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        self.drone_id = int(self.get_parameter('MAV_SYS_ID').value)

        self.takeoff_height = float(self.get_parameter('takeoff_height').value)
        self.descent_speed = abs(float(self.get_parameter('descent_speed').value))
        self.max_horizontal_speed = float(self.get_parameter('max_horizontal_speed').value)
        self.xy_kp = float(self.get_parameter('xy_kp').value)
        self.centered_xy_tolerance = float(self.get_parameter('centered_xy_tolerance').value)
        self.land_height = float(self.get_parameter('land_height').value)
        self.marker_lost_timeout_sec = float(self.get_parameter('marker_lost_timeout_sec').value)
        self.camera_roll_offset = float(self.get_parameter('camera_roll_offset').value)

        self.get_logger().info(
            f'Vision landing {self.ns} sys_id={self.drone_id} '
            f'takeoff_height={self.takeoff_height} descent_speed={self.descent_speed}'
        )

        # --- QoS (matches PX4 uORB bridge conventions) ---
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- Publishers ---
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, f'{self.ns}/fmu/in/offboard_control_mode', px4_qos)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, f'{self.ns}/fmu/in/trajectory_setpoint', px4_qos)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, f'{self.ns}/fmu/in/vehicle_command', px4_qos)

        # --- Subscribers: vehicle state ---
        self.create_subscription(
            VehicleLocalPosition, f'{self.ns}/fmu/out/vehicle_local_position',
            self.vehicle_local_position_callback, px4_qos)
        self.create_subscription(
            VehicleStatus, f'{self.ns}/fmu/out/vehicle_status',
            self.vehicle_status_callback, px4_qos)
        self.create_subscription(
            VehicleCommandAck, f'{self.ns}/fmu/out/vehicle_command_ack',
            self.vehicle_cmd_ack_callback, px4_qos)

        # --- Subscribers: vision ---
        self.create_subscription(
            PoseStamped, f'{self.ns}/aruco_estimated/pose',
            self.marker_pose_callback, 10)
        self.create_subscription(
            Bool, f'{self.ns}/aruco_estimated/detected',
            self.marker_detected_callback, 10)

        # --- State ---
        self.state = LandingState.IDLE
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_status = VehicleStatus()
        self.status_initialized = False

        self.offboard_setpoint_counter = 0
        self.home_z = 0.0  # NED down at arm time, i.e. ground level

        self.marker_detected = False
        self.marker_error_body_x = 0.0  # body-forward error [m]
        self.marker_error_body_y = 0.0  # body-right error [m]
        self.last_marker_time = None

        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('Vision landing timer created (100ms).')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def vehicle_local_position_callback(self, msg):
        self.vehicle_local_position = msg

    def vehicle_status_callback(self, msg):
        self.vehicle_status = msg
        self.status_initialized = True

    def vehicle_cmd_ack_callback(self, msg):
        if msg.command == VehicleCommand.VEHICLE_CMD_NAV_LAND:
            if msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                self.get_logger().info('Land command accepted')
            else:
                self.get_logger().warn('Land command failed')

    def marker_detected_callback(self, msg):
        self.marker_detected = bool(msg.data)

    def marker_pose_callback(self, msg: PoseStamped):
        """Convert the marker pose from the downward camera frame to a body-frame (FRD) error.

        Camera-optical convention: Z_cam points along the boresight (down, toward the
        marker), X_cam is image-right, Y_cam is image-down. For a nadir camera rigidly
        mounted with its boresight along body-down, that maps to body FRD as:
            body_forward = -y_cam
            body_right   =  x_cam
        `camera_roll_offset` is kept as a parameter in case the physical mount needs a
        different fixed rotation than this default.
        """
        cam_x = msg.pose.position.x
        cam_y = msg.pose.position.y

        self.marker_error_body_x = -cam_y
        self.marker_error_body_y = cam_x
        self.last_marker_time = self.get_clock().now()

    # ------------------------------------------------------------------
    # PX4 command helpers
    # ------------------------------------------------------------------
    def arm(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def engage_offboard_mode(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info('Switching to offboard mode')

    def land(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info('Switching to land mode')

    def publish_vehicle_command(self, command, **params) -> None:
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get('param1', 0.0)
        msg.param2 = params.get('param2', 0.0)
        msg.param3 = params.get('param3', 0.0)
        msg.param4 = params.get('param4', 0.0)
        msg.param5 = params.get('param5', 0.0)
        msg.param6 = params.get('param6', 0.0)
        msg.param7 = params.get('param7', 0.0)
        msg.target_system = self.drone_id
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    def publish_offboard_control_heartbeat_signal(self):
        msg = OffboardControlMode()
        msg.position = False
        msg.velocity = True
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_velocity_setpoint(self, vx: float, vy: float, vz: float, yaw: float = float('nan')) -> None:
        """Publish a NED velocity setpoint (vx=north, vy=east, vz=down)."""
        msg = TrajectorySetpoint()
        msg.position = [float('nan'), float('nan'), float('nan')]
        msg.velocity = [float(vx), float(vy), float(vz)]
        msg.yaw = yaw
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)

    # ------------------------------------------------------------------
    # Body(FRD) -> NED velocity, using current yaw
    # ------------------------------------------------------------------
    def body_to_ned_velocity(self, vx_body: float, vy_body: float):
        yaw = self.vehicle_local_position.heading
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        vx_ned = vx_body * cos_yaw - vy_body * sin_yaw
        vy_ned = vx_body * sin_yaw + vy_body * cos_yaw
        return vx_ned, vy_ned

    def marker_is_fresh(self) -> bool:
        if not self.marker_detected or self.last_marker_time is None:
            return False
        age = (self.get_clock().now() - self.last_marker_time).nanoseconds / 1e9
        return age <= self.marker_lost_timeout_sec

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def timer_callback(self) -> None:
        self.publish_offboard_control_heartbeat_signal()

        if self.state == LandingState.IDLE:
            self.home_z = self.vehicle_local_position.z
            self.offboard_setpoint_counter += 1
            self.publish_velocity_setpoint(0.0, 0.0, 0.0)

            if self.offboard_setpoint_counter == 10:
                self.engage_offboard_mode()
            if self.offboard_setpoint_counter == 11:
                self.arm()
            if self.offboard_setpoint_counter > 20:
                if (self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
                        and self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED):
                    self.get_logger().info('Armed and in OFFBOARD, starting takeoff')
                    self.state = LandingState.TAKEOFF
                else:
                    self.get_logger().warn(
                        'Waiting for OFFBOARD + armed...', throttle_duration_sec=STATUS_LOG_PERIOD_SEC)

        elif self.state == LandingState.TAKEOFF:
            target_z = self.home_z - self.takeoff_height
            self.publish_velocity_setpoint(0.0, 0.0, -self.descent_speed if self.vehicle_local_position.z > target_z else 0.0)

            self.get_logger().info(
                f'TAKEOFF z={fmt_float(self.vehicle_local_position.z)} target={fmt_float(target_z)}',
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )

            if self.vehicle_local_position.z <= target_z + 0.3:
                self.get_logger().info('Takeoff height reached, starting vision descent')
                self.state = LandingState.DESCENDING

        elif self.state == LandingState.DESCENDING:
            self.run_descending()

        elif self.state == LandingState.LANDING:
            self.get_logger().info(
                'Final approach: NAV_LAND engaged, handing off to autoland',
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )
            if self.vehicle_status.nav_state != VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
                self.land()
            if self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
                self.get_logger().info('Landed and disarmed')
                self.state = LandingState.DONE

        elif self.state == LandingState.EMERGENCY:
            self.publish_velocity_setpoint(0.0, 0.0, 0.0)
            self.get_logger().warn(
                'EMERGENCY: holding position, vehicle left OFFBOARD',
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )

        if (self.state in (LandingState.TAKEOFF, LandingState.DESCENDING)
                and self.vehicle_status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD):
            self.get_logger().warn('Vehicle exited OFFBOARD mode during vision landing')
            self.state = LandingState.EMERGENCY

    def run_descending(self):
        """Null out horizontal marker error while descending at a constant rate."""
        agl = self.home_z - self.vehicle_local_position.z  # height above the launch/marker point

        if not self.marker_is_fresh():
            # Marker lost: hover in place (hold horizontal velocity at zero, stop descending)
            # and wait for it to reappear instead of guessing where it is.
            self.publish_velocity_setpoint(0.0, 0.0, 0.0)
            self.get_logger().warn(
                f'Marker lost, hovering at agl={fmt_float(agl)}',
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )
            return

        err_x = self.marker_error_body_x
        err_y = self.marker_error_body_y
        horizontal_error = math.hypot(err_x, err_y)

        vx_body = max(-self.max_horizontal_speed, min(self.max_horizontal_speed, self.xy_kp * err_x))
        vy_body = max(-self.max_horizontal_speed, min(self.max_horizontal_speed, self.xy_kp * err_y))
        vx_ned, vy_ned = self.body_to_ned_velocity(vx_body, vy_body)

        if agl <= self.land_height and horizontal_error <= self.centered_xy_tolerance:
            self.get_logger().info(
                f'Centered and low enough (agl={fmt_float(agl)}, err={fmt_float(horizontal_error)}), landing'
            )
            self.state = LandingState.LANDING
            return

        vz = self.descent_speed
        self.publish_velocity_setpoint(vx_ned, vy_ned, vz)

        self.get_logger().info(
            f'DESCENDING agl={fmt_float(agl)} err_body=({fmt_float(err_x)}, {fmt_float(err_y)}) '
            f'vel_ned=({fmt_float(vx_ned)}, {fmt_float(vy_ned)}, {fmt_float(vz)})',
            throttle_duration_sec=STATUS_LOG_PERIOD_SEC
        )


def main(args=None) -> None:
    print('Starting vision landing node...')
    rclpy.init(args=args)
    node = VisionLanding()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
