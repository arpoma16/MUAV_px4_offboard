#!/usr/bin/env python3
"""PX4 offboard bridge: the high-frequency layer that never stops the heartbeat.

Runs a fixed-rate timer that, on every tick,
  1. publishes OffboardControlMode (heartbeat) with the flag of the active control mode, then
  2. streams the active setpoint read from the shared blackboard:
       'POSICION'  -> GotoSetpoint        (PX4 smooths the trajectory and honors the speed cap)
       'VELOCIDAD' -> TrajectorySetpoint  (velocity only, position/acceleration = NaN)

Exactly one setpoint type is published per tick: PX4 only uses the goto setpoint while no
trajectory_setpoint is being updated, so mixing them would make PX4 ignore the goto.

It also exposes the PX4 commands the behavior tree needs (engage_offboard / arm / land).
If the behavior tree stops ticking, the bridge holds the current position instead of repeating
a stale setpoint.
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import GotoSetpoint, OffboardControlMode, TrajectorySetpoint, VehicleCommand

from muav_px4_offboard.core import gimbal as GB
from muav_px4_offboard.bt.blackboard import MODO_POSICION, MODO_VELOCIDAD, MissionBlackboard


class Px4OffboardBridge(Node):

    def __init__(self, blackboard: MissionBlackboard) -> None:
        super().__init__('px4_offboard_bridge')
        self.bb = blackboard

        self.declare_parameter('namespace', '')
        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        self.declare_parameter('MAV_SYS_ID', 1)
        self.drone_id = int(self.get_parameter('MAV_SYS_ID').value)
        self.declare_parameter('bridge_rate_hz', 20.0)
        self.declare_parameter('stale_timeout', 1.0)   # s without a behavior-tree tick -> hold position
        rate_hz = float(self.get_parameter('bridge_rate_hz').value)
        self.stale_timeout = float(self.get_parameter('stale_timeout').value)

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, f'{self.ns}/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, f'{self.ns}/fmu/in/trajectory_setpoint', qos_profile)
        self.goto_setpoint_publisher = self.create_publisher(
            GotoSetpoint, f'{self.ns}/fmu/in/goto_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, f'{self.ns}/fmu/in/vehicle_command', qos_profile)

        self._stale_warned = False
        self.timer = self.create_timer(1.0 / rate_hz, self.timer_callback)
        self.get_logger().info(f'Offboard bridge streaming at {rate_hz} Hz on {self.ns}/fmu/in/')

    # --- timer ----------------------------------------------------------------------------------
    def timer_callback(self) -> None:
        snap = self.bb.snapshot()
        mode = snap['modo_control']

        last_tick = snap['last_tick']
        stale = last_tick > 0.0 and (time.monotonic() - last_tick) > self.stale_timeout
        if stale and snap['setpoint_enabled']:
            # The behavior tree stopped: keep the heartbeat alive and hold where we are
            mode = MODO_POSICION
            snap['pos_target'] = snap['pos_current']
            snap['vel_xy_limit'] = 1.0
            if not self._stale_warned:
                self.get_logger().error('Behavior tree stopped ticking, holding position')
                self._stale_warned = True
        else:
            self._stale_warned = False

        # 1. Heartbeat, always, with the flag matching the setpoint type of this tick
        self.publish_offboard_control_mode(velocity=(mode == MODO_VELOCIDAD))

        # 2. Active setpoint
        if not snap['setpoint_enabled']:
            return
        if mode == MODO_VELOCIDAD:
            self.publish_velocity_setpoint(snap['vel_target'], snap['yaw_target'], snap['control_heading'])
        else:
            self.publish_position_setpoint(snap['pos_target'], snap['yaw_target'], snap['control_heading'],
                                           snap['vel_xy_limit'])

    # --- publishers -----------------------------------------------------------------------------
    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def publish_offboard_control_mode(self, velocity: bool = False) -> None:
        msg = OffboardControlMode()
        msg.position = not velocity
        msg.velocity = velocity
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = self._now_us()
        self.offboard_control_mode_publisher.publish(msg)

    def publish_position_setpoint(self, pos, yaw, control_heading, vel_xy, vel_z: float = 2.0) -> None:
        msg = GotoSetpoint()
        msg.position = [float(pos[0]), float(pos[1]), float(pos[2])]
        msg.max_horizontal_speed = float(vel_xy)
        # PX4 ignores the speed cap unless the flag is set
        msg.flag_set_max_horizontal_speed = True
        msg.max_vertical_speed = vel_z
        msg.max_heading_rate = 10.0
        if control_heading and not math.isnan(yaw):
            msg.heading = float(yaw)
            msg.flag_control_heading = True
        msg.timestamp = self._now_us()
        self.goto_setpoint_publisher.publish(msg)

    def publish_velocity_setpoint(self, vel, yaw, control_heading) -> None:
        nan = float('nan')
        msg = TrajectorySetpoint()
        msg.position = [nan, nan, nan]
        msg.velocity = [float(vel[0]), float(vel[1]), float(vel[2])]
        msg.acceleration = [nan, nan, nan]
        msg.yaw = float(yaw) if (control_heading and not math.isnan(yaw)) else nan
        msg.yawspeed = nan
        msg.timestamp = self._now_us()
        self.trajectory_setpoint_publisher.publish(msg)

    # --- PX4 commands (used by the behavior tree) -----------------------------------------------
    def publish_vehicle_command(self, command, **params) -> None:
        msg = VehicleCommand()
        msg.command = command
        for i in range(1, 8):
            setattr(msg, f'param{i}', float(params.get(f'param{i}', 0.0)))
        msg.target_system = self.drone_id
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = self._now_us()
        self.vehicle_command_publisher.publish(msg)

    def gimbal_configure(self) -> None:
        """Take the gimbal's primary control (DO_GIMBAL_MANAGER_CONFIGURE); without it the pitch/yaw command is DENIED."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_CONFIGURE, **GB.configure_params())

    def gimbal_point(self, pitch_deg, yaw_deg, flags) -> None:
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
                                     **GB.pitchyaw_params(pitch_deg, yaw_deg, flags))

    def arm(self) -> None:
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def disarm(self) -> None:
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info('Disarm command sent')

    def engage_offboard(self) -> None:
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info('Switching to offboard mode')

    def land(self) -> None:
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info('Switching to land mode')


def main(args=None) -> None:
    """Stand-alone bridge (mostly for tests): streams whatever is on its own blackboard."""
    rclpy.init(args=args)
    node = Px4OffboardBridge(MissionBlackboard())
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
