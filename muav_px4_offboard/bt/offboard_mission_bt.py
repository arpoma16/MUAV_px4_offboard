#!/usr/bin/env python3
# Same job as offboard_mission.py (receive a mission from the GCS and fly it in offboard mode), but the
# whole flow (takeoff -> waypoint cycle with avoidance -> landing, emergency) is a behavior tree.
#
# Three decoupled layers in one process:
#   1. Behavior-tree engine  (this node): ticks the tree, writes targets to the blackboard.
#   2. Shared blackboard     (MissionBlackboard): thread-safe state container.
#   3. PX4 offboard bridge   (Px4OffboardBridge): own timer, streams heartbeat + setpoint from the blackboard.
# Perception runs in its own process (perception_node) and arrives on <ns>/bt/obstacle_metrics.
#
# It exposes the same services/topics as offboard_mission.py, so run ONE of the two per vehicle.

import dataclasses
import json
import math
import time

import py_trees
import py_trees_ros.trees
import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from std_msgs.msg import Bool, Float32MultiArray, String
from std_srvs.srv import SetBool
from px4_msgs.msg import (
    GimbalDeviceAttitudeStatus, SensorGnss, VehicleCommand, VehicleCommandAck, VehicleGnss, VehicleLocalPosition, VehicleStatus)
from muav_gcs_interfaces.msg import OffboardCommand as OffboardCommandMsg, OffboardCommandAck
from muav_gcs_interfaces.srv import OffboardCommand, LoadMission

from muav_px4_offboard.bt.blackboard import BlackboardMirror, MissionBlackboard
from muav_px4_offboard.bt import commands as C
from muav_px4_offboard.bt.bt_nodes import BTParams
from muav_px4_offboard.bt.manual_commands import ManualCommands
from muav_px4_offboard.bt.bt_tree import build_mission_tree
from muav_px4_offboard.core.mission import Mission, MissionError, YawMode, mission_from_request
from muav_px4_offboard.core import gimbal as GB
from muav_px4_offboard.core import visual_landing as VL
from muav_px4_offboard.core.perception import NO_OBSTACLE
from muav_px4_offboard.bt.px4_offboard_bridge import Px4OffboardBridge
from muav_px4_offboard.core.px4_topics import fmu_out_topic

NAV_STATE_NAMES = {v: k for k, v in vars(VehicleStatus).items() if k.startswith('NAVIGATION_STATE_')}


class OffboardMissionBT(Node):
    """Behavior-tree engine + ROS I/O (PX4 state in, mission services)."""

    def __init__(self, blackboard: MissionBlackboard, bridge: Px4OffboardBridge) -> None:
        super().__init__('offboard_mission_bt')
        self.bb = blackboard
        self.bridge = bridge

        self.declare_parameter('namespace', '')
        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        self.declare_parameter('tick_rate_hz', 10.0)
        self.declare_parameter('metrics_timeout', 1.0)   # s without perception metrics -> assume clear
        self.metrics_timeout = float(self.get_parameter('metrics_timeout').value)
        self.declare_parameter('plan_timeout', 0.5)      # s: an older local-planner result is not used
        self.plan_timeout = float(self.get_parameter('plan_timeout').value)
        self._plan_rx = -math.inf
        self.declare_parameter('debug_tree', True)       # publish <ns>/bt/tree and <ns>/bt/blackboard
        self.declare_parameter('debug_rate_hz', 2.0)
        self.declare_parameter('yaw_mode', YawMode.FACE_PATH.value)
        self.declare_parameter('waypoints', Parameter.Type.DOUBLE_ARRAY)   # flat [n, e, d, n, e, d, ...]

        # Behavior-tree parameters: one ROS parameter per BTParams field
        values = {}
        for f in dataclasses.fields(BTParams):
            self.declare_parameter(f.name, f.default)
            values[f.name] = self.get_parameter(f.name).value
        self.params = BTParams(**values)

        self._load_waypoints_parameter()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.create_subscription(
            VehicleLocalPosition, fmu_out_topic(self.ns, 'vehicle_local_position', VehicleLocalPosition),
            self.on_local_position, qos_profile)
        self.create_subscription(
            VehicleStatus, fmu_out_topic(self.ns, 'vehicle_status', VehicleStatus), self.on_status, qos_profile)
        self.create_subscription(
            VehicleCommandAck, fmu_out_topic(self.ns, 'vehicle_command_ack', VehicleCommandAck),
            self.on_command_ack, qos_profile)
        self.create_subscription(VehicleGnss, f'{self.ns}/fmu/out/vehicle_gnss', self.on_gnss, qos_profile)
        self.create_subscription(
            Float32MultiArray, f'{self.ns}/bt/obstacle_metrics', self.on_obstacle_metrics, qos_profile_sensor_data)
        self.create_subscription(
            VehicleCommand, f'{self.ns}/offboard/in/vehicle_command', self.on_offboard_vehicle_command, qos_profile)
        # Local planner (separate process): we send the goal, it answers with the avoidance velocity
        planner_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.goal_publisher = self.create_publisher(Float32MultiArray, f'{self.ns}/bt/goal', planner_qos)
        self.create_subscription(Float32MultiArray, f'{self.ns}/bt/avoid_cmd', self.on_avoid_cmd, planner_qos)
        self.ack_publisher = self.create_publisher(
            VehicleCommandAck, f'{self.ns}/offboard/out/vehicle_command_ack', qos_profile)
        # Downward camera (aruco_pose_estimator), only used by the VISUAL_LANDING finish action
        self.create_subscription(PoseStamped, f'{self.ns}/aruco_estimated/pose', self.on_marker_pose, 10)
        self.create_subscription(Bool, f'{self.ns}/aruco_estimated/detected', self.on_marker_detected, 10)
        # Marker velocity relative to the camera: with visual_platform_ff it gives the velocity of a moving platform
        self.create_subscription(Vector3Stamped, f'{self.ns}/aruco_estimated/velocity', self.on_marker_velocity, 10)
        self._marker_detected, self._marker_pose_rx = False, -math.inf
        self.create_timer(1.0, self.check_camera)
        # Gimbal: PX4 only exports the device attitude. It tells whether the gimbal exists and whether it is moving.
        self.create_subscription(
            GimbalDeviceAttitudeStatus, fmu_out_topic(self.ns, 'gimbal_device_attitude_status', GimbalDeviceAttitudeStatus),
            self.on_gimbal_attitude, qos_profile)
        self._gimbal_rx = -math.inf
        self._gimbal_params = GB.GimbalParams(
            moving_rate=self.params.gimbal_moving_rate, pitch_tol_deg=self.params.gimbal_pitch_tol_deg,
            yaw_tol_deg=self.params.gimbal_yaw_tol_deg)

        # GCS -> UAV commands: pause / resume / relative move / cancel. The reply is immediate; the progress and the end of
        # a move come on <ns>/offboard/out/command_ack (as with the PX4 vehicle commands)
        self.manual = ManualCommands(self.bb, self.params)
        self._check_command_ids()
        self.command_ack_publisher = self.create_publisher(
            OffboardCommandAck, f'{self.ns}/offboard/out/command_ack', QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10))
        self.create_service(OffboardCommand, f'{self.ns}/offboard/command', self.handle_offboard_command)
        self.create_timer(1.0, self.publish_move_progress)

        self.create_service(LoadMission, f'{self.ns}/offboard/mission_load', self.handle_load_mission)
        self.create_service(SetBool, f'{self.ns}/offboard/mission/start_stop', self.handle_start_stop)

        self.gps_position = SensorGnss()
        self._metrics_rx = None
        self._last_nav_state = None

        self.debug_tree = bool(self.get_parameter('debug_tree').value)
        self._last_path = None
        if self.debug_tree:
            self.tree_publisher = self.create_publisher(String, f'{self.ns}/bt/tree', 1)
            self.blackboard_publisher = self.create_publisher(String, f'{self.ns}/bt/blackboard', 1)
            self.create_timer(1.0 / float(self.get_parameter('debug_rate_hz').value), self.publish_debug)

        # build_mission_tree stays plain py_trees (unit-testable without ROS); here the same root is wrapped
        # so the tree publishes <node>/snapshots, consumed by py_trees_ros_viewer.
        plain_tree = build_mission_tree(self.bb, self.bridge, self.params, logger=self.get_logger())
        self.tree = py_trees_ros.trees.BehaviourTree(root=plain_tree.root, unicode_tree_debug=False)
        self.tree.setup(node=self, timeout=15.0)
        self.bb_mirror = BlackboardMirror(self.bb)   # values shown in the viewer's blackboard panel
        rate = float(self.get_parameter('tick_rate_hz').value)
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f'Behavior tree ticking at {rate} Hz, {len(self.bb.mission)} waypoints')

    # --- parameters -----------------------------------------------------------------------------
    def _load_waypoints_parameter(self) -> None:
        try:
            flat = self.get_parameter('waypoints').value
        except ParameterUninitializedException:
            return   # not given: keep the default mission
        if flat is None or len(flat) == 0:
            return
        if len(flat) % 3 != 0:
            self.get_logger().error("Parameter 'waypoints' must hold triplets [n, e, d]; using the default mission")
            return
        points = [list(flat[i:i + 3]) for i in range(0, len(flat), 3)]
        try:
            yaw_mode = YawMode(int(self.get_parameter('yaw_mode').value))
        except ValueError:
            yaw_mode = YawMode.FACE_PATH
        self.bb.mission = Mission(waypoints=points, yaw_mode=yaw_mode)

    # --- behavior tree --------------------------------------------------------------------------
    def tick(self) -> None:
        # Stale perception must read as "clear", not as the last obstacle forever
        if self._metrics_rx is not None and time.monotonic() - self._metrics_rx > self.metrics_timeout:
            self.bb.set(d_obstaculo_frontal=NO_OBSTACLE, d_lateral_izq=NO_OBSTACLE, d_lateral_der=NO_OBSTACLE,
                        d_trasero=NO_OBSTACLE, d_arriba=NO_OBSTACLE, d_abajo=NO_OBSTACLE,
                        d_mapa_frontal=NO_OBSTACLE, d_mapa_trasero=NO_OBSTACLE, d_mapa_izq=NO_OBSTACLE,
                        d_mapa_der=NO_OBSTACLE, d_mapa_arriba=NO_OBSTACLE, d_mapa_abajo=NO_OBSTACLE)
        now = time.monotonic()
        self.bb.set(perception_fresh=self._metrics_rx is not None and now - self._metrics_rx <= self.metrics_timeout)
        for event in self.bb.pop_events():          # results of GCS commands that finished while the tree was running
            self.publish_command_ack(event['command'], event['result'], event['reason'], event['param2'])
        self.bb.set(gimbal_present=(now - self._gimbal_rx) <= self.params.gimbal_timeout)
        self.bb.set(last_tick=now, plan_valid=(now - self._plan_rx) <= self.plan_timeout,
                    marker_seen=self._marker_detected and (now - self._marker_pose_rx) <= self.params.visual_marker_timeout)
        if self.bb.get('setpoint_enabled'):   # the planner only works while we are flying
            self.goal_publisher.publish(Float32MultiArray(data=[
                float(v) for v in (*self.bb.get('pos_current'), *self.bb.get('pos_target'),
                                   *self.bb.get('vel_current'))]))
        self.bb_mirror.sync()
        self.tree.tick()
        if self.debug_tree:
            self.log_active_path()

    # --- debugging ------------------------------------------------------------------------------
    def log_active_path(self) -> None:
        """Log only when the set of RUNNING/SUCCESS leaves changes (no spam at the tick rate)."""
        path = tuple(n.name for n in self.tree.root.iterate()
                     if not n.children and n.status != py_trees.common.Status.INVALID)
        if path != self._last_path:
            self._last_path = path
            self.get_logger().info('BT active leaves: ' + (', '.join(path) or '-'))

    def publish_debug(self) -> None:
        self.tree_publisher.publish(String(data=py_trees.display.unicode_tree(
            self.tree.root, show_status=True)))
        self.blackboard_publisher.publish(String(data=json.dumps(self.bb.snapshot(), indent=1, default=str)))

    # --- PX4 -> blackboard ----------------------------------------------------------------------
    def on_local_position(self, msg) -> None:
        self.bb.set(pos_current=[msg.x, msg.y, msg.z], vel_current=[msg.vx, msg.vy], heading_current=msg.heading,
                    robot_speed=math.sqrt(msg.vx ** 2 + msg.vy ** 2 + msg.vz ** 2))

    def on_status(self, msg) -> None:
        if self._last_nav_state is not None and msg.nav_state != self._last_nav_state:
            self.get_logger().warn(
                f"nav_state {NAV_STATE_NAMES.get(self._last_nav_state, self._last_nav_state)} -> "
                f"{NAV_STATE_NAMES.get(msg.nav_state, msg.nav_state)} (failsafe={msg.failsafe})")
        self._last_nav_state = msg.nav_state
        self.bb.set(offboard_active=(msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD),
                    armed=(msg.arming_state == VehicleStatus.ARMING_STATE_ARMED))

    def on_gnss(self, msg) -> None:
        self.gps_position = msg.receiver

    def on_command_ack(self, msg) -> None:
        self.get_logger().info(f'Cmd response: {msg.command} result: {msg.result}')
        if msg.command in (VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                           VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF, VehicleCommand.VEHICLE_CMD_NAV_LAND):
            self.ack_publisher.publish(msg)
            if msg.result != VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                self.get_logger().warn(f'Command {msg.command} was not accepted (result {msg.result})')

    def on_obstacle_metrics(self, msg) -> None:
        if len(msg.data) < 5:
            return
        self.bb.set(d_obstaculo_frontal=float(msg.data[0]), d_umbral_activa=float(msg.data[1]),
                    d_lateral_izq=float(msg.data[2]), d_lateral_der=float(msg.data[3]))
        if len(msg.data) >= 9:   # rear / up / down are optional (older perception nodes send 6)
            self.bb.set(d_trasero=float(msg.data[6]), d_arriba=float(msg.data[7]), d_abajo=float(msg.data[8]))
        if len(msg.data) >= 15:  # local 3D obstacle memory (optional as well)
            self.bb.set(d_mapa_frontal=float(msg.data[9]), d_mapa_trasero=float(msg.data[10]),
                        d_mapa_izq=float(msg.data[11]), d_mapa_der=float(msg.data[12]),
                        d_mapa_arriba=float(msg.data[13]), d_mapa_abajo=float(msg.data[14]))
        self._metrics_rx = time.monotonic()

    def on_avoid_cmd(self, msg) -> None:
        if len(msg.data) < 5:
            return
        self.bb.set(plan_status=int(msg.data[0]), plan_vel=[float(msg.data[1]), float(msg.data[2])],
                    plan_clearance=float(msg.data[3]), plan_blocked=bool(msg.data[4]))
        self._plan_rx = time.monotonic()

    def on_marker_pose(self, msg) -> None:
        p, o = msg.pose.position, msg.pose.orientation
        self.bb.set(marker_err=list(VL.marker_error_from_camera(p.x, p.y)),
                    marker_yaw_err=VL.marker_heading_error(o.x, o.y, o.z, o.w))
        self._marker_pose_rx = time.monotonic()

    def on_marker_velocity(self, msg) -> None:
        self.bb.set(marker_vel_cam=[msg.vector.x, msg.vector.y, msg.vector.z])

    def on_gimbal_attitude(self, msg) -> None:
        pitch, yaw = GB.attitude(msg.q, msg.device_flags,
                                 self.bb.get('heading_current'))
        self.bb.set(gimbal_pitch=math.degrees(pitch), gimbal_yaw=yaw,
                    gimbal_moving=GB.is_moving(msg.angular_velocity_x, msg.angular_velocity_y, msg.angular_velocity_z,
                                               self._gimbal_params))
        self._gimbal_rx = time.monotonic()

    def on_marker_detected(self, msg) -> None:
        self._marker_detected = bool(msg.data)

    def check_camera(self) -> None:
        """The visual landing is only possible if something (aruco_pose_estimator) publishes the marker detection."""
        self.bb.set(camera_available=self.count_publishers(f'{self.ns}/aruco_estimated/detected') > 0)

    def on_offboard_vehicle_command(self, msg) -> None:
        """Forward GCS vehicle commands to PX4 (same pass-through as offboard_mission.py)."""
        self.bridge.publish_vehicle_command(
            msg.command, **{f'param{i}': getattr(msg, f'param{i}') for i in range(1, 8)})

    # --- GCS commands ---------------------------------------------------------------------------
    @staticmethod
    def _check_command_ids() -> None:
        """The pure logic has its own copy of the ids (so it can be tested without the interfaces): they must match."""
        pairs = [(C.CMD_PAUSE_MISSION, OffboardCommandMsg.OFFBOARD_CMD_PAUSE_MISSION), (C.CMD_RESUME_MISSION, OffboardCommandMsg.OFFBOARD_CMD_RESUME_MISSION),
                 (C.CMD_MOVE_RELATIVE, OffboardCommandMsg.OFFBOARD_CMD_MOVE_RELATIVE), (C.CMD_CANCEL_MOVE, OffboardCommandMsg.OFFBOARD_CMD_CANCEL_MOVE),
                 (C.RESULT_IN_PROGRESS, OffboardCommandAck.OFFBOARD_CMD_RESULT_IN_PROGRESS), (C.RESULT_CANCELLED, OffboardCommandAck.OFFBOARD_CMD_RESULT_CANCELLED),
                 (C.REASON_TIMEOUT, OffboardCommandAck.OFFBOARD_CMD_REASON_TIMEOUT), (C.REASON_OBSTACLE, OffboardCommandAck.OFFBOARD_CMD_REASON_OBSTACLE)]
        mismatch = [(mine, theirs) for mine, theirs in pairs if mine != theirs]
        if mismatch:
            raise RuntimeError(f'bt/commands.py and the OffboardCommand messages disagree: {mismatch}')

    def _ack(self, command, result, reason=0, param2=0) -> OffboardCommandAck:
        msg = OffboardCommandAck()
        msg.timestamp = int(self.get_clock().now().nanoseconds // 1000)
        msg.command, msg.result = int(command), int(result)
        msg.result_param1, msg.result_param2 = int(reason), int(param2)
        return msg

    def publish_command_ack(self, command, result, reason=0, param2=0) -> None:
        self.command_ack_publisher.publish(self._ack(command, result, reason, param2))

    def publish_move_progress(self) -> None:
        if self.bb.get('move_active'):
            self.publish_command_ack(C.CMD_MOVE_RELATIVE, C.RESULT_IN_PROGRESS, int(self.bb.get('move_progress')),
                                 int(round(self.bb.get('move_total') * 100.0)))

    def handle_offboard_command(self, request, response):
        cmd = request.request
        ack = self.manual.handle(cmd.command, cmd.param1, cmd.param2, cmd.param3, cmd.param4)
        self.get_logger().info(f'GCS command {cmd.command} ({cmd.param1:.1f}, {cmd.param2:.1f}, {cmd.param3:.1f}, '
                               f'{cmd.param4:.1f}) -> result {ack.result} reason {ack.reason} param2 {ack.param2}')
        response.reply = self._ack(cmd.command, ack.result, ack.reason, ack.param2)
        return response

    # --- services -------------------------------------------------------------------------------
    def handle_start_stop(self, request, response):
        if request.data and not self.bb.get('mission_valid'):
            self.get_logger().error('Cannot start: the last mission load was rejected. Load a valid mission first.')
            response.success = False
            return response
        if request.data:
            self.get_logger().info('Starting offboard mission.')
            self.manual.on_start()                 # a start leaves the pause: the mission flies from where it is
            self.bb.set(start_requested=True)
        else:
            self.get_logger().info('Stopping offboard mission.')
            # Also clears a latched emergency so a new start is possible
            self.bb.set(start_requested=False, emergency=False)
            self.manual.on_stop()
        response.success = True
        return response

    def handle_load_mission(self, request, response):
        self.get_logger().info('Received mission load request')
        ref = (self.gps_position.latitude, self.gps_position.longitude, self.gps_position.altitude_msl)
        try:
            mission, notes = mission_from_request(request.request, ref)
        except MissionError as err:
            self.get_logger().error(f'Mision descartada: {err}')
            self.bb.set(mission_valid=False)
            response.success = False
            return response
        for note in notes:
            self.get_logger().warn(note)
        for i, (n, e, d) in enumerate(mission.waypoints):
            self.get_logger().info(f'Waypoint {i + 1}: NED({n:.2f}, {e:.2f}, {d:.2f})')
        self.bb.mission = mission
        self.bb.set(mission_valid=True)
        response.success = True
        self.get_logger().info(f'Mission loaded successfully with {len(mission)} waypoints.')
        return response


def main(args=None) -> None:
    print('Starting behavior-tree offboard mission...')
    rclpy.init(args=args)
    blackboard = MissionBlackboard()
    bridge = Px4OffboardBridge(blackboard)
    engine = OffboardMissionBT(blackboard, bridge)

    # Separate nodes on a multi-threaded executor: a slow tick or service never delays the heartbeat
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(bridge)
    executor.add_node(engine)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        engine.destroy_node()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
