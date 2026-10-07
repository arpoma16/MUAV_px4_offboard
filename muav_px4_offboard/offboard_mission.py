#!/usr/bin/env python3
# this program receives mission from gcs and execute it in offboard mode
# the mission waypoints is (lat , long , altitude_AGL) it uses goto setpoint to go to waypoints

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy, qos_profile_sensor_data
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleCommandAck,VehicleLocalPosition, VehicleGlobalPosition, VehicleStatus,GotoSetpoint,VehicleGnss,SensorGnss
from std_srvs.srv import Trigger, SetBool
from px4_msgs.srv import VehicleCommand as VehicleCommandSrv
from muav_gcs_interfaces.srv import LoadMission
from muav_gcs_interfaces.msg import ObstacleInfo
from enum import Enum
from muav_px4_offboard.coordinate_transform import gps_to_ned
from muav_px4_offboard.avoidance import (
    AvoidanceParams, AvoidanceState, HORIZONTAL_SIDES, compute_avoidance)
from muav_px4_offboard.mission_bt import build_flying_tree

def fmt_float(val):
    """Format a float to 2 decimal places as string."""
    return f"{val:.2f}"

class UAVState(Enum):
    """Enumeration for UAV states."""
    IDLE = 0
    TAKEOFF = 1
    LANDING = 2
    FLYING = 3
    EMERGENCY = 4
    
class YawMode(Enum):
    """Enumeration for Yaw modes."""
    FIXED_YAW = 0
    FACE_PATH = 1
    FREE_YAW = 2
    WP_YAW = 3

# Sanity bounds for a waypoint's NED down component (meters, positive = below home).
# A waypoint outside this range is almost certainly a bad altitude reference
# (e.g. AGL/MSL mismatch) rather than a real flight target, so it gets rejected
# at mission-load time instead of silently flying the vehicle into the ground.
MAX_WP_ALTITUDE_AGL = 120.0   # highest allowed climb above home (down <= -MAX_WP_ALTITUDE_AGL is rejected)
MIN_WP_ALTITUDE_AGL = 0.5     # tolerance below home level (down > MIN_WP_ALTITUDE_AGL is rejected)
STATUS_LOG_PERIOD_SEC = 1.0

# Reverse-lookup tables built from VehicleStatus's own constants, so a nav_state
# or failure bit prints as a readable name instead of a bare integer.
NAV_STATE_NAMES = {v: k for k, v in vars(VehicleStatus).items() if k.startswith('NAVIGATION_STATE_')}
DISARM_REASON_NAMES = {v: k for k, v in vars(VehicleStatus).items() if k.startswith('ARM_DISARM_REASON_')}
FAILURE_FLAG_NAMES = {v: k for k, v in vars(VehicleStatus).items() if k.startswith('FAILURE_') and k != 'FAILURE_NONE'}


class OffboardControl(Node):
    """Node for controlling a vehicle in offboard mode."""

    def __init__(self, drone_id=3, ns='px4_3') -> None:
        super().__init__(f'offboard_control_{drone_id}')

        # Declare and retrieve the namespace parameter
        self.declare_parameter('namespace', '')  # Default to empty namespace
        self.namespace = self.get_parameter('namespace').value
        self.ns = f'/{self.namespace}' if self.namespace else ''
        
        self.declare_parameter('MAV_SYS_ID', 1)
        self.drone_id = int( self.get_parameter('MAV_SYS_ID').value)
        #self.ns = ns
        self.get_logger().info(f"Drone {self.ns} mav sys id {self.drone_id}")

        # Obstacle avoidance parameters (override from config/avoidance.yaml)
        defaults = AvoidanceParams()
        self.declare_parameter('avoidance_d_safe', defaults.d_safe)
        self.declare_parameter('avoidance_d_clear', defaults.d_clear)
        self.declare_parameter('avoidance_d_step', defaults.d_step)
        self.declare_parameter('avoidance_vel_xy', 1.5)
        self.declare_parameter('obstacle_info_timeout', 1.0)
        self.avoidance_params = AvoidanceParams(
            d_safe=self.get_parameter('avoidance_d_safe').value,
            d_clear=self.get_parameter('avoidance_d_clear').value,
            d_step=self.get_parameter('avoidance_d_step').value,
        )
        self.avoidance_vel_xy = self.get_parameter('avoidance_vel_xy').value
        self.obstacle_info_timeout = self.get_parameter('obstacle_info_timeout').value


        # Configure QoS profile for publishing and subscribing
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Create publishers
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode, f'{self.ns}/fmu/in/offboard_control_mode', qos_profile)
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint, f'{self.ns}/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand, f'{self.ns}/fmu/in/vehicle_command', qos_profile)
        self.goto_setpoint_publisher = self.create_publisher(
            GotoSetpoint, f'{self.ns}/fmu/in/goto_setpoint', qos_profile)
        



        # Create subscribers of vehicle topics
        self.vehicle_local_position_subscriber = self.create_subscription(
            VehicleLocalPosition, f'{self.ns}/fmu/out/vehicle_local_position', self.vehicle_local_position_callback, qos_profile)
        self.vehicle_global_position_subscriber = self.create_subscription(
            VehicleGlobalPosition, f'{self.ns}/fmu/out/vehicle_global_position', self.vehicle_global_position_callback, qos_profile)
        self.vehicle_status_subscriber = self.create_subscription(
            VehicleStatus, f'{self.ns}/fmu/out/vehicle_status', self.vehicle_status_callback, qos_profile)
        self.vehicle_cmdResponse_subscriber = self.create_subscription(
            VehicleCommandAck, f'{self.ns}/fmu/out/vehicle_command_ack', self.vehicle_cmdResponse_callback, qos_profile)
        self.vehicle_gnss_subscriber = self.create_subscription(
            VehicleGnss, f'{self.ns}/fmu/out/vehicle_gnss', self.vehicle_gnss_callback, qos_profile)
        # ObstacleInfo is published with SensorDataQoS (best effort) by the gz plugin
        self.obstacle_info_subscriber = self.create_subscription(
            ObstacleInfo, f'{self.ns}/obstacle_info', self.obstacle_info_callback, qos_profile_sensor_data)
        # offboard topics
        self.gcs_logger_subscriber = self.create_subscription(
            TrajectorySetpoint, f'{self.ns}/offboard/in/trajectory_setpoint', self.gcs_position_callback, qos_profile)
        self.vehicle_command_offboard_subscriber = self.create_subscription(
            VehicleCommand, f'{self.ns}/offboard/in/vehicle_command', self.vehicle_cmd_offboard_callback, qos_profile)
        self.vehicle_command_offboard_ack_publisher = self.create_publisher(
            VehicleCommandAck, f'{self.ns}/offboard/out/vehicle_command_ack', qos_profile)
                # Create services for takeoff and landing
        self.vehicle_cmd_offboard_service = self.create_service(
            LoadMission, f'{self.ns}/offboard/mission_load', self.handle_load_mission_request)
        self.vehicle_cmd_offboard_service = self.create_service(
            SetBool, f'{self.ns}/offboard/mission/start_stop', self.handle_vehicle_start_stop_mission_request)

        # Initialize variables
        self.offboard_setpoint_counter = 0
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_global_position = VehicleGlobalPosition()
        self.vehicle_status = VehicleStatus()
        self.gps_position = SensorGnss()
        self.takeoff_height = -5.0
        self.default_takeoff_height = -5.0  # Default takeoff height
        self.command_position = [0.0, 0.0, self.takeoff_height]
        self.commanded_position = [0.0, 0.0, 0.0]
        self.takeoff_point = [0.0, 0.0, 0.0]
        self.wp = [[5.0, 0.0, -10.0], [5.0, 5.0, -10.0], [0.0, 5.0, -10.0], [0.0, 0.0, -10.0]]
        self.yaw_wp = [0.0, 0.0, 0.0, 0.0]
        self.wp_index = 0
        self.wp_stay_time = 1.0  # segundos
        self.wp_arrival_time = None  # timestamp cuando llega al WP
        self.wp_waiting = False       # True mientras espera en el WP
        self.yaw_mode = YawMode.FACE_PATH
        self.uav_state = UAVState.IDLE
        self.status_initialized = False
        self.start = False

        # Obstacle avoidance: the FLYING phase is driven by a behavior tree
        self.obstacle_distances = {}
        self.obstacle_rx_time = None
        self.avoidance_state = AvoidanceState()
        self.avoidance_cmd = None
        self.fly_target = None  # (x, y, z, yaw) of the current waypoint, set before each tick
        self.flying_tree = build_flying_tree(
            obstacle_ahead=self.obstacle_ahead,
            sidestep=self.sidestep,
            follow_waypoint=self.follow_waypoint,
        )

        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('Timer for control commands created (100ms).')

    def handle_vehicle_start_stop_mission_request(self, request, response):
        """Handle vehicle start/stop mission requests."""
        self.start = request.data
        if self.start:
            self.get_logger().info("Starting offboard mission.")
        else:
            self.get_logger().info("Stopping offboard mission.")
        response.success = True
        return response

    def handle_load_mission_request(self, request, response):
        """Handle incoming vehicle command requests."""
        self.get_logger().info(f"Received mission load request")
        self.wp = []
        self.yaw_wp = []
        gps_position = [0.0, 0.0, 0.0]  # Default GPS position if not availabl
        gps_position[0] = self.gps_position.latitude
        gps_position[1] = self.gps_position.longitude
        gps_position[2] = self.gps_position.altitude_msl

        # Verificar si yaw_mode está presente y es válido, usar FACE_PATH por defecto
        if hasattr(request.request, 'yaw_mode') and request.request.yaw_mode is not None:
            try:
                self.yaw_mode = YawMode(request.request.yaw_mode)
                self.get_logger().info(f"Yaw mode configurado: {self.yaw_mode.name}")
            except ValueError:
                self.get_logger().warn(f"Valor de yaw_mode inválido: {request.request.yaw_mode}, usando FACE_PATH por defecto")
                self.yaw_mode = YawMode.FACE_PATH
        else:
            self.get_logger().warn("yaw_mode no especificado, usando FACE_PATH por defecto")
            self.yaw_mode = YawMode.FACE_PATH

        # Procesar waypoints
        for i, wp in enumerate(request.request.waypoint):
            ned = gps_to_ned(wp.latitude, wp.longitude, wp.altitude,
                              gps_position[0], gps_position[1], gps_position[2])
            down = ned[2]
            if down > MIN_WP_ALTITUDE_AGL or down < -MAX_WP_ALTITUDE_AGL:
                self.get_logger().error(
                    f"Waypoint {i+1} rechazado: altitud AGL={fmt_float(wp.altitude)}m produce NED down={fmt_float(down)}m, "
                    f"fuera de rango seguro [-{MAX_WP_ALTITUDE_AGL}, {MIN_WP_ALTITUDE_AGL}]. Misión descartada."
                )
                self.wp = []
                self.yaw_wp = []
                response.success = False
                return response
            self.wp.append(ned)

        # Procesar valores de yaw del Float64MultiArray
        if hasattr(request.request, 'yaw') and request.request.yaw is not None and len(request.request.yaw.data) > 0:
            for i in range(len(request.request.waypoint)):
                if i < len(request.request.yaw.data):
                    self.yaw_wp.append(request.request.yaw.data[i])
                else:
                    self.yaw_wp.append(float('nan'))
                    self.get_logger().warn(f"Waypoint {i+1} sin yaw definido, se usará modo de yaw por defecto")
        else:
            # Si no hay datos de yaw, usar NaN para todos
            for i in range(len(request.request.waypoint)):
                self.yaw_wp.append(float('nan'))

        for i, waypoint in enumerate(self.wp):
            yaw_str = f"{fmt_float(self.yaw_wp[i])}" if not math.isnan(self.yaw_wp[i]) else "auto"
            self.get_logger().info(f"Waypoint {i+1}: NED({fmt_float(waypoint[0])}, {fmt_float(waypoint[1])}, {fmt_float(waypoint[2])}) Yaw: {yaw_str}")

        response.success = True
        self.get_logger().info("Mission loaded successfully with {} waypoints.".format(len(self.wp)))
        return response
    def vehicle_gnss_callback(self, vehicle_gnss):
        """Callback function for vehicle_gnss topic subscriber (selected receiver in .receiver)."""
        self.gps_position = vehicle_gnss.receiver
        if self.gps_position.fix_type < 3:  # 3D fix
            self.get_logger().warn("No valid GPS fix. Using default takeoff point.")
    def vehicle_cmd_offboard_callback(self, vehicle_command):
        """Callback function for vehicle_command_offboard topic subscriber."""
        self.get_logger().info(f"Rcv vehicle command offboard: {vehicle_command.command} param1: {vehicle_command.param1} param2: {vehicle_command.param2} param3: {vehicle_command.param3} param4: {vehicle_command.param4} param5: {vehicle_command.param5} param6: {vehicle_command.param6} param7: {vehicle_command.param7}")
        self.get_logger().info(f"Command {vehicle_command.command} not handled in offboard control")
        self.publish_vehicle_command(vehicle_command.command, param1=vehicle_command.param1, param2=vehicle_command.param2, param3=vehicle_command.param3, param4=vehicle_command.param4, param5=vehicle_command.param5, param6=vehicle_command.param6, param7=vehicle_command.param7)


    def gcs_position_callback(self, gcs_position):
        """Callback function for GCS position topic subscriber."""
        # gcs_position.position is already a list of 3 floats [x, y, z]
        self.command_position[0] = float(gcs_position.position[0])
        self.command_position[1] = float(gcs_position.position[1])
        self.command_position[2] = float(gcs_position.position[2])


    def vehicle_local_position_callback(self, vehicle_local_position):
        """Callback function for vehicle_local_position topic subscriber."""
        self.vehicle_local_position = vehicle_local_position
    def obstacle_info_callback(self, msg):
        """Keep the distance of each horizontal cone (inf when it sees nothing)."""
        self.obstacle_distances = {
            side: getattr(msg, side).distance if getattr(msg, side).detected else math.inf
            for side in HORIZONTAL_SIDES
        }
        self.obstacle_rx_time = self.get_clock().now().nanoseconds / 1e9

    def current_obstacle_distances(self):
        """Latest cone distances, or {} (no obstacles) if none arrived recently, e.g. real drone."""
        if self.obstacle_rx_time is None:
            return {}
        if self.get_clock().now().nanoseconds / 1e9 - self.obstacle_rx_time > self.obstacle_info_timeout:
            return {}
        return self.obstacle_distances

    # --- behavior tree leaves (FLYING) ---
    def obstacle_ahead(self) -> bool:
        """Condition: compute the avoidance setpoint; True when the way to the waypoint is blocked."""
        x, y, _, _ = self.fly_target
        was_engaged = self.avoidance_state.engaged
        self.avoidance_cmd = compute_avoidance(
            self.current_obstacle_distances(),
            (self.vehicle_local_position.x, self.vehicle_local_position.y),
            (x, y),
            self.vehicle_local_position.heading,
            self.avoidance_params,
            self.avoidance_state,
        )
        if self.avoidance_state.engaged != was_engaged:
            if self.avoidance_state.engaged:
                side = 'left' if self.avoidance_state.side > 0 else 'right'
                self.get_logger().warn(f"Obstacle ahead, sidestepping {side}")
            else:
                self.get_logger().info("Path clear, resuming waypoint")
        return self.avoidance_cmd is not None

    def sidestep(self) -> None:
        """Action: fly the lateral avoidance setpoint (or hold if both sides are closed)."""
        _, _, z, yaw = self.fly_target
        cmd = self.avoidance_cmd
        if cmd.blocked:
            self.get_logger().warn("Obstacle ahead and both sides blocked, holding position",
                                   throttle_duration_sec=STATUS_LOG_PERIOD_SEC)
        self.publish_goto_setpoint(cmd.north, cmd.east, z, heading=yaw, vel_xy=self.avoidance_vel_xy)

    def follow_waypoint(self) -> None:
        """Action: fly to the current waypoint."""
        x, y, z, yaw = self.fly_target
        self.publish_goto_setpoint(x, y, z, heading=yaw)

    def vehicle_global_position_callback(self, vehicle_global_position):
        """Callback function for vehicle_global_position topic subscriber."""
        self.vehicle_global_position = vehicle_global_position

    def vehicle_status_callback(self, vehicle_status):
        """Callback function for vehicle_status topic subscriber."""
        prev = self.vehicle_status
        if self.status_initialized and (vehicle_status.nav_state != prev.nav_state or vehicle_status.arming_state != prev.arming_state):
            self.log_vehicle_status_transition(prev, vehicle_status)
        self.vehicle_status = vehicle_status
        self.status_initialized = True

    def log_vehicle_status_transition(self, prev, curr):
        """Log why nav_state/arming_state changed, e.g. why the vehicle left OFFBOARD."""
        prev_nav = NAV_STATE_NAMES.get(prev.nav_state, prev.nav_state)
        curr_nav = NAV_STATE_NAMES.get(curr.nav_state, curr.nav_state)
        active_failures = [name for val, name in FAILURE_FLAG_NAMES.items() if curr.failure_detector_status & val]
        disarm_reason = DISARM_REASON_NAMES.get(curr.latest_disarming_reason, curr.latest_disarming_reason)
        self.get_logger().warn(
            f"Vehicle status change: nav_state {prev_nav} -> {curr_nav}, arming_state {prev.arming_state} -> {curr.arming_state} | "
            f"failsafe={curr.failsafe} failsafe_defer_state={curr.failsafe_defer_state} "
            f"pre_flight_checks_pass={curr.pre_flight_checks_pass} gcs_connection_lost={curr.gcs_connection_lost} "
            f"failures={active_failures if active_failures else 'none'} latest_disarming_reason={disarm_reason}"
        )

    def vehicle_cmdResponse_callback(self, vehicle_cmdResponse):
        """Callback function for vehicle_command_ack topic subscriber."""
        self.get_logger().info(f"Cmd response: {vehicle_cmdResponse.command} result: {vehicle_cmdResponse.result}")
        if vehicle_cmdResponse.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM:
            self.vehicle_command_offboard_ack_publisher.publish(vehicle_cmdResponse)
            if vehicle_cmdResponse.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                self.get_logger().info("Vehicle armed successfully")
            else:
                self.get_logger().warn("Vehicle failed to arm")
        if vehicle_cmdResponse.command == VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF:
            self.vehicle_command_offboard_ack_publisher.publish(vehicle_cmdResponse)
            if vehicle_cmdResponse.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                self.get_logger().info("Takeoff command accepted")
            else:
                self.get_logger().warn("Takeoff command failed")
                self.uav_state = UAVState.IDLE
        if vehicle_cmdResponse.command == VehicleCommand.VEHICLE_CMD_NAV_LAND:
            self.vehicle_command_offboard_ack_publisher.publish(vehicle_cmdResponse)
            if vehicle_cmdResponse.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                self.get_logger().info("Land command accepted")
            else:
                self.get_logger().warn("Land command failed")
                self.uav_state = UAVState.FLYING
    

    def arm(self):
        """Send an arm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def disarm(self):
        """Send a disarm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
        self.get_logger().info('Disarm command sent')

    def engage_offboard_mode(self):
        """Switch to offboard mode."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def takeoff(self, altitude: float = 5.0):
        """Send a takeoff command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF,param1=1.0,param7=altitude)
        self.get_logger().info(f"Takeoff command sent with altitude: {altitude}")

    def land(self):
        """Switch to land mode."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Switching to land mode")

    def publish_offboard_control_heartbeat_signal(self):
        """Publish the offboard control mode."""
        msg = OffboardControlMode()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.offboard_control_mode_publisher.publish(msg)

    def publish_position_setpoint(self, x: float, y: float, z: float,heading: float=1.57079,vx:float =float('nan'), vy:float =float('nan'), vz:float =float('nan')) -> None:
        """Publish the trajectory setpoint."""
        self.commanded_position[0] = x
        self.commanded_position[1] = y
        self.commanded_position[2] = z

        msg = TrajectorySetpoint()
        # Ensure all values are explicitly float type
        msg.position = [float(x), float(y), float(z)]
        msg.velocity = [float(vx), float(vy), float(vz)]
        msg.yaw = heading
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.trajectory_setpoint_publisher.publish(msg)
        #self.get_logger().info(f"Publishing position setpoints {[x, y, z]}")
    
    def publish_goto_setpoint(self, x: float, y: float, z: float, heading: float=1.57079, vel_xy: float = 5.0, vel_z: float = 2.0) -> None:
        # self.get_logger().info(f"Goto setpoint: pos=[{x:.2f}, {y:.2f}, {z:.2f}] heading={heading:.2f} vel_xy={vel_xy:.2f} vel_z={vel_z:.2f}")
        msg = GotoSetpoint()
        msg.position = [float(x), float(y), float(z)]
        msg.heading = heading # (optional) [rad] [-pi,pi] from North
        msg.max_horizontal_speed = vel_xy
        msg.max_vertical_speed = vel_z
        msg.max_heading_rate = 10.0
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)

        if YawMode.WP_YAW == self.yaw_mode or YawMode.FACE_PATH == self.yaw_mode:
            msg.flag_control_heading = True
        
        self.goto_setpoint_publisher.publish(msg)
    def publish_vehicle_command(self, command, **params) -> None:
        """Publish a vehicle command."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = self.drone_id 
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.vehicle_command_publisher.publish(msg)

    def getYaw(self, wp_index):
        """Calculate dynamic yaw based on movement direction."""
        if self.yaw_mode  == YawMode.FACE_PATH:
                x = self.wp[wp_index][0]
                y = self.wp[wp_index][1]

                dx = x - self.vehicle_local_position.x
                dy = y - self.vehicle_local_position.y

                dinamic_yaw= math.atan2(dy, dx)

                return dinamic_yaw
        if self.yaw_mode == YawMode.WP_YAW:
            # Verificar que el indice sea valido y que el yaw no sea NaN
            if 0 <= wp_index < len(self.yaw_wp):
                yaw_value = self.yaw_wp[wp_index]*(math.pi/180)  # Convertir a radianes
                if not math.isnan(yaw_value):
                    my_yaw = yaw_value
                    self.get_logger().info(f"yaw waypoint {wp_index}: {my_yaw} radianes ({self.yaw_wp[wp_index]} grados)")
                    return yaw_value
                else:
                    # Si el yaw es NaN, calcular yaw dinamico
                    self.get_logger().warn(f"Yaw no definido para waypoint {wp_index}, usando FACE_PATH")
                    x = self.wp[wp_index][0]
                    y = self.wp[wp_index][1]
                    dx = x - self.vehicle_local_position.x
                    dy = y - self.vehicle_local_position.y
                    return math.atan2(dy, dx)
            else:
                self.get_logger().error(f"Indice de waypoint invalido: {wp_index}")
        return 1.57079  # Default yaw (90 degrees)
        
    def timer_callback(self) -> None:
        """Callback function for the timer."""
        self.publish_offboard_control_heartbeat_signal()

        #self.get_logger().info(
        #    f"M: {self.uav_state} - s: {self.vehicle_status.nav_state} - Cmded: [{fmt_float(self.commanded_position[0])}, {fmt_float(self.commanded_position[1])}, {fmt_float(self.commanded_position[2])}] "
        #    f"- Real: [{fmt_float(self.vehicle_local_position.x)}, {fmt_float(self.vehicle_local_position.y)}, {fmt_float(self.vehicle_local_position.z)}]"
        #)

        if self.uav_state == UAVState.IDLE:
            if self.start:
                self.uav_state = UAVState.TAKEOFF
            #self.publish_position_setpoint(0.0, 0.0, 0.0)
            #self.get_logger().info("UAV is in IDLE state, holding position at (0,0,0)")

        if self.uav_state == UAVState.TAKEOFF:
            #self.get_logger().info("Takeoff command received, moving to takeoff height")
            if self.offboard_setpoint_counter == 10 :
                self.get_logger().info("Engaging offboard mode and arming the vehicle")
                self.engage_offboard_mode()
            if self.offboard_setpoint_counter == 11 :
                self.arm()
                self.publish_goto_setpoint(self.takeoff_point[0], self.takeoff_point[1], - 1.0, vel_xy=1.0, vel_z=0.5 )
            
            if self.offboard_setpoint_counter == 14 :
                if self.vehicle_status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD and self.vehicle_status.arming_state == VehicleStatus.ARMING_STATE_ARMED:
                    self.get_logger().info("Vehicle is in OFFBOARD mode and armed, proceeding with takeoff")
                else:
                    self.get_logger().warn("Vehicle is not in OFFBOARD mode or not armed yet, waiting...")

            if self.offboard_setpoint_counter > 20 :
                self.publish_goto_setpoint(self.takeoff_point[0], self.takeoff_point[1], -10 )

            if self.vehicle_local_position.z < -10 + 0.5:
                self.get_logger().info("Takeoff completed")
                self.uav_state = UAVState.FLYING

            if self.offboard_setpoint_counter < 90:
                self.offboard_setpoint_counter += 1

            self.get_logger().info(
                f"TAKEOFF status: z={fmt_float(self.vehicle_local_position.z)} "
                f"nav_state={self.vehicle_status.nav_state} arming_state={self.vehicle_status.arming_state} "
                f"counter={self.offboard_setpoint_counter}",
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )

        if self.uav_state == UAVState.FLYING:

            x = self.wp[self.wp_index][0]
            y = self.wp[self.wp_index][1]
            z = self.wp[self.wp_index][2]

            dist = math.sqrt((self.vehicle_local_position.x - x)**2 + (self.vehicle_local_position.y - y)**2 + (self.vehicle_local_position.z - z)**2)

            self.get_logger().info(
                f"FLYING status: wp={self.wp_index+1}/{len(self.wp)} target=({fmt_float(x)}, {fmt_float(y)}, {fmt_float(z)}) "
                f"current=({fmt_float(self.vehicle_local_position.x)}, {fmt_float(self.vehicle_local_position.y)}, {fmt_float(self.vehicle_local_position.z)}) "
                f"dist={fmt_float(dist)} nav_state={self.vehicle_status.nav_state}",
                throttle_duration_sec=STATUS_LOG_PERIOD_SEC
            )

            if dist <= 0.3:
                now = self.get_clock().now().nanoseconds / 1e9  # segundos

                if not self.wp_waiting:
                    self.get_logger().info(f"Reached waypoint {self.wp_index+1} at ({x}, {y}, {z}), waiting {self.wp_stay_time}s")
                    self.wp_arrival_time = now
                    self.wp_waiting = True

                elif (now - self.wp_arrival_time) >= self.wp_stay_time:
                    self.wp_waiting = False
                    if self.wp_index < len(self.wp)-1:
                        self.wp_index += 1
                    else:
                        self.wp_index = 0
                        self.uav_state = UAVState.LANDING
                        self.avoidance_state = AvoidanceState()
            else:
                self.wp_waiting = False

            # Calcular heading dinámico basado en la dirección de movimiento
            yaw = self.getYaw(self.wp_index)

            # El behavior tree decide: esquivar (prioridad) o seguir el waypoint
            self.fly_target = (x, y, z, yaw)
            self.flying_tree.tick()

        if self.uav_state == UAVState.LANDING:
            if (abs(self.vehicle_local_position.x) > 0.5 or abs(self.vehicle_local_position.y) > 0.5 or self.vehicle_local_position.z > self.takeoff_height + 0.5):
                self.get_logger().info(
                    "Waiting to reach landing position (0,0,{}) | Current position: x={:.2f}, y={:.2f}, z={:.2f}".format(
                        self.takeoff_height,
                        self.vehicle_local_position.x,
                        self.vehicle_local_position.y,
                        self.vehicle_local_position.z
                    ),
                    throttle_duration_sec=STATUS_LOG_PERIOD_SEC
                )
                self.publish_goto_setpoint(0.0, 0.0, self.takeoff_height)
            else:
                self.get_logger().info("Landing...")
                self.land()
                self.uav_state = UAVState.IDLE
                self.offboard_setpoint_counter = 0
                self.start = False


        if self.vehicle_status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD and self.uav_state == UAVState.FLYING:
            self.uav_state = UAVState.EMERGENCY
            self.get_logger().info("Emergency: Vehicle exited OFFBOARD mode during flight")

        if self.uav_state == UAVState.EMERGENCY:
            self.publish_goto_setpoint(0.0, 0.0, self.takeoff_height)




def main(args=None) -> None:
    print('Starting offboard control node...')
    rclpy.init(args=args)
    offboard_control = OffboardControl()
    rclpy.spin(offboard_control)
    offboard_control.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(e)
