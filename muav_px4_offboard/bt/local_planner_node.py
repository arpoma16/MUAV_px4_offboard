#!/usr/bin/env python3
"""Local planner node: turns the remembered obstacle map into a safe horizontal velocity towards the goal.

It plays the role of Nav2's controller_server for the mission tree: the tree never sees the map, it only
sends the goal and reads a compact result (the same pattern as the perception metrics).

Inputs
  ``<ns>/bt/local_map``  PointCloud2 (odom frame, ENU): occupied cells of the 3D memory (perception_node)
  ``<ns>/bt/goal``       Float32MultiArray [pos_n, pos_e, pos_d, goal_n, goal_e, goal_d, vel_n, vel_e]
                         (PX4 NED, from the tree; the velocity is optional, zero if missing)
  TF odom <- base_link   vehicle position in the map frame

The goal is received in PX4's NED frame and converted as a displacement from the vehicle, so the origin of
odom and of PX4's local frame do not need to coincide: only the axes (odom ENU aligned with NED) must.

Output ``<ns>/bt/avoid_cmd`` (Float32MultiArray, NED velocity):
  [status, v_north, v_east, clearance, blocked, dist_goal, stuck]
  status: 1 FREE (straight path clear), 2 AVOID (follow v), 3 NO_PATH (boxed in or stuck in a local minimum)
Nothing is published while there is no fresh goal or map: the tree then falls back to its reactive logic.
Visualization (only while subscribed): ``<ns>/bt/local_plan_markers`` (straight line to the goal and the arc the
planner intends to fly) and ``<ns>/bt/flown_path`` (nav_msgs/Path with where the vehicle has been).

Sandbox: while no mission goal arrives (the vehicle hovers, the mission is over, nothing was started) the planner is idle.
To watch it anyway, pick a goal with RViz's "2D Goal Pose" tool (``<ns>/bt/debug_goal``, PoseStamped in the odom frame): it
plans from where the vehicle is towards that point and draws it, but publishes NO ``avoid_cmd``, so it cannot drive
anything. A mission goal takes precedence over it.
"""

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
import tf2_ros

from muav_px4_offboard.core import local_planner as LP


class LocalPlannerNode(Node):

    def __init__(self) -> None:
        super().__init__('local_planner')

        self.declare_parameter('namespace', '')
        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        prefix = f'{namespace}/' if namespace else ''

        # Shared with the rest of the BT config (same names as in bt_mission.yaml)
        self.declare_parameter('cruise_vel_xy', 5.0)
        self.declare_parameter('evasion_vel_max', 2.5)
        self.declare_parameter('d_seguridad', 1.5)
        self.declare_parameter('hysteresis', 1.0)
        self.declare_parameter('map_vertical_band', 0.6)
        self.declare_parameter('map_max_range', 10.0)
        self.declare_parameter('odom_frame', f'{prefix}odom')
        self.declare_parameter('base_frame', f'{prefix}base_link')
        # Planner
        self.declare_parameter('planner_rate_hz', 10.0)
        self.declare_parameter('planner_horizon', 2.0)         # [s] each candidate is simulated this long
        self.declare_parameter('planner_w_goal', 1.0)
        self.declare_parameter('planner_w_clear', 0.6)
        self.declare_parameter('planner_w_smooth', 0.3)
        self.declare_parameter('planner_side_deadband', 1.0)   # [m] an arc ending within this of the goal line has no side
        self.declare_parameter('planner_side_lock_time', 0.0)  # [s] the chosen side is kept this long (0 = off)
        self.declare_parameter('planner_n_omega', 13)          # arcs per speed
        self.declare_parameter('planner_margin', 2.0)          # [m] clearance the arcs keep (above the emergency distance)
        self.declare_parameter('planner_a_max', 2.0)           # [m/s^2] speed change and lateral acceleration limit
        self.declare_parameter('planner_omega_max', 1.0)       # [rad/s] top turn rate of the velocity vector
        self.declare_parameter('planner_lookahead_time', 1.0)  # [s] the command is the arc velocity this far ahead
        self.declare_parameter('planner_w_speed', 0.2)
        self.declare_parameter('flown_path_min_step', 0.2)     # [m] spacing of the poses of the flown path
        self.declare_parameter('flown_path_max_points', 3000)
        self.declare_parameter('flown_path_hz', 5.0)
        self.declare_parameter('goal_timeout', 1.0)            # [s] older goal/map: publish nothing
        self.declare_parameter('map_timeout', 1.0)
        self.declare_parameter('stuck_window', 15.0)           # [s] avoiding without progress -> NO_PATH
        self.declare_parameter('stuck_min_gain', 0.5)          # [m] progress that restarts that clock
        self.declare_parameter('debug_goal_reach', 1.0)        # [m] the sandbox goal ends when the vehicle is this close
        self.declare_parameter('debug_goal_timeout', 120.0)    # [s] ...or after this long
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.odom_frame, self.base_frame = g('odom_frame'), g('base_frame')
        self.goal_timeout, self.map_timeout = g('goal_timeout'), g('map_timeout')

        margin = g('planner_margin')
        self.planner = LP.LocalPlanner(LP.PlannerParams(
            v_max=g('cruise_vel_xy'), v_evade=g('evasion_vel_max'), horizon=g('planner_horizon'),
            inflate=margin, hard_inflate=min(margin, g('d_seguridad') + 0.2),   # fallback just above the emergency
            hysteresis=g('hysteresis'), band=g('map_vertical_band'), max_range=g('map_max_range'),
            a_max=g('planner_a_max'), omega_max=g('planner_omega_max'), n_omega=g('planner_n_omega'),
            lookahead_time=g('planner_lookahead_time'), side_deadband=g('planner_side_deadband'),
            side_lock_time=g('planner_side_lock_time'), w_goal=g('planner_w_goal'), w_clear=g('planner_w_clear'),
            w_smooth=g('planner_w_smooth'), w_speed=g('planner_w_speed')))
        self.monitor = LP.ProgressMonitor(g('stuck_window'), g('stuck_min_gain'))
        self.sandbox = LP.SandboxGoal(g('debug_goal_reach'), g('debug_goal_timeout'))
        self.velocity = LP.VelocityEstimator()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.cells = None            # Nx3 ENU
        self._cells_rx = None
        self.goal = None             # (pos_ned, goal_ned, vel_ned)
        self.flown = Path()          # where the vehicle has been (odom frame)
        self.flown.header.frame_id = self.odom_frame
        self.flown_min_step, self.flown_max = g('flown_path_min_step'), int(g('flown_path_max_points'))
        self._goal_rx = None
        self._last = None            # (pos_enu, goal_enu, result, stuck) for the markers
        self._logged = (None, None, None)   # (mode, status, side) of the last logged change
        self._active = False         # planning with fresh inputs (to log once when it stops)

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(PointCloud2, f'{self.ns}/bt/local_map', self.on_map, qos)
        self.create_subscription(Float32MultiArray, f'{self.ns}/bt/goal', self.on_goal, qos)
        self.create_subscription(PoseStamped, f'{self.ns}/bt/debug_goal', self.on_debug_goal, qos)
        self.cmd_publisher = self.create_publisher(Float32MultiArray, f'{self.ns}/bt/avoid_cmd', qos)
        self.marker_publisher = self.create_publisher(MarkerArray, f'{self.ns}/bt/local_plan_markers', 1)
        self.flown_publisher = self.create_publisher(Path, f'{self.ns}/bt/flown_path', 1)
        self.create_timer(1.0 / float(g('flown_path_hz')), self.publish_flown_path)
        self.create_timer(1.0 / float(g('planner_rate_hz')), self.step)
        self.get_logger().info(f'Local planner ready: {self.ns}/bt/goal + local_map -> {self.ns}/bt/avoid_cmd')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    # --- inputs ---------------------------------------------------------------------------------
    def on_map(self, msg) -> None:
        if msg.width == 0:
            self.cells = np.zeros((0, 3))
        else:
            raw = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
            self.cells = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(float)
        self._cells_rx = self._now()

    def on_goal(self, msg) -> None:
        if len(msg.data) >= 6:
            vel = tuple(msg.data[6:8]) if len(msg.data) >= 8 else (0.0, 0.0)
            self.goal = (tuple(msg.data[0:3]), tuple(msg.data[3:6]), vel)
            self._goal_rx = self._now()

    def on_debug_goal(self, msg) -> None:
        if msg.header.frame_id not in (self.odom_frame, ''):
            self.get_logger().warn(f"debug goal ignored: it is in '{msg.header.frame_id}', set the RViz Fixed Frame to "
                                   f"'{self.odom_frame}' before clicking")
            return
        self.sandbox.set((msg.pose.position.x, msg.pose.position.y), self._now())
        self.get_logger().info(f"sandbox goal ({msg.pose.position.x:.1f}, {msg.pose.position.y:.1f}): planning towards it "
                               f"without commanding the vehicle")

    def _vehicle_position(self):
        try:
            t = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException:
            return None
        tr = t.transform.translation
        return np.array([tr.x, tr.y, tr.z])

    # --- planning -------------------------------------------------------------------------------
    def step(self) -> None:
        now = self._now()
        pos = self._vehicle_position()
        self._track(pos)
        map_fresh = self.cells is not None and now - self._cells_rx <= self.map_timeout
        mission_goal = self.goal is not None and now - self._goal_rx <= self.goal_timeout
        sandbox_goal = None
        if pos is not None:
            vel_est = self.velocity.update(now, pos)
            sandbox_goal, ended = self.sandbox.active(pos, now)
            if ended:
                self.get_logger().info(f"sandbox goal {ended}")

        if pos is None or not map_fresh or not (mission_goal or sandbox_goal):
            if self._active:
                self._active = False
                self.get_logger().warn(
                    f"planner idle: mission goal age={now - self._goal_rx if self._goal_rx else math.inf:.1f}s "
                    f"(limit {self.goal_timeout}s), map age={now - self._cells_rx if self._cells_rx else math.inf:.1f}s "
                    f"(limit {self.map_timeout}s), TF={'ok' if pos is not None else 'MISSING'}; pick a goal in RViz "
                    f"(2D Goal Pose) to watch it without a mission")
            self.planner.reset()
            self.monitor.reset()
            self._last = None
            return

        self._active = True
        if mission_goal:
            mode = 'mission'
            (pn, pe, pd), (gn, ge, gd), (vn, ve) = self.goal
            dx, dy, dz = LP.ned_to_enu(gn - pn, ge - pe, gd - pd)       # displacement to the goal, as ENU
            goal_enu = pos + np.array([dx, dy, dz])
            vel_enu = LP.ned_to_enu(vn, ve, 0.0)[:2]
        else:
            mode = 'sandbox'
            goal_enu = np.array([sandbox_goal[0], sandbox_goal[1], pos[2]])
            vel_enu = vel_est
        result = self.planner.plan(self.cells, pos, goal_enu, vel=vel_enu, t=now)

        stuck = self.monitor.update(now, result.status == LP.STATUS_AVOID, result.dist_goal)
        status = LP.STATUS_NO_PATH if stuck else result.status
        vel = (0.0, 0.0) if status == LP.STATUS_NO_PATH else result.vel
        if mode == 'mission':       # the sandbox only draws: it never publishes a command
            v_n, v_e, _ = LP.enu_to_ned(vel[0], vel[1], 0.0)
            clearance = result.clearance if math.isfinite(result.clearance) else 999.0
            self.cmd_publisher.publish(Float32MultiArray(data=[
                float(status), float(v_n), float(v_e), float(clearance), float(result.blocked),
                float(result.dist_goal), float(stuck)]))
        self._last = (pos, goal_enu, result, status, mode)
        self._log_change(pos, vel, status, result, mode)
        self.publish_markers()

    def _log_change(self, pos, vel, status, result, mode='mission') -> None:
        """One line whenever the status or the side of the avoidance changes (not every cycle): lets a run be
        read afterwards (does it flip sides? how many cells did it see? what did it command?)."""
        side = result.side if status == LP.STATUS_AVOID else 0      # +1 passes left of the goal line, -1 right
        if (mode, status, side) == self._logged:
            return
        names = {LP.STATUS_FREE: 'FREE', LP.STATUS_AVOID: 'AVOID', LP.STATUS_NO_PATH: 'NO_PATH'}
        self.get_logger().info(
            f"[{mode}] plan {names.get(status, status)} side={side:+d}{' FLIPPED' if result.flipped else ''} "
            f"pos=({pos[0]:.1f}, {pos[1]:.1f}) "
            f"v_cmd=({vel[0]:.1f}, {vel[1]:.1f}) clearance={result.clearance:.1f} m "
            f"dist_goal={result.dist_goal:.1f} m cells={0 if self.cells is None else len(self.cells)}")
        self._logged = (mode, status, side)

    # --- flown path -----------------------------------------------------------------------------
    def _track(self, pos) -> None:
        """Remember where the vehicle has been (a pose every ``flown_path_min_step`` metres)."""
        if pos is None:
            return
        if self.flown.poses:
            last = self.flown.poses[-1].pose.position
            if math.hypot(pos[0] - last.x, pos[1] - last.y) + abs(pos[2] - last.z) < self.flown_min_step:
                return
        pose = PoseStamped()
        pose.header.frame_id = self.odom_frame
        pose.pose.position = Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]))
        pose.pose.orientation.w = 1.0
        self.flown.poses.append(pose)
        del self.flown.poses[:-self.flown_max]

    def publish_flown_path(self) -> None:
        if self.flown_publisher.get_subscription_count() > 0 and self.flown.poses:
            self.flown.header.stamp = self.get_clock().now().to_msg()
            self.flown_publisher.publish(self.flown)

    # --- visualization --------------------------------------------------------------------------
    def publish_markers(self) -> None:
        if self.marker_publisher.get_subscription_count() == 0 or self._last is None:
            return
        pos, goal, result, status, mode = self._last
        stamp = self.get_clock().now().to_msg()

        def line(mid, points, color, width):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.odom_frame
            m.ns, m.id, m.type, m.action = 'local_plan', mid, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.lifetime = Duration(seconds=0.5).to_msg()   # if the planner stops, the curve disappears (not frozen)
            m.scale.x = width
            m.color = color
            m.points = [Point(x=float(x), y=float(y), z=float(pos[2])) for x, y in points]
            return m

        origin = [pos[:2]]
        markers = [line(0, origin + [goal[:2]], ColorRGBA(r=0.9, g=0.9, b=0.2, a=0.5), 0.04)]   # straight to goal
        if status == LP.STATUS_NO_PATH:
            color = ColorRGBA(r=1.0, g=0.1, b=0.1, a=1.0)
        elif status == LP.STATUS_AVOID:
            color = ColorRGBA(r=0.1, g=0.8, b=1.0, a=1.0)
        else:
            color = ColorRGBA(r=0.2, g=1.0, b=0.2, a=1.0)
        markers.append(line(1, origin + [tuple(p) for p in result.path], color, 0.12))          # chosen trajectory

        def base(mid, kind):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.odom_frame
            m.ns, m.id, m.type, m.action = 'local_plan', mid, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.lifetime = Duration(seconds=0.5).to_msg()
            return m

        sandbox = mode == 'sandbox'
        target = base(2, Marker.SPHERE)                                  # the goal: orange when picked by hand
        target.pose.position = Point(x=float(goal[0]), y=float(goal[1]), z=float(pos[2]))
        target.scale.x = target.scale.y = target.scale.z = 0.6
        target.color = ColorRGBA(r=1.0, g=0.55, b=0.0, a=0.9) if sandbox else ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.6)
        label = base(3, Marker.TEXT_VIEW_FACING)
        label.pose.position = Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]) + 1.5)
        label.scale.z = 0.5
        label.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        names = {LP.STATUS_FREE: 'FREE', LP.STATUS_AVOID: 'AVOID', LP.STATUS_NO_PATH: 'NO_PATH'}
        label.text = f"{'SANDBOX' if sandbox else 'MISSION'} {names.get(status, status)} d={result.dist_goal:.1f} m"
        markers += [target, label]
        self.marker_publisher.publish(MarkerArray(markers=markers))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LocalPlannerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
