"""Behavior-tree leaves of the autonomous mission.

Every node only talks to the shared MissionBlackboard and to a small ``commands`` object
(engage_offboard / arm / land), so the tree has no ROS dependency and can be tested with fakes.
Conditions are the ones of the spec; the *Despegue*, *Aterrizar* and *Emergencia modo* nodes extend
the spec's waypoint cycle to the whole flow (takeoff, landing, loss of OFFBOARD).
"""

import math
import time
from dataclasses import dataclass

import py_trees
from py_trees.common import Status

from muav_px4_offboard.bt.blackboard import MODO_POSICION, MODO_VELOCIDAD, TrackedBlackboard
from muav_px4_offboard.bt.commands import (
    REASON_OBSTACLE, REASON_TIMEOUT, RESULT_ACCEPTED, RESULT_FAILED, finish_move)
from muav_px4_offboard.core.local_planner import STATUS_AVOID, STATUS_NO_PATH
from muav_px4_offboard.core import gimbal as GB
from muav_px4_offboard.core import visual_landing as VL
from muav_px4_offboard.core.mission import FinishAction, Mission


@dataclass
class BTParams:
    acceptance_radius: float = 0.5   # m, waypoint reached
    dwell_time: float = 1.0          # s to wait at each waypoint (same as the FSM)
    d_seguridad: float = 1.5         # m, critical proximity -> hover
    hysteresis: float = 1.0          # m, extra distance before leaving the avoidance
    cruise_vel_xy: float = 5.0       # m/s, horizontal speed cap while navigating
    evasion_vel_lat: float = 1.5     # m/s, lateral speed while avoiding (reactive fallback)
    evasion_vel_max: float = 2.5     # m/s, horizontal speed cap while avoiding (below the cruise speed)
    evasion_face_velocity: bool = True   # while avoiding, yaw towards the direction of travel (the cones look where it goes)
    evasion_yaw_min_speed: float = 0.5   # m/s, below this the yaw is kept (the direction is not reliable)
    evasion_vz_kp: float = 0.8       # 1/s, altitude hold gain while avoiding
    evasion_vz_max: float = 1.0      # m/s
    retreat_vel_max: float = 0.6     # m/s, top speed of the emergency back-off
    retreat_vel_min: float = 0.15    # m/s, floor so the back-off always clears the release distance
    retreat_kp: float = 0.5          # 1/s, back-off speed per metre still missing to the release distance
    recovery_wait_time: float = 3.0      # s hovering before backing up when there is no path
    recovery_backup_time: float = 2.0    # s backing up along the heading
    recovery_max_attempts: int = 3       # wait+backup rounds before aborting the mission (fly home)
    recovery_reset_time: float = 30.0    # s without needing a recovery before the attempts are forgotten
    move_default_speed: float = 2.0      # m/s of a GCS relative move that does not give a speed (cruise_vel_xy caps it)
    move_max_distance: float = 20.0      # m per axis of one relative move
    move_min_distance: float = 0.3       # m, a smaller move (or one the obstacles shorten below this) is rejected
    move_margin: float = 2.0             # m, a move is shortened to stop this far from the closest obstacle (> d_seguridad)
    move_min_altitude: float = 2.0       # m AGL, a move cannot take the vehicle lower than this
    move_timeout_slack: float = 10.0     # s added to twice the expected duration before a move is given up
    move_require_perception: bool = True # without fresh obstacle data a move is refused: its path cannot be checked
    visual_descent_speed: float = 0.5    # m/s, descent while centering over the ArUco marker (finish_action 5)
    visual_xy_kp: float = 0.8            # 1/s, marker error -> horizontal velocity
    visual_max_xy_speed: float = 1.0     # m/s
    visual_centered_tolerance: float = 0.15   # m, horizontal error considered centered
    visual_land_height: float = 0.6      # m AGL, final NAV_LAND once below this and centered
    visual_yaw_kp: float = 1.0           # rad of yaw lead per rad of marker heading error
    visual_max_yaw_lead: float = 0.5     # rad
    visual_marker_timeout: float = 3.0   # s, a marker pose older than this counts as lost
    visual_search_time: float = 10.0     # s hovering at the last waypoint waiting to see the marker
    visual_lost_timeout: float = 15.0    # s hovering with the marker lost during the descent
    # --- marker on a MOVING platform (a boat); both off by default so a static marker behaves as before ---
    visual_platform_ff: bool = False     # follow the platform velocity (vehicle + marker velocity seen by the camera) as feedforward
    visual_ff_alpha: float = 0.2         # low-pass of that velocity per tick (1 = no filter)
    visual_ff_max_speed: float = 3.0     # m/s, clamp of the feedforward
    visual_blind_height: float = 1.2     # m AGL: with the feedforward on, below this a lost marker does not stop the descent
    visual_lost_action: str = 'land'     # marker not found / lost for good: 'land' here, or 'retry' (climb and search again, never land blind)
    visual_retry_max: int = 3            # 'retry': climbs before giving up and hovering (it does not land)
    visual_retry_height: float = 8.0     # m AGL the retry climbs to, for a wider view of the deck
    visual_retry_climb_speed: float = 1.0   # m/s
    gimbal_timeout: float = 2.0          # s without gimbal_device_attitude_status -> the gimbal is not there
    gimbal_pitch_tol_deg: float = 5.0    # deg from straight down that still counts as pointing down
    gimbal_yaw_tol_deg: float = 5.0      # deg from the vehicle heading that still counts as aligned
    gimbal_moving_rate: float = 0.05     # rad/s, angular speed above which the gimbal counts as moving
    gimbal_yaw_flags: int = 16           # param5 of DO_GIMBAL_MANAGER_PITCHYAW (16 = YAW_LOCK: yaw fixed in the world)
    gimbal_resend_period: float = 1.0    # s between the commands that (re)point the gimbal while it is not aligned
    gimbal_align_timeout: float = 10.0   # s to get it pointing down and aligned before landing normally instead
    takeoff_height: float = 10.0     # m AGL
    takeoff_tolerance: float = 0.5   # m
    landing_height: float = 5.0      # m AGL, hold point above home before commanding land
    landing_radius: float = 0.5      # m
    home_at_launch: bool = False     # home = the (N, E) where the vehicle takes off, not the EKF origin (0, 0)
    engage_tick: int = 10            # takeoff tick at which OFFBOARD is requested
    arm_tick: int = 11               # takeoff tick at which the vehicle is armed


# Blackboard keys behind each direction of the emergency: the live sensors and the remembered map.
# The closest of them wins, so an obstacle in a blind spot of the sensors is still seen through the map.
DIRECTION_KEYS = {
    'front': ('d_obstaculo_frontal', 'd_mapa_frontal'),
    'back': ('d_trasero', 'd_mapa_trasero'),
    'left': ('d_lateral_izq', 'd_mapa_izq'),
    'right': ('d_lateral_der', 'd_mapa_der'),
    'up': ('d_arriba', 'd_mapa_arriba'),
    'down': ('d_abajo', 'd_mapa_abajo'),
}


def direction_distance(bb, direction):
    """Closest known obstacle (sensors or map) in a direction of DIRECTION_KEYS."""
    return min(bb.get(k) for k in DIRECTION_KEYS[direction])


class _Node(py_trees.behaviour.Behaviour):
    def __init__(self, name, bb, params, logger=None):
        super().__init__(name)
        # Proxy: registers the keys this node touches so py_trees_ros_viewer lists them on the node
        self.bb = TrackedBlackboard(bb, self.attach_blackboard_client(name=name))
        self.p = params
        self._logger = logger

    def _warn(self, msg):
        if self._logger is not None:
            self._logger.warn(msg)

    def _info(self, msg):
        if self._logger is not None:
            self._logger.info(msg)


# ---------------------------------------------------------------------------------------- conditions
class ConditionQuedanWaypoints(_Node):
    """SUCCESS if current_index < len(waypoints), updating pos_target to that waypoint.

    With the finish action CONTINUE_UNTIL_STOP the mission starts over from the first waypoint instead of ending,
    and a stop request ends it at once (wherever the vehicle is), not at the end of the lap."""

    def update(self):
        with self.bb.lock:
            waypoints = self.bb.waypoints
            index = self.bb.current_index
            endless = self.bb.mission.finish_action == FinishAction.CONTINUE_UNTIL_STOP
            if endless and not self.bb.get('start_requested'):
                return Status.FAILURE                      # stopped: ActionFinMision hovers where it is
            self.bb.set(phase='cycle')
            if index >= len(waypoints):
                if endless:
                    self._info("Mission finished: starting over (finish action: continue until stop)")
                    self.bb.current_index = index = 0
                else:
                    return Status.FAILURE
            self.bb.set(pos_target=waypoints[index])
        return Status.SUCCESS


class ConditionObstaculoInRuta(_Node):
    """SUCCESS if the straight path is blocked and the local planner found a way around.

    Without a fresh planner result it falls back to the reactive rule: the frontal obstacle is within
    the dynamic activation distance.

    (Reactive fallback) latched with a small hysteresis so the maneuver does not flicker at the threshold,
    and an obstacle farther than the waypoint is not considered to be in the way.
    """

    def __init__(self, name, bb, params, logger=None):
        super().__init__(name, bb, params, logger)
        self._engaged = False

    def update(self):
        if self.bb.get('plan_valid'):
            # The local planner (remembered map, no blind spots) decides; its own hysteresis applies
            engaged = self.bb.get('plan_status') == STATUS_AVOID
            if engaged != self._engaged:
                self._info(f"Avoidance {'engaged' if engaged else 'released'} by the local planner")
            self._engaged = engaged
            return Status.SUCCESS if engaged else Status.FAILURE
        d = self.bb.get('d_obstaculo_frontal')
        d_activa = self.bb.get('d_umbral_activa')
        pn, pe, _ = self.bb.get('pos_current')
        tn, te, _ = self.bb.get('pos_target')
        beyond_waypoint = d >= math.hypot(tn - pn, te - pe)
        threshold = d_activa + (self.p.hysteresis if self._engaged else 0.0)
        engaged = (not beyond_waypoint) and d <= threshold
        if engaged != self._engaged:
            self._info(f"Avoidance {'engaged' if engaged else 'released'}: d_frontal={d:.1f} m, d_activa={d_activa:.1f} m")
        self._engaged = engaged
        return Status.SUCCESS if engaged else Status.FAILURE


class ConditionEmergencia(_Node):
    """SUCCESS when an obstacle in ANY direction is critically close (d <= d_seguridad).

    Looks at front, back, left, right, up and down, with both the live sensors and the remembered map. Latched with hysteresis: once engaged it holds until
    d > d_seguridad + hysteresis, which is the distance ActionHoverEmergencia backs off to (otherwise it
    would flicker at the threshold).
    """

    def __init__(self, name, bb, params, logger=None):
        super().__init__(name, bb, params, logger)
        self._engaged = False

    def update(self):
        d = min(direction_distance(self.bb, name) for name in DIRECTION_KEYS)
        threshold = self.p.d_seguridad + (self.p.hysteresis if self._engaged else 0.0)
        self._engaged = d <= threshold
        return Status.SUCCESS if self._engaged else Status.FAILURE


class ConditionSinCamino(_Node):
    """SUCCESS when the local planner reports NO_PATH (boxed in, or stuck in a local minimum)."""

    def update(self):
        return Status.SUCCESS if (self.bb.get('plan_valid') and self.bb.get('plan_status') == STATUS_NO_PATH) \
            else Status.FAILURE


class ConditionMisionIniciada(_Node):
    """SUCCESS when a start was requested and the loaded mission is valid."""

    def update(self):
        ok = self.bb.get('start_requested') and self.bb.get('mission_valid')
        return Status.SUCCESS if ok else Status.FAILURE


class ConditionOffboardPerdido(_Node):
    """SUCCESS (latched) when OFFBOARD was lost while in flight."""

    def update(self):
        if self.bb.get('emergency'):
            return Status.SUCCESS
        if self.bb.get('in_flight') and not self.bb.get('offboard_active'):
            self.bb.set(emergency=True)
            self._warn("Emergency: vehicle exited OFFBOARD mode during flight")
            return Status.SUCCESS
        return Status.FAILURE


# ------------------------------------------------------------------------------------------ actions
class ActionHoverEmergencia(_Node):
    """Move gently away from the close obstacles, whatever their direction, keeping yaw.

    Each direction closer than the clear distance pushes the vehicle the opposite way, proportional to
    how much is missing. The pushes are summed (body frame FLU + up/down), so an obstacle on the left
    moves it right, one above moves it down, and opposite obstacles cancel (boxed in -> it just holds).
    The resulting speed is capped and has a small floor so the release distance is always reached.
    ConditionEmergencia releases once everything is clear and the tree resumes (avoidance/navigation).
    Returns RUNNING.
    """

    def initialise(self):
        pos = self.bb.get('pos_current')
        self._hold_z = pos[2]
        self._warn(f"Emergency back-off at ({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}): "
                   + ', '.join(f"{name}={direction_distance(self.bb, name):.1f}" for name in DIRECTION_KEYS
                               if direction_distance(self.bb, name) < 900.0))

    def _push(self, direction, d_clear):
        d = direction_distance(self.bb, direction)
        return self.p.retreat_kp * (d_clear - d) if d < d_clear else 0.0

    def update(self):
        d_clear = self.p.d_seguridad + self.p.hysteresis + 0.2   # a bit past the release distance
        # Body frame FLU: x forward, y left; vertical positive up
        push_x = self._push('back', d_clear) - self._push('front', d_clear)
        push_y = self._push('right', d_clear) - self._push('left', d_clear)
        push_z = self._push('down', d_clear) - self._push('up', d_clear)

        h_speed = math.hypot(push_x, push_y)
        if h_speed > 1e-2:
            scale = min(max(h_speed, self.p.retreat_vel_min), self.p.retreat_vel_max) / h_speed
            push_x, push_y = push_x * scale, push_y * scale
        else:
            push_x = push_y = 0.0

        h = self.bb.get('heading_current')
        v_n = push_x * math.cos(h) + push_y * math.sin(h)      # left of heading in NED is (sin h, -cos h)
        v_e = push_x * math.sin(h) - push_y * math.cos(h)

        if abs(push_z) > 1e-2:
            v_d = -math.copysign(min(max(abs(push_z), self.p.retreat_vel_min), self.p.retreat_vel_max), push_z)
        else:   # no vertical obstacle: hold the altitude
            z = self.bb.get('pos_current')[2]
            v_d = min(max(self.p.evasion_vz_kp * (self._hold_z - z), -self.p.evasion_vz_max), self.p.evasion_vz_max)

        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[v_n, v_e, v_d], control_heading=False,
                    is_hovering=True, setpoint_enabled=True)
        return Status.RUNNING

    def terminate(self, new_status):
        self.bb.set(is_hovering=False)


class ActionRecuperacionSinCamino(_Node):
    """Recovery when the planner finds no way (Nav2-style round robin): wait, back up, retry.

    Each round hovers ``recovery_wait_time``, then backs up along the heading for ``recovery_backup_time``
    (only while the rear is free) and gives the planner another chance: if it finds a path the condition
    stops holding and the avoidance resumes. After ``recovery_max_attempts`` rounds the mission is aborted:
    it is replaced by "fly home" (still with avoidance) and the normal landing follows; if even that fails,
    it skips straight to the landing. Returns RUNNING.
    """

    WAIT, BACKUP = 'wait', 'backup'

    def __init__(self, name, bb, params, now_fn=time.monotonic, logger=None):
        super().__init__(name, bb, params, logger)
        self._now = now_fn

    def initialise(self):
        now = self._now()
        if now - self.bb.get('recovery_last') > self.p.recovery_reset_time:
            self.bb.set(recovery_attempts=0)
        self._phase, self._t0 = self.WAIT, now
        self._hold_z = self.bb.get('pos_current')[2]
        self._warn(f"No path: recovery round {self.bb.get('recovery_attempts') + 1}/{self.p.recovery_max_attempts} "
                   f"(waiting {self.p.recovery_wait_time}s)")

    def _command(self, v_n, v_e):
        z = self.bb.get('pos_current')[2]
        v_d = min(max(self.p.evasion_vz_kp * (self._hold_z - z), -self.p.evasion_vz_max), self.p.evasion_vz_max)
        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[v_n, v_e, v_d], control_heading=False,
                    is_hovering=True, setpoint_enabled=True)

    def update(self):
        now = self._now()
        self.bb.set(recovery_last=now)
        if self._phase == self.WAIT:
            self._command(0.0, 0.0)
            if now - self._t0 >= self.p.recovery_wait_time:
                self._phase, self._t0 = self.BACKUP, now
                self._info('No path: backing up')
            return Status.RUNNING

        rear_free = direction_distance(self.bb, 'back') > self.p.d_seguridad + self.p.hysteresis
        if rear_free and now - self._t0 < self.p.recovery_backup_time:
            h = self.bb.get('heading_current')
            speed = self.p.retreat_vel_max
            self._command(-speed * math.cos(h), -speed * math.sin(h))
            return Status.RUNNING

        attempts = self.bb.get('recovery_attempts') + 1
        self.bb.set(recovery_attempts=attempts)
        if attempts >= self.p.recovery_max_attempts:
            self._abort()
            attempts = 0
            self.bb.set(recovery_attempts=0)
        self._phase, self._t0 = self.WAIT, now
        return Status.RUNNING

    def _abort(self) -> None:
        mission = self.bb.mission
        if not self.bb.get('aborting'):
            self._warn('No path after all the recoveries: aborting the mission, flying home')
            hx, hy = self.bb.get('home_pos')
            home = Mission(waypoints=[[hx, hy, -self.p.landing_height]], yaw_mode=mission.yaw_mode)
            self.bb.set(aborting=True, mission_backup=mission)
            self.bb.mission = home
        else:
            self._warn('No path to home either: going straight to the landing')
            self.bb.current_index = len(mission)

    def terminate(self, new_status):
        self.bb.set(is_hovering=False)


class ActionEvasionLocal(_Node):
    """Local avoidance. Writes a velocity setpoint and switches the control mode to VELOCIDAD, with the yaw
    towards the direction of travel (``evasion_face_velocity``) so the distance cones see where it is going.

    With a fresh result from the local planner it follows the planned velocity (computed over the
    remembered 3D map). Without it, it falls back to a simple reactive vector: the forward component
    fades from cruise at d_activa to zero at d_seguridad, and the lateral one goes to the freer side.
    The altitude of the current waypoint is held in both cases.
    """

    def initialise(self):
        self._side = 0   # +1 left, -1 right; chosen once per maneuver

    def _reactive_velocity(self):
        d_front = self.bb.get('d_obstaculo_frontal')
        d_activa = self.bb.get('d_umbral_activa')
        d_left = self.bb.get('d_lateral_izq')
        d_right = self.bb.get('d_lateral_der')

        if self._side == 0:
            self._side = 1 if d_left >= d_right else -1
        blocked_sides = d_left <= self.p.d_seguridad and d_right <= self.p.d_seguridad

        span = max(d_activa - self.p.d_seguridad, 1e-3)
        scale = min(max((d_front - self.p.d_seguridad) / span, 0.0), 1.0)
        v_fwd = 0.0 if blocked_sides else self.p.cruise_vel_xy * scale
        v_lat = 0.0 if blocked_sides else self._side * self.p.evasion_vel_lat

        h = self.bb.get('heading_current')
        return (v_fwd * math.cos(h) + v_lat * math.sin(h),    # left of heading in NED is (sin h, -cos h)
                v_fwd * math.sin(h) - v_lat * math.cos(h))

    def update(self):
        if self.bb.get('plan_valid'):
            v_n, v_e = self.bb.get('plan_vel')     # planned around the remembered obstacles
        else:
            v_n, v_e = self._reactive_velocity()
        speed = math.hypot(v_n, v_e)
        if speed > self.p.evasion_vel_max:   # avoiding is slower than flying the mission
            v_n, v_e = v_n * self.p.evasion_vel_max / speed, v_e * self.p.evasion_vel_max / speed

        # Hold the altitude of the current waypoint
        z_target = self.bb.get('pos_target')[2]
        z = self.bb.get('pos_current')[2]
        v_d = min(max(self.p.evasion_vz_kp * (z_target - z), -self.p.evasion_vz_max), self.p.evasion_vz_max)

        mission = self.bb.mission
        pos = self.bb.get('pos_current')
        yaw = mission.heading((pos[0], pos[1])) if self.bb.current_index < len(mission) else math.nan
        control_heading = mission.controls_heading()
        if self.p.evasion_face_velocity:
            # The distance cones only look along the four body axes (+-15 deg): facing the goal while sidestepping
            # leaves the direction of travel in a blind wedge and the obstacle is seen when it is too close.
            control_heading = True
            yaw = math.atan2(v_e, v_n) if math.hypot(v_n, v_e) >= self.p.evasion_yaw_min_speed \
                else self.bb.get('heading_current')
        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[v_n, v_e, v_d], yaw_target=yaw,
                    control_heading=control_heading, is_hovering=False, setpoint_enabled=True)
        return Status.RUNNING


class ActionNavegarWPActual(_Node):
    """Fly to the current waypoint in POSICION mode. SUCCESS once reached and the dwell time elapsed."""

    def __init__(self, name, bb, params, now_fn=time.monotonic, logger=None):
        super().__init__(name, bb, params, logger)
        self._now = now_fn
        self._arrival = None

    def initialise(self):
        self._arrival = None

    def update(self):
        mission = self.bb.mission
        index = self.bb.current_index
        if index >= len(mission):
            return Status.FAILURE
        wp = mission.waypoints[index]
        pos = self.bb.get('pos_current')
        self.bb.set(modo_control=MODO_POSICION, pos_target=wp, vel_xy_limit=self.p.cruise_vel_xy,
                    yaw_target=mission.heading((pos[0], pos[1])), control_heading=mission.controls_heading(),
                    is_hovering=False, setpoint_enabled=True)

        dist = math.dist(pos, wp)
        if dist >= self.p.acceptance_radius:
            self._arrival = None
            return Status.RUNNING
        now = self._now()
        if self._arrival is None:
            self._arrival = now
            self._info(f"Reached waypoint {index + 1}, waiting {self.p.dwell_time}s")
        if now - self._arrival >= self.p.dwell_time:
            self._arrival = None
            return Status.SUCCESS
        return Status.RUNNING


class ActionAvanzarWP(_Node):
    """current_index += 1. Always SUCCESS."""

    def update(self):
        with self.bb.lock:
            self.bb.current_index = self.bb.current_index + 1
        self.bb.set(recovery_attempts=0)
        return Status.SUCCESS


class ActionDespegue(_Node):
    """Engage OFFBOARD, arm and climb to the takeoff height. SUCCESS when reached.

    If the vehicle is already flying (``in_flight``: a previous mission ended in a hover, or it was left hovering)
    and armed, there is no takeoff: it holds where it is and the new mission starts from there. The takeoff would
    send it to (0, 0), first down to 1 m. (A flying vehicle that left OFFBOARD never gets here: the emergency
    branch of the tree has priority over the mission.)
    """

    def __init__(self, name, bb, params, commands, logger=None):
        super().__init__(name, bb, params, logger)
        self._commands = commands
        self._tick = 0

    def initialise(self):
        self._tick = 0
        self._resume = bool(self.bb.get('in_flight') and self.bb.get('armed'))
        self._hold = list(self.bb.get('pos_current'))
        self.bb.set(phase='cycle' if self._resume else 'takeoff')
        if self._resume:
            self._info("Already flying: skipping the takeoff, the mission starts from here")
        elif self.p.home_at_launch:
            # Home is where the vehicle is when it takes off, not the EKF origin: a vehicle launched from a boat that has
            # sailed away would otherwise fly back to where the session started.
            x, y = self.bb.get('pos_current')[:2]
            self.bb.set(home_pos=[x, y])
            self._info(f"Home set to the launch point (N={x:.1f}, E={y:.1f})")

    def _resume_flight(self):
        """Hold the current position; done as soon as OFFBOARD is active."""
        self._tick += 1
        self.bb.set(modo_control=MODO_POSICION, pos_target=self._hold, vel_xy_limit=self.p.cruise_vel_xy,
                    control_heading=False, is_hovering=False, setpoint_enabled=True)
        return Status.SUCCESS if self.bb.get('offboard_active') else Status.RUNNING

    def update(self):
        if self._resume:
            return self._resume_flight()
        t = self._tick
        if t == self.p.engage_tick:
            self._info("Engaging offboard mode and arming the vehicle")
            self._commands.engage_offboard()
        if t == self.p.arm_tick:
            self._commands.arm()
        if t == self.p.arm_tick + 3 and not (self.bb.get('offboard_active') and self.bb.get('armed')):
            self._warn("Vehicle is not in OFFBOARD mode or not armed yet, waiting...")

        if t >= self.p.arm_tick:
            # First a slow 1 m hop (as the FSM did), then the full climb
            height = 1.0 if t <= self.p.arm_tick + 9 else self.p.takeoff_height
            hx, hy = self.bb.get('home_pos')
            self.bb.set(modo_control=MODO_POSICION, pos_target=[hx, hy, -height],
                        vel_xy_limit=1.0, control_heading=False, is_hovering=False, setpoint_enabled=True)
        self._tick += 1

        if t > self.p.arm_tick + 9 and self.bb.get('pos_current')[2] < -self.p.takeoff_height + self.p.takeoff_tolerance:
            self._info("Takeoff completed")
            self.bb.set(in_flight=True, phase='cycle')
            return Status.SUCCESS
        return Status.RUNNING


class ActionAterrizar(_Node):
    """Return above home and command land. SUCCESS when the land command was sent."""

    def __init__(self, name, bb, params, commands, logger=None):
        super().__init__(name, bb, params, logger)
        self._commands = commands

    def update(self):
        x, y, z = self.bb.get('pos_current')
        hx, hy = self.bb.get('home_pos')
        hold_z = -self.p.landing_height
        if (abs(x - hx) > self.p.landing_radius or abs(y - hy) > self.p.landing_radius
                or z > hold_z + self.p.takeoff_tolerance):
            self.bb.set(modo_control=MODO_POSICION, pos_target=[hx, hy, hold_z], vel_xy_limit=self.p.cruise_vel_xy,
                        control_heading=False, is_hovering=False, setpoint_enabled=True)
            return Status.RUNNING
        self._info("Landing...")
        self.bb.set(in_flight=False, setpoint_enabled=False, start_requested=False, phase='idle', manual=False,
                    hold_point=None)
        if self.bb.get('aborting'):   # the mission was replaced by "fly home": give the original one back
            self.bb.mission = self.bb.get('mission_backup')
            self.bb.set(aborting=False, mission_backup=None, recovery_attempts=0)
        self.bb.current_index = 0
        self._commands.land()
        return Status.SUCCESS


class ActionFinMision(_Node):
    """What to do when the waypoints are done, as the mission's ``finish_action`` says.

    HOVER hold the last waypoint until a stop is requested | GO_HOME return home and land (ActionAterrizar) |
    AUTO_LANDING land where it is | GO_TO_FIRST_WAYPOINT fly back to waypoint 0 and hover | CONTINUE_UNTIL_STOP
    (only reached once stopped) hover where it is | VISUAL_LANDING descend centered on the ArUco marker seen by the
    downward camera, falling back to AUTO_LANDING when there is no camera, the marker is never found or stays lost.

    A hover ends with SUCCESS when ``start_requested`` goes false, or when a new mission is loaded (then, as the vehicle
    is flying, the next one starts from here without taking off); the setpoint keeps being streamed, so the vehicle stays
    where it is. The other actions send ``land`` and stop the setpoints.
    """

    ALIGN, SEARCH, DESCEND, CLIMB, GIVE_UP = 'align', 'search', 'descend', 'climb', 'give_up'

    def __init__(self, name, bb, params, commands, now_fn=time.monotonic, logger=None):
        super().__init__(name, bb, params, logger)
        self._commands = commands
        self._now = now_fn
        self._home = ActionAterrizar(f'{name}.home', bb, params, commands, logger)   # the GO_HOME behavior, reused

    def initialise(self):
        mission = self.bb.mission
        self._mission = mission
        self._action = FinishAction(mission.finish_action)
        self._t0 = self._now()
        self._reached = False
        self._phase = self.SEARCH
        self._lost_since = None
        self._ff = (0.0, 0.0)               # (north, east) m/s platform velocity, filtered
        self._retries = 0
        self._gimbal_sent = -math.inf
        if self._action == FinishAction.VISUAL_LANDING:
            if self.bb.get('gimbal_present'):
                self._phase = self.ALIGN                           # first the camera: straight down, facing where we face
            else:
                self._warn("Visual landing: no gimbal reports its attitude, assuming a fixed downward camera")
        pos = self.bb.get('pos_current')
        if self._action in (FinishAction.HOVER, FinishAction.VISUAL_LANDING, FinishAction.AUTO_LANDING):
            self._hold = list(mission.waypoints[-1])
        elif self._action == FinishAction.GO_TO_FIRST_WAYPOINT:
            self._hold = list(mission.waypoints[0])
        else:                                                      # CONTINUE_UNTIL_STOP (stopped): where it is
            self._hold = list(pos)
        self._info(f"Mission finished: {self._action.name}")
        hovers = self._action in (FinishAction.HOVER, FinishAction.GO_TO_FIRST_WAYPOINT, FinishAction.CONTINUE_UNTIL_STOP)
        self.bb.set(phase='finish_hover' if hovers else 'finish_land')
        self._home.initialise()

    def _hold_position(self):
        self.bb.set(modo_control=MODO_POSICION, pos_target=self._hold, vel_xy_limit=self.p.cruise_vel_xy,
                    control_heading=False, is_hovering=False, setpoint_enabled=True)

    def _land_here(self, reason=None):
        if reason:
            self._warn(reason)
        self._info("Landing...")
        self.bb.set(in_flight=False, setpoint_enabled=False, start_requested=False, phase='idle', manual=False,
                    hold_point=None)
        self.bb.current_index = 0
        self._commands.land()
        return Status.SUCCESS

    def update(self):
        action = self._action
        if action == FinishAction.GO_HOME:
            return self._home.update()
        if action == FinishAction.AUTO_LANDING:
            return self._land_here()
        if action == FinishAction.VISUAL_LANDING:
            return self._visual_landing()

        # HOVER, GO_TO_FIRST_WAYPOINT and CONTINUE_UNTIL_STOP (stopped) hold a point until the stop is requested
        if self.bb.mission is not self._mission:
            self._info("A new mission was loaded: leaving the hover to fly it")
            self.bb.set(phase='hover')
            return Status.SUCCESS                  # the tree starts over and (already flying) goes straight to it
        self._hold_position()
        if action == FinishAction.GO_TO_FIRST_WAYPOINT and not self._reached:
            if math.dist(self.bb.get('pos_current'), self._hold) < self.p.acceptance_radius:
                self._reached = True
                self._info("Back at the first waypoint, hovering")
        if not self.bb.get('start_requested'):
            self.bb.current_index = 0
            self.bb.set(phase='hover')
            return Status.SUCCESS
        return Status.RUNNING

    # --- finish action 5 ------------------------------------------------------------------------
    def _visual_landing(self):
        if not self.bb.get('camera_available'):
            return self._land_here("Visual landing needs a downward camera publishing aruco_estimated/detected and "
                                   "there is none: landing at the last waypoint instead")
        now = self._now()
        seen = self.bb.get('marker_seen')
        if self._phase == self.ALIGN:
            return self._align_gimbal(now)
        gimbal = self.bb.get('gimbal_present')
        if gimbal and not self._gimbal_aligned():                  # the vehicle turned (or the gimbal drifted): stop and re-aim
            self._point_gimbal(now)
            self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[0.0, 0.0, 0.0], control_heading=False,
                        is_hovering=False, setpoint_enabled=True)
            return Status.RUNNING
        if seen:
            self._update_platform_velocity()
        if self._phase == self.GIVE_UP:
            return self._give_up()
        if self._phase == self.CLIMB:
            return self._climb(now)
        if self._phase == self.SEARCH:
            if self._retries and self.p.visual_platform_ff:        # after a climb the platform has moved on: go with it
                self._hold_velocity(*self._ff_xy())
            else:
                self._hold_position()
            if seen:
                self._info("Marker found, descending over it")
                self._phase = self.DESCEND
            elif now - self._t0 > self.p.visual_search_time:
                return self._marker_gone(
                    f"Visual landing: marker not found in {self.p.visual_search_time:.0f} s, "
                    f"landing at the last waypoint instead", f"marker not found in {self.p.visual_search_time:.0f} s")
            return Status.RUNNING

        heading = self.bb.get('heading_current')
        agl = -self.bb.get('pos_current')[2]
        if not seen and self.p.visual_platform_ff and agl <= self.p.visual_blind_height:
            # Close to the deck the marker leaves the field of view. It was centered a moment ago and the platform velocity
            # is known: finish the descent riding along with it, which a NAV_LAND fixed to the ground would not.
            if agl <= self.p.visual_land_height:
                return self._land_here("Visual landing: low enough, the marker left the view; touching down on the platform")
            self._hold_velocity(*self._ff_xy(), self.p.visual_descent_speed)
            return Status.RUNNING
        if not seen:                                               # lost: hover and wait, do not guess
            if self._lost_since is None:
                self._lost_since = now
                self._warn("Visual landing: marker lost, hovering")
            if now - self._lost_since > self.p.visual_lost_timeout:
                return self._marker_gone(
                    f"Visual landing: marker lost for {self.p.visual_lost_timeout:.0f} s, landing here",
                    f"marker lost for {self.p.visual_lost_timeout:.0f} s")
            self._hold_velocity(*self._ff_xy())                    # 0 unless visual_platform_ff: then keep pace with the platform
            return Status.RUNNING
        self._lost_since = None

        err_forward, err_right = self.bb.get('marker_err')
        cmd = VL.descent_command(
            err_forward, err_right, self.bb.get('marker_yaw_err'), heading, -self.bb.get('pos_current')[2],
            VL.VisualLandingParams(
                descent_speed=self.p.visual_descent_speed, xy_kp=self.p.visual_xy_kp,
                max_xy_speed=self.p.visual_max_xy_speed, centered_tolerance=self.p.visual_centered_tolerance,
                land_height=self.p.visual_land_height, yaw_kp=self.p.visual_yaw_kp,
                max_yaw_lead=self.p.visual_max_yaw_lead),
            platform_vel=self._ff_xy())
        if cmd.land_now:
            return self._land_here("Visual landing: centered and low enough")
        # With a gimbal the yaw is NOT led by the marker: turning the vehicle would break the alignment of the camera
        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=list(cmd.vel_ned), yaw_target=cmd.yaw,
                    control_heading=not gimbal, is_hovering=False, setpoint_enabled=True)
        return Status.RUNNING

    # --- a moving platform: velocity feedforward and what to do when the marker is gone ---------
    def _ff_xy(self):
        """(north, east) m/s the vehicle should keep on top of the platform's own motion (0 unless visual_platform_ff)."""
        return self._ff if self.p.visual_platform_ff else (0.0, 0.0)

    def _update_platform_velocity(self):
        """Platform ground velocity = vehicle velocity + marker velocity relative to the camera, low-passed and clamped."""
        if not self.p.visual_platform_ff:
            return
        rel = self.bb.get('marker_vel_cam')
        vel = self.bb.get('vel_current')
        vn, ve = VL.platform_velocity_ned(rel[0], rel[1], vel[0], vel[1], self.bb.get('heading_current'))
        speed = math.hypot(vn, ve)
        if speed > self.p.visual_ff_max_speed:
            vn, ve = vn * self.p.visual_ff_max_speed / speed, ve * self.p.visual_ff_max_speed / speed
        a = self.p.visual_ff_alpha
        self._ff = ((1.0 - a) * self._ff[0] + a * vn, (1.0 - a) * self._ff[1] + a * ve)

    def _hold_velocity(self, v_north, v_east, v_down=0.0):
        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[v_north, v_east, v_down], control_heading=False,
                    is_hovering=False, setpoint_enabled=True)

    def _marker_gone(self, land_reason, why):
        """The marker was not found, or stayed lost. Default: land here. 'retry': climb and look again; once the retries are
        used up it hovers instead of landing, because a platform that is not under the vehicle may be open water."""
        if self.p.visual_lost_action != 'retry':
            return self._land_here(land_reason)
        if self._retries >= self.p.visual_retry_max:
            self._warn(f"Visual landing: {why}; {self._retries} retries used, hovering instead of landing blind "
                       f"(stop the mission to take over)")
            self._phase = self.GIVE_UP
            return Status.RUNNING
        self._retries += 1
        self._lost_since = None
        self._warn(f"Visual landing: {why}; climbing to {self.p.visual_retry_height:.0f} m to look again "
                   f"({self._retries}/{self.p.visual_retry_max})")
        self._phase = self.CLIMB
        return Status.RUNNING

    def _climb(self, now):
        if -self.bb.get('pos_current')[2] >= self.p.visual_retry_height - 0.3:
            self._info("Visual landing: back at the search height, looking for the marker")
            self._hold = list(self.bb.get('pos_current'))          # search from here, not from the last waypoint
            self._phase, self._t0 = self.SEARCH, now
            return Status.RUNNING
        self._hold_velocity(*self._ff_xy(), -self.p.visual_retry_climb_speed)
        return Status.RUNNING

    def _give_up(self):
        if not self.bb.get('start_requested'):                     # the operator stopped the mission: same end as a hover
            self.bb.current_index = 0
            self.bb.set(phase='hover')
            return Status.SUCCESS
        self._hold_velocity(*self._ff_xy())
        return Status.RUNNING

    # --- the gimbal of the visual landing -------------------------------------------------------
    def _gimbal_params(self):
        return GB.GimbalParams(pitch_tol_deg=self.p.gimbal_pitch_tol_deg, yaw_tol_deg=self.p.gimbal_yaw_tol_deg,
                               moving_rate=self.p.gimbal_moving_rate, yaw_flags=int(self.p.gimbal_yaw_flags))

    def _gimbal_aligned(self) -> bool:
        return GB.aligned_down(math.radians(self.bb.get('gimbal_pitch')), self.bb.get('gimbal_yaw'),
                               self.bb.get('heading_current'), self._gimbal_params())

    def _point_gimbal(self, now, configure=False) -> None:
        """Point it straight down at the heading the vehicle has now (rate limited; the first time it takes the control)."""
        if now - self._gimbal_sent < self.p.gimbal_resend_period:
            return
        self._gimbal_sent = now
        if configure:
            self._commands.gimbal_configure()
        flags = int(self.p.gimbal_yaw_flags)
        self._commands.gimbal_point(GB.DOWN_PITCH_DEG,
                                    GB.command_yaw_deg(math.degrees(self.bb.get('heading_current')), flags), flags)

    def _align_gimbal(self, now):
        """Hover over the last waypoint until the gimbal looks down, faces the heading and has stopped moving."""
        self._hold_position()
        if not self.bb.get('gimbal_present'):
            self._warn("Visual landing: the gimbal stopped reporting, landing at the last waypoint instead")
            return self._land_here()
        if self._gimbal_aligned() and not self.bb.get('gimbal_moving'):
            self._info("Gimbal pointing down and aligned with the heading")
            self._phase, self._t0 = self.SEARCH, now
            return Status.RUNNING
        if now - self._t0 > self.p.gimbal_align_timeout:
            return self._land_here(f"Visual landing: the gimbal did not point down in {self.p.gimbal_align_timeout:.0f} s "
                                   f"(pitch {self.bb.get('gimbal_pitch'):.0f} deg), landing at the last waypoint instead")
        self._point_gimbal(now, configure=True)       # (re)take the control and re-aim until it gets there
        return Status.RUNNING


# ------------------------------------------------------------------------- GCS commands (manual branch)
class ConditionModoManual(_Node):
    """SUCCESS while a GCS command holds the vehicle (paused) or moves it (see manual_commands.py)."""

    def update(self):
        return Status.SUCCESS if self.bb.get('manual') else Status.FAILURE


class ConditionMovimientoActivo(_Node):
    """SUCCESS while a relative move is in progress."""

    def update(self):
        return Status.SUCCESS if self.bb.get('move_active') else Status.FAILURE


class ActionMantenerPosicion(_Node):
    """Hold ``hold_point`` (the position where the pause / the move ended; captured on the first tick if unset)."""

    def update(self):
        point = self.bb.get('hold_point')
        if point is None:
            point = list(self.bb.get('pos_current'))
            self.bb.set(hold_point=point)
        self.bb.set(modo_control=MODO_POSICION, pos_target=point, vel_xy_limit=self.p.cruise_vel_xy,
                    control_heading=False, is_hovering=False, setpoint_enabled=True)
        return Status.RUNNING


class ActionAbortarMovimiento(_Node):
    """An obstacle is inside the emergency zone: give up the move (FAILED, obstacle) and hold wherever the back-off ends."""

    def update(self):
        if self.bb.get('move_active'):
            self._warn("Relative move aborted: an obstacle is too close")
            finish_move(self.bb, RESULT_FAILED, REASON_OBSTACLE)
        self.bb.set(hold_point=None)                       # re-captured after the back-off, not the point we were at
        return Status.SUCCESS


class ActionMoverRelativo(_Node):
    """Fly to ``move_target`` (a GCS relative move, already limited to what is safe). SUCCESS when it ends."""

    def __init__(self, name, bb, params, now_fn=time.monotonic, logger=None):
        super().__init__(name, bb, params, logger)
        self._now = now_fn

    def initialise(self):
        self._t0 = self._now()

    def update(self):
        target = self.bb.get('move_target')
        speed = self.bb.get('move_speed')
        total = max(self.bb.get('move_total'), 1e-6)
        dist = math.dist(self.bb.get('pos_current'), target)
        self.bb.set(modo_control=MODO_POSICION, pos_target=target, vel_xy_limit=speed, control_heading=False,
                    is_hovering=False, setpoint_enabled=True,
                    move_progress=100.0 * max(0.0, min(1.0, 1.0 - dist / total)))
        if dist < self.p.acceptance_radius:
            self._info("Relative move done")
            finish_move(self.bb, RESULT_ACCEPTED, progress=100, hold=target)
            return Status.SUCCESS
        if self._now() - self._t0 > 2.0 * total / max(speed, 0.1) + self.p.move_timeout_slack:
            self._warn("Relative move timed out")
            finish_move(self.bb, RESULT_FAILED, REASON_TIMEOUT)
            return Status.SUCCESS
        return Status.RUNNING


class ActionRetornoEmergencia(_Node):
    """OFFBOARD was lost: keep commanding the home hold point (like the FSM EMERGENCY state)."""

    def update(self):
        hx, hy = self.bb.get('home_pos')
        self.bb.set(modo_control=MODO_POSICION, pos_target=[hx, hy, -self.p.landing_height],
                    vel_xy_limit=self.p.cruise_vel_xy, control_heading=False, is_hovering=False,
                    setpoint_enabled=True)
        return Status.RUNNING
