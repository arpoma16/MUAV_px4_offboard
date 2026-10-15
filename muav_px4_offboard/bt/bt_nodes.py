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

from muav_px4_offboard.bt.blackboard import MODO_POSICION, MODO_VELOCIDAD
from muav_px4_offboard.core.local_planner import STATUS_AVOID, STATUS_NO_PATH
from muav_px4_offboard.core.mission import Mission


@dataclass
class BTParams:
    acceptance_radius: float = 0.5   # m, waypoint reached
    dwell_time: float = 1.0          # s to wait at each waypoint (same as the FSM)
    d_seguridad: float = 1.5         # m, critical proximity -> hover
    hysteresis: float = 1.0          # m, extra distance before leaving the avoidance
    cruise_vel_xy: float = 5.0       # m/s, horizontal speed cap while navigating
    evasion_vel_lat: float = 1.5     # m/s, lateral speed while avoiding (reactive fallback)
    evasion_vel_max: float = 2.5     # m/s, horizontal speed cap while avoiding (below the cruise speed)
    evasion_vz_kp: float = 0.8       # 1/s, altitude hold gain while avoiding
    evasion_vz_max: float = 1.0      # m/s
    retreat_vel_max: float = 0.6     # m/s, top speed of the emergency back-off
    retreat_vel_min: float = 0.15    # m/s, floor so the back-off always clears the release distance
    retreat_kp: float = 0.5          # 1/s, back-off speed per metre still missing to the release distance
    recovery_wait_time: float = 3.0      # s hovering before backing up when there is no path
    recovery_backup_time: float = 2.0    # s backing up along the heading
    recovery_max_attempts: int = 3       # wait+backup rounds before aborting the mission (fly home)
    recovery_reset_time: float = 30.0    # s without needing a recovery before the attempts are forgotten
    takeoff_height: float = 10.0     # m AGL
    takeoff_tolerance: float = 0.5   # m
    landing_height: float = 5.0      # m AGL, hold point above home before commanding land
    landing_radius: float = 0.5      # m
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
        self.bb = bb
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
    """SUCCESS if current_index < len(waypoints), updating pos_target to that waypoint."""

    def update(self):
        with self.bb.lock:
            waypoints = self.bb.waypoints
            index = self.bb.current_index
            if index >= len(waypoints):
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
            home = Mission(waypoints=[[0.0, 0.0, -self.p.landing_height]], yaw_mode=mission.yaw_mode)
            self.bb.set(aborting=True, mission_backup=mission)
            self.bb.mission = home
        else:
            self._warn('No path to home either: going straight to the landing')
            self.bb.current_index = len(mission)

    def terminate(self, new_status):
        self.bb.set(is_hovering=False)


class ActionEvasionLocal(_Node):
    """Local avoidance. Writes a velocity setpoint and switches the control mode to VELOCIDAD.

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
        self.bb.set(modo_control=MODO_VELOCIDAD, vel_target=[v_n, v_e, v_d],
                    yaw_target=mission.heading((pos[0], pos[1])) if self.bb.current_index < len(mission) else math.nan,
                    control_heading=mission.controls_heading(), is_hovering=False, setpoint_enabled=True)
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
    """Engage OFFBOARD, arm and climb to the takeoff height. SUCCESS when reached."""

    def __init__(self, name, bb, params, commands, logger=None):
        super().__init__(name, bb, params, logger)
        self._commands = commands
        self._tick = 0

    def initialise(self):
        self._tick = 0

    def update(self):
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
            self.bb.set(modo_control=MODO_POSICION, pos_target=[0.0, 0.0, -height],
                        vel_xy_limit=1.0, control_heading=False, is_hovering=False, setpoint_enabled=True)
        self._tick += 1

        if t > self.p.arm_tick + 9 and self.bb.get('pos_current')[2] < -self.p.takeoff_height + self.p.takeoff_tolerance:
            self._info("Takeoff completed")
            self.bb.set(in_flight=True)
            return Status.SUCCESS
        return Status.RUNNING


class ActionAterrizar(_Node):
    """Return above home and command land. SUCCESS when the land command was sent."""

    def __init__(self, name, bb, params, commands, logger=None):
        super().__init__(name, bb, params, logger)
        self._commands = commands

    def update(self):
        x, y, z = self.bb.get('pos_current')
        hold_z = -self.p.landing_height
        if abs(x) > self.p.landing_radius or abs(y) > self.p.landing_radius or z > hold_z + self.p.takeoff_tolerance:
            self.bb.set(modo_control=MODO_POSICION, pos_target=[0.0, 0.0, hold_z], vel_xy_limit=self.p.cruise_vel_xy,
                        control_heading=False, is_hovering=False, setpoint_enabled=True)
            return Status.RUNNING
        self._info("Landing...")
        self.bb.set(in_flight=False, setpoint_enabled=False, start_requested=False)
        if self.bb.get('aborting'):   # the mission was replaced by "fly home": give the original one back
            self.bb.mission = self.bb.get('mission_backup')
            self.bb.set(aborting=False, mission_backup=None, recovery_attempts=0)
        self.bb.current_index = 0
        self._commands.land()
        return Status.SUCCESS


class ActionRetornoEmergencia(_Node):
    """OFFBOARD was lost: keep commanding the home hold point (like the FSM EMERGENCY state)."""

    def update(self):
        self.bb.set(modo_control=MODO_POSICION, pos_target=[0.0, 0.0, -self.p.landing_height],
                    vel_xy_limit=self.p.cruise_vel_xy, control_heading=False, is_hovering=False,
                    setpoint_enabled=True)
        return Status.RUNNING
