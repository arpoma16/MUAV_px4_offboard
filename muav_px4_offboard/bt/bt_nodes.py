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


@dataclass
class BTParams:
    acceptance_radius: float = 0.5   # m, waypoint reached
    dwell_time: float = 1.0          # s to wait at each waypoint (same as the FSM)
    d_seguridad: float = 1.5         # m, critical proximity -> hover
    hysteresis: float = 1.0          # m, extra distance before leaving the avoidance
    cruise_vel_xy: float = 5.0       # m/s, horizontal speed cap while navigating
    evasion_vel_lat: float = 1.5     # m/s, lateral speed while avoiding
    evasion_vz_kp: float = 0.8       # 1/s, altitude hold gain while avoiding
    evasion_vz_max: float = 1.0      # m/s
    takeoff_height: float = 10.0     # m AGL
    takeoff_tolerance: float = 0.5   # m
    landing_height: float = 5.0      # m AGL, hold point above home before commanding land
    landing_radius: float = 0.5      # m
    engage_tick: int = 10            # takeoff tick at which OFFBOARD is requested
    arm_tick: int = 11               # takeoff tick at which the vehicle is armed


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
    """SUCCESS if the frontal obstacle is within the dynamic activation distance.

    Latched with a small hysteresis so the maneuver does not flicker at the threshold, and an obstacle
    farther than the waypoint is not considered to be in the way.
    """

    def __init__(self, name, bb, params, logger=None):
        super().__init__(name, bb, params, logger)
        self._engaged = False

    def update(self):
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
    """SUCCESS when the frontal obstacle is critically close (d <= d_seguridad)."""

    def update(self):
        return Status.SUCCESS if self.bb.get('d_obstaculo_frontal') <= self.p.d_seguridad else Status.FAILURE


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
    """Hold the position where the emergency started. Returns RUNNING."""

    def initialise(self):
        self._hold = self.bb.get('pos_current')
        self._warn(f"Emergency hover at ({self._hold[0]:.1f}, {self._hold[1]:.1f}, {self._hold[2]:.1f})")

    def update(self):
        self.bb.set(modo_control=MODO_POSICION, pos_target=self._hold, vel_xy_limit=self.p.cruise_vel_xy,
                    is_hovering=True, setpoint_enabled=True)
        return Status.RUNNING

    def terminate(self, new_status):
        self.bb.set(is_hovering=False)


class ActionEvasionLocal(_Node):
    """Reactive local avoidance: slow down with the distance and sidestep to the freer side.

    Writes a velocity setpoint and switches the control mode to VELOCIDAD. This is a simple
    reactive vector (not a full DWA/VFH): the forward component fades from cruise at d_activa to zero
    at d_seguridad, and the lateral component goes towards the side with more free space.
    """

    def initialise(self):
        self._side = 0   # +1 left, -1 right; chosen once per maneuver

    def update(self):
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
        v_n = v_fwd * math.cos(h) + v_lat * math.sin(h)    # left of heading in NED is (sin h, -cos h)
        v_e = v_fwd * math.sin(h) - v_lat * math.cos(h)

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
