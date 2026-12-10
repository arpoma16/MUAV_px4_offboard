"""Shared blackboard of the behavior-tree mission.

Single thread-safe state container between the three layers:
  * the behavior tree (reads sensors/vehicle state, writes targets and the control mode),
  * the PX4 offboard bridge (streams the heartbeat and the active setpoint read from here),
  * the ROS callbacks (write vehicle state, perception metrics and mission requests).

Pure python (no ROS). Names follow the spec (Spanish); everything is NED unless noted.
"""

import math
import threading

import py_trees

from muav_px4_offboard.core.mission import Mission

MODO_POSICION = 'POSICION'
MODO_VELOCIDAD = 'VELOCIDAD'


class MissionBlackboard:
    """Thread-safe key/value store plus the mission (waypoints and progress)."""

    def __init__(self, mission: Mission = None):
        self.lock = threading.RLock()
        self._events = []
        self._mission = mission if mission is not None else Mission.default()
        self._data = {
            # --- control output (what the bridge streams) ---
            'modo_control': MODO_POSICION,          # 'POSICION' | 'VELOCIDAD'
            'pos_target': [0.0, 0.0, -2.0],         # [N, E, D] position setpoint
            'vel_target': [0.0, 0.0, 0.0],          # [Vn, Ve, Vd] velocity setpoint
            'yaw_target': math.nan,                 # rad from north, NaN = keep
            'control_heading': True,                # follow yaw_target while in POSICION
            'vel_xy_limit': 5.0,                    # horizontal speed cap in POSICION (m/s)
            'setpoint_enabled': False,              # False: stream only the heartbeat
            'is_hovering': False,                   # emergency brake indicator
            # --- perception (written by the perception node) ---
            'd_obstaculo_frontal': 999.0,           # closest valid frontal obstacle (m)
            'd_umbral_activa': 3.0,                 # dynamic activation distance (m)
            'd_lateral_izq': 999.0,                 # closest obstacle on the left (m)
            'd_lateral_der': 999.0,                 # closest obstacle on the right (m)
            'd_trasero': 999.0,                     # closest obstacle behind (m)
            'd_arriba': 999.0,                      # closest obstacle above (m)
            'd_abajo': 999.0,                       # closest obstacle below, ground removed (m)
            # --- local 3D obstacle memory (perception node): closest remembered obstacle per direction ---
            'd_mapa_frontal': 999.0,
            'd_mapa_trasero': 999.0,
            'd_mapa_izq': 999.0,
            'd_mapa_der': 999.0,
            'd_mapa_arriba': 999.0,
            'd_mapa_abajo': 999.0,
            'robot_speed': 0.0,                     # scalar speed (m/s)
            # --- vehicle state (written by PX4 callbacks) ---
            'pos_current': [0.0, 0.0, 0.0],
            'home_pos': [0.0, 0.0],                 # [N, E] of home: the EKF origin, or the launch point with home_at_launch
            'vel_current': [0.0, 0.0],              # [Vn, Ve] horizontal velocity (m/s)
            'heading_current': 0.0,
            'offboard_active': False,               # nav_state == OFFBOARD
            'armed': False,
            # --- local planner (local_planner_node): 0 none, 1 free, 2 avoid, 3 no path ---
            'plan_valid': False,                    # a fresh avoid_cmd arrived (set by the engine each tick)
            'plan_status': 0,
            'plan_vel': [0.0, 0.0],                 # [Vn, Ve] recommended while avoiding
            'plan_clearance': 999.0,
            'plan_blocked': False,
            # --- GCS commands: pause / resume / relative move (see bt/manual_commands.py) ---
            'phase': 'idle',                        # idle | takeoff | cycle | finish_hover | finish_land | hover
            'manual': False,                        # paused or moved by a command: the manual branch holds/moves the vehicle
            'hold_point': None,                     # [n, e, d] the manual branch holds; None = capture the current position
            'move_active': False,
            'move_target': [0.0, 0.0, 0.0],         # [n, e, d] of the relative move in progress
            'move_speed': 0.0,                      # m/s
            'move_total': 0.0,                      # m, length of the (limited) move
            'move_progress': 0.0,                   # 0-100
            'perception_fresh': False,              # obstacle metrics arrive: the path of a move can be checked
            # --- visual landing (finish_action VISUAL_LANDING): the ArUco marker seen by the downward camera ---
            'camera_available': False,              # somebody publishes aruco_estimated/detected
            'marker_seen': False,                   # detected and its pose is fresh
            'marker_err': [0.0, 0.0],               # [forward, right] error of the marker in the body frame (m)
            'marker_yaw_err': 0.0,                  # vehicle-to-marker heading error (rad)
            'marker_vel_cam': [0.0, 0.0, 0.0],      # velocity of the marker relative to the camera, optical frame (m/s)
            # --- gimbal (gimbal_device_attitude_status; angles in the WORLD frame, see core/gimbal.py) ---
            'gimbal_present': False,                # the gimbal reported its attitude recently
            'gimbal_pitch': 0.0,                    # deg, against the horizon (-90 = straight down)
            'gimbal_yaw': 0.0,                      # rad, from north
            'gimbal_moving': False,                 # angular speed over gimbal_moving_rate
            # --- recovery when there is no path ---
            'recovery_attempts': 0,
            'recovery_last': -1e9,                  # now_fn time of the last no-path recovery step
            'aborting': False,                      # the mission was replaced by "fly home" after failed recoveries
            'mission_backup': None,                 # the original mission while aborting
            # --- mission flow ---
            'start_requested': False,
            'mission_valid': True,                  # False after a rejected load until a valid one arrives
            'in_flight': False,                     # between takeoff completed and landing
            'emergency': False,                     # latched when OFFBOARD is lost in flight
            'last_tick': 0.0,                       # wall time of the last behavior-tree tick
        }

    # --- events for the GCS (acks of the commands whose result comes later) -----------------------
    def push_event(self, event: dict) -> None:
        with self.lock:
            self._events.append(dict(event))

    def pop_events(self) -> list:
        with self.lock:
            events, self._events = self._events, []
            return events

    # --- generic access -------------------------------------------------------------------------
    def get(self, key):
        with self.lock:
            value = self._data[key]
            return list(value) if isinstance(value, list) else value

    def set(self, **kwargs) -> None:
        with self.lock:
            for key, value in kwargs.items():
                if key not in self._data:
                    raise KeyError(f'unknown blackboard field: {key}')
                self._data[key] = list(value) if isinstance(value, (list, tuple)) else value

    def snapshot(self) -> dict:
        with self.lock:
            snap = {k: (list(v) if isinstance(v, list) else v) for k, v in self._data.items()}
            snap['waypoints'] = [list(w) for w in self._mission.waypoints]
            snap['current_index'] = self._mission.index
            return snap

    # --- mission ----------------------------------------------------------------------------------
    @property
    def mission(self) -> Mission:
        with self.lock:
            return self._mission

    @mission.setter
    def mission(self, value: Mission) -> None:
        with self.lock:
            self._mission = value

    @property
    def waypoints(self) -> list:
        with self.lock:
            return [list(w) for w in self._mission.waypoints]

    @property
    def current_index(self) -> int:
        with self.lock:
            return self._mission.index

    @current_index.setter
    def current_index(self, value: int) -> None:
        with self.lock:
            self._mission.index = int(value)


# --- py_trees view (for py_trees_ros_viewer) ------------------------------------------------------
# The viewer only lists the variables registered by the blackboard clients of the behaviours on the
# visited path, and reads their values from the global py_trees blackboard. MissionBlackboard stays the
# source of truth; these two helpers just expose it.

class TrackedBlackboard:
    """Proxy of MissionBlackboard that registers every key a behaviour touches in its py_trees client."""

    _MISSION_KEYS = {'mission': ('waypoints', 'current_index'), 'waypoints': ('waypoints',),
                     'current_index': ('current_index',)}

    def __init__(self, bb: MissionBlackboard, client) -> None:
        object.__setattr__(self, '_bb', bb)
        object.__setattr__(self, '_client', client)
        object.__setattr__(self, '_seen', set())

    def _track(self, key: str, access) -> None:
        if (key, access) not in self._seen:
            self._seen.add((key, access))
            self._client.register_key(key=key, access=access)

    def get(self, key):
        self._track(key, py_trees.common.Access.READ)
        return self._bb.get(key)

    def set(self, **kwargs) -> None:
        for key in kwargs:
            self._track(key, py_trees.common.Access.WRITE)
        self._bb.set(**kwargs)

    def __getattr__(self, name):
        for key in self._MISSION_KEYS.get(name, ()):
            self._track(key, py_trees.common.Access.READ)
        return getattr(self._bb, name)

    def __setattr__(self, name, value) -> None:
        for key in self._MISSION_KEYS.get(name, ()):
            self._track(key, py_trees.common.Access.WRITE)
        setattr(self._bb, name, value)


class BlackboardMirror:
    """Copies MissionBlackboard into the global py_trees blackboard. Call sync() once per tick."""

    def __init__(self, bb: MissionBlackboard, name: str = 'MissionBlackboard') -> None:
        self._bb = bb
        self._client = py_trees.blackboard.Client(name=name)
        for key in bb.snapshot():
            self._client.register_key(key=key, access=py_trees.common.Access.WRITE)
        self.sync()

    def sync(self) -> None:
        for key, value in self._bb.snapshot().items():
            self._client.set(key, value)
