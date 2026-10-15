"""Shared blackboard of the behavior-tree mission.

Single thread-safe state container between the three layers:
  * the behavior tree (reads sensors/vehicle state, writes targets and the control mode),
  * the PX4 offboard bridge (streams the heartbeat and the active setpoint read from here),
  * the ROS callbacks (write vehicle state, perception metrics and mission requests).

Pure python (no ROS). Names follow the spec (Spanish); everything is NED unless noted.
"""

import math
import threading

from muav_px4_offboard.core.mission import Mission

MODO_POSICION = 'POSICION'
MODO_VELOCIDAD = 'VELOCIDAD'


class MissionBlackboard:
    """Thread-safe key/value store plus the mission (waypoints and progress)."""

    def __init__(self, mission: Mission = None):
        self.lock = threading.RLock()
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
