import math

import pytest

from muav_px4_offboard.bt.blackboard import MODO_POSICION, MODO_VELOCIDAD, MissionBlackboard
from muav_px4_offboard.bt.bt_nodes import BTParams
from muav_px4_offboard.bt import commands as C
from muav_px4_offboard.bt.bt_tree import build_mission_tree
from muav_px4_offboard.bt.manual_commands import ManualCommands
from muav_px4_offboard.core.mission import FinishAction, Mission


class FakeCommands:
    def __init__(self):
        self.calls = []

    def engage_offboard(self):
        self.calls.append('engage')

    def arm(self):
        self.calls.append('arm')

    def land(self):
        self.calls.append('land')

    gimbal = None                                                       # (kind, ...) of each gimbal command

    def gimbal_configure(self):
        self.gimbal = (self.gimbal or []) + [('configure',)]

    def gimbal_point(self, pitch_deg, yaw_deg, flags):
        self.gimbal = (self.gimbal or []) + [('point', pitch_deg, yaw_deg, flags)]


class Rig:
    """Behavior tree + blackboard + fake PX4 commands + controllable clock."""

    def __init__(self, waypoints=None, finish_action=None, **params):
        extra = {} if finish_action is None else {'finish_action': finish_action}
        self.bb = MissionBlackboard(Mission(waypoints=waypoints or [[10.0, 0.0, -10.0], [10.0, 10.0, -10.0]], **extra))
        self.cmd = FakeCommands()
        self.t = 0.0
        self.params = BTParams(**params)
        self.tree = build_mission_tree(self.bb, self.cmd, self.params, now_fn=lambda: self.t)
        self.manual = ManualCommands(self.bb, self.params)          # the GCS commands: pause / resume / move
        self.bb.set(offboard_active=True, armed=True, perception_fresh=True)

    def tick(self, n=1, dt=0.1):
        for _ in range(n):
            self.t += dt
            self.tree.tick()

    def teleport(self, pos):
        self.bb.set(pos_current=pos)

    def take_off(self):
        self.bb.set(start_requested=True)
        self.tick(25)
        self.teleport([0.0, 0.0, -10.0])
        self.tick(2)


def test_idle_streams_no_setpoint():
    rig = Rig()
    rig.tick(5)
    assert rig.bb.get('setpoint_enabled') is False
    assert rig.cmd.calls == []


def test_start_requires_a_valid_mission():
    rig = Rig()
    rig.bb.set(start_requested=True, mission_valid=False)
    rig.tick(30)
    assert rig.cmd.calls == []


def test_takeoff_engages_offboard_then_arms_then_climbs():
    rig = Rig()
    rig.bb.set(start_requested=True)
    rig.tick(25)
    assert rig.cmd.calls == ['engage', 'arm']
    assert rig.bb.get('pos_target')[2] == -10.0
    assert rig.bb.get('setpoint_enabled') is True
    assert rig.bb.get('in_flight') is False

    rig.teleport([0.0, 0.0, -10.0])
    rig.tick(2)
    assert rig.bb.get('in_flight') is True


def test_waypoint_cycle_advances_after_the_dwell_time_and_lands_at_the_end():
    rig = Rig(dwell_time=1.0)
    rig.take_off()
    assert rig.bb.get('modo_control') == MODO_POSICION
    assert rig.bb.get('pos_target') == [10.0, 0.0, -10.0]
    assert rig.bb.current_index == 0

    rig.teleport([10.0, 0.0, -10.0])
    rig.tick(5)           # inside the dwell time: still on waypoint 1
    assert rig.bb.current_index == 0
    rig.tick(10)          # dwell elapsed
    assert rig.bb.current_index == 1
    assert rig.bb.get('pos_target') == [10.0, 10.0, -10.0]

    rig.teleport([10.0, 10.0, -10.0])
    rig.tick(15)          # last waypoint reached -> cycle ends -> return home
    assert rig.bb.current_index == 2
    assert rig.bb.get('pos_target') == [0.0, 0.0, -5.0]
    assert 'land' not in rig.cmd.calls

    rig.teleport([0.0, 0.0, -5.0])
    rig.tick(2)
    assert rig.cmd.calls[-1] == 'land'
    assert rig.bb.get('in_flight') is False
    assert rig.bb.get('start_requested') is False
    assert rig.bb.current_index == 0


def test_obstacle_inside_activation_distance_switches_to_velocity_mode():
    rig = Rig()
    rig.take_off()
    rig.bb.set(d_obstaculo_frontal=4.0, d_umbral_activa=6.0, d_lateral_izq=8.0, d_lateral_der=3.0,
               heading_current=0.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD
    vn, ve, vd = rig.bb.get('vel_target')
    assert 0.0 < vn < 5.0                     # slowed down, still moving forward
    assert ve < 0.0                           # left is freer; left of north is west (-east)
    assert math.hypot(vn, ve) <= 2.5 + 1e-9   # avoiding is slower than the 5 m/s cruise
    assert vd == pytest.approx(0.0)


def test_forward_speed_fades_to_zero_as_the_obstacle_gets_close():
    rig = Rig()
    rig.take_off()
    rig.bb.set(d_umbral_activa=6.0, d_lateral_izq=8.0, d_lateral_der=8.0, heading_current=0.0)
    speeds = []
    for d in (6.0, 4.5, 3.0, 2.0):
        rig.bb.set(d_obstaculo_frontal=d)
        rig.tick(1)
        speeds.append(rig.bb.get('vel_target')[0])
    assert speeds == sorted(speeds, reverse=True) and speeds[0] > speeds[-1] > 0.0


def test_critical_proximity_backs_away_smoothly_along_the_heading():
    rig = Rig()
    rig.take_off()
    rig.teleport([3.0, 0.0, -10.0])
    rig.bb.set(d_obstaculo_frontal=1.0, d_umbral_activa=6.0, heading_current=0.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD
    assert rig.bb.get('is_hovering') is True
    vn, ve, vd = rig.bb.get('vel_target')
    assert -0.6 <= vn < 0.0                   # backwards (heading north), capped
    assert ve == pytest.approx(0.0)
    assert vd == pytest.approx(0.0)           # altitude held
    # the closer to being clear, the gentler the back-off
    rig.bb.set(d_obstaculo_frontal=2.0)
    rig.tick(1)
    assert vn < rig.bb.get('vel_target')[0] < 0.0


def _emergency_velocity(**distances):
    rig = Rig()
    rig.take_off()
    rig.bb.set(d_umbral_activa=1.0, heading_current=0.0, **distances)
    rig.tick(2)
    assert rig.bb.get('is_hovering') is True
    return rig.bb.get('vel_target')


def test_obstacle_behind_pushes_forward():
    vn, ve, vd = _emergency_velocity(d_trasero=1.0)
    assert vn > 0.0 and ve == pytest.approx(0.0) and vd == pytest.approx(0.0)


def test_obstacle_on_the_left_pushes_right():
    vn, ve, vd = _emergency_velocity(d_lateral_izq=1.0)      # heading north: right is east
    assert vn == pytest.approx(0.0) and ve > 0.0


def test_obstacle_on_the_right_pushes_left():
    vn, ve, vd = _emergency_velocity(d_lateral_der=1.0)
    assert vn == pytest.approx(0.0) and ve < 0.0


def test_corner_obstacles_combine():
    vn, ve, _ = _emergency_velocity(d_obstaculo_frontal=1.0, d_lateral_izq=1.0)
    assert vn < 0.0 and ve > 0.0
    assert math.hypot(vn, ve) <= 0.6 + 1e-9


def test_obstacle_above_pushes_down_and_below_pushes_up():
    assert _emergency_velocity(d_arriba=1.0)[2] > 0.0        # NED: positive is down
    assert _emergency_velocity(d_abajo=1.0)[2] < 0.0


def test_boxed_in_holds_still():
    vn, ve, _ = _emergency_velocity(d_obstaculo_frontal=1.0, d_trasero=1.0, d_lateral_izq=1.0, d_lateral_der=1.0)
    assert vn == pytest.approx(0.0) and ve == pytest.approx(0.0)


def test_emergency_releases_only_after_backing_past_the_hysteresis_distance():
    rig = Rig(hysteresis=1.0)
    rig.take_off()
    rig.bb.set(d_umbral_activa=1.0, d_lateral_izq=8.0, d_lateral_der=8.0)   # no avoidance zone
    rig.bb.set(d_obstaculo_frontal=1.0)
    rig.tick(1)
    assert rig.bb.get('is_hovering') is True
    rig.bb.set(d_obstaculo_frontal=2.0)       # above d_seguridad but inside the hysteresis band
    rig.tick(1)
    assert rig.bb.get('is_hovering') is True
    rig.bb.set(d_obstaculo_frontal=2.6)       # past d_seguridad + hysteresis
    rig.tick(1)
    assert rig.bb.get('is_hovering') is False


def test_obstacle_behind_the_waypoint_is_ignored():
    rig = Rig()
    rig.take_off()
    rig.teleport([6.0, 0.0, -10.0])           # waypoint is 4 m ahead
    rig.bb.set(d_obstaculo_frontal=5.0, d_umbral_activa=6.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_POSICION


def test_avoidance_releases_with_hysteresis():
    rig = Rig(hysteresis=1.0)
    rig.take_off()
    rig.bb.set(d_obstaculo_frontal=5.0, d_umbral_activa=6.0, d_lateral_izq=8.0, d_lateral_der=8.0)
    rig.tick(1)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD
    rig.bb.set(d_obstaculo_frontal=6.5)       # above d_activa but inside the hysteresis band
    rig.tick(1)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD
    rig.bb.set(d_obstaculo_frontal=7.5)       # released
    rig.tick(1)
    assert rig.bb.get('modo_control') == MODO_POSICION


def test_losing_offboard_in_flight_latches_the_emergency_return():
    rig = Rig()
    rig.take_off()
    rig.bb.set(offboard_active=False)
    rig.tick(2)
    assert rig.bb.get('emergency') is True
    assert rig.bb.get('pos_target') == [0.0, 0.0, -5.0]
    rig.bb.set(offboard_active=True)          # latched: does not resume the mission by itself
    rig.tick(2)
    assert rig.bb.get('pos_target') == [0.0, 0.0, -5.0]


def test_blackboard_rejects_unknown_fields_and_copies_lists():
    bb = MissionBlackboard()
    with pytest.raises(KeyError):
        bb.set(nope=1)
    target = bb.get('pos_target')
    target[0] = 99.0
    assert bb.get('pos_target')[0] == 0.0
    assert math.isnan(bb.get('yaw_target'))


def test_remembered_obstacle_in_a_blind_spot_triggers_the_emergency_in_that_direction():
    # the live sensors see nothing; only the local map knows there is something behind
    vn, ve, vd = _emergency_velocity(d_mapa_trasero=1.0)
    assert vn > 0.0 and ve == pytest.approx(0.0)


def test_closest_of_sensor_and_map_wins():
    # map says 1.0 m on the left, the live sensor 4.0 m: the map is the closest, pushes right
    vn, ve, vd = _emergency_velocity(d_mapa_izq=1.0, d_lateral_izq=4.0)
    assert ve > 0.0


# --- local planner ------------------------------------------------------------------------------------
STATUS_FREE, STATUS_AVOID, STATUS_NO_PATH = 1, 2, 3


def test_avoidance_follows_the_planner_velocity_and_holds_the_altitude():
    rig = Rig()
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_AVOID, plan_vel=[1.0, 2.0], plan_blocked=True,
               d_obstaculo_frontal=999.0)    # the live sensors see nothing: only the planner knows
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD
    vn, ve, vd = rig.bb.get('vel_target')
    assert (vn, ve) == pytest.approx((1.0, 2.0)) and vd == pytest.approx(0.0)


def test_avoidance_is_slower_than_the_cruise_speed():
    rig = Rig(cruise_vel_xy=5.0, evasion_vel_max=2.5)
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_AVOID, plan_vel=[4.0, 3.0], plan_blocked=True)   # 5 m/s planned
    rig.tick(2)
    vn, ve, _ = rig.bb.get('vel_target')
    assert math.hypot(vn, ve) == pytest.approx(2.5)
    assert (vn / ve) == pytest.approx(4.0 / 3.0)                   # same direction, only slower
    # the reactive fallback is capped too
    rig.bb.set(plan_valid=False, d_obstaculo_frontal=5.5, d_umbral_activa=6.0, d_lateral_izq=8.0,
               d_lateral_der=8.0, heading_current=0.0)
    rig.tick(2)
    assert math.hypot(*rig.bb.get('vel_target')[:2]) <= 2.5 + 1e-9


def test_a_free_planner_overrides_the_reactive_frontal_rule():
    rig = Rig()
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_FREE, d_obstaculo_frontal=4.0, d_umbral_activa=6.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_POSICION           # keeps navigating, no avoidance


def test_without_a_fresh_plan_the_reactive_avoidance_still_works():
    rig = Rig()
    rig.take_off()
    rig.bb.set(plan_valid=False, plan_status=STATUS_FREE, d_obstaculo_frontal=4.0, d_umbral_activa=6.0,
               d_lateral_izq=8.0, d_lateral_der=3.0, heading_current=0.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD


def _no_path_rig(**params):
    rig = Rig(recovery_wait_time=3.0, recovery_backup_time=2.0, recovery_max_attempts=2, **params)
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_NO_PATH, heading_current=0.0)
    return rig


def test_no_path_waits_first_then_backs_up():
    rig = _no_path_rig()
    rig.tick(10)                                                  # 1 s: still waiting
    assert rig.bb.get('vel_target')[:2] == pytest.approx([0.0, 0.0]) and rig.bb.get('is_hovering') is True
    rig.tick(25)                                                  # past the 3 s wait: backing up (heading north)
    assert rig.bb.get('vel_target')[0] < 0.0


def test_no_path_does_not_back_up_into_an_obstacle_behind():
    rig = _no_path_rig()
    rig.bb.set(d_trasero=2.0)      # outside the emergency (1.5 m) but inside the margin the back-up needs (2.5 m)
    rig.tick(35)
    assert rig.bb.get('vel_target')[:2] == pytest.approx([0.0, 0.0])


def test_recovery_ends_as_soon_as_the_planner_finds_a_way():
    rig = _no_path_rig()
    rig.tick(10)
    rig.bb.set(plan_status=STATUS_AVOID, plan_vel=[0.0, 1.5], plan_blocked=True)
    rig.tick(2)
    assert rig.bb.get('is_hovering') is False
    assert rig.bb.get('vel_target')[:2] == pytest.approx([0.0, 1.5])


def test_failed_recoveries_abort_the_mission_by_flying_home_and_landing():
    rig = _no_path_rig()
    original = rig.bb.mission
    rig.tick(150)                                                 # 2 rounds of 5 s each, plus margin
    assert rig.bb.get('aborting') is True
    assert rig.bb.waypoints == [[0.0, 0.0, -5.0]]                 # replaced by the home hold point
    # the planner finds a way again and the vehicle reaches home
    rig.bb.set(plan_status=STATUS_FREE)
    rig.teleport([0.0, 0.0, -5.0])
    rig.tick(40)
    assert rig.cmd.calls[-1] == 'land'
    assert rig.bb.get('aborting') is False and rig.bb.mission is original      # the original mission is back


def test_no_path_to_home_either_goes_straight_to_the_landing():
    rig = _no_path_rig()
    rig.tick(150)
    assert rig.bb.get('aborting') is True
    rig.teleport([0.0, 0.0, -5.0])                                # at home, but boxed in again
    rig.tick(150)
    assert rig.cmd.calls[-1] == 'land'


# --- yaw while avoiding ---------------------------------------------------------------------------------
def test_avoiding_faces_the_direction_of_travel_so_the_cones_see_where_it_goes():
    rig = Rig()
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_AVOID, plan_vel=[1.0, 2.0], plan_blocked=True, heading_current=0.0)
    rig.tick(2)
    assert rig.bb.get('control_heading') is True
    assert rig.bb.get('yaw_target') == pytest.approx(math.atan2(2.0, 1.0))        # NED yaw from north: atan2(Ve, Vn)


def test_avoiding_keeps_the_yaw_when_the_velocity_direction_is_not_reliable():
    rig = Rig()
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_AVOID, plan_vel=[0.1, 0.05], plan_blocked=True, heading_current=0.7)
    rig.tick(2)
    assert rig.bb.get('yaw_target') == pytest.approx(0.7)


def test_face_velocity_can_be_disabled_to_keep_the_mission_yaw():
    rig = Rig(evasion_face_velocity=False)
    rig.take_off()
    rig.bb.set(plan_valid=True, plan_status=STATUS_AVOID, plan_vel=[0.0, 2.0], plan_blocked=True)
    rig.tick(2)
    assert rig.bb.get('yaw_target') != pytest.approx(math.pi / 2)                  # not the velocity direction (east)


# --- finish_action ---------------------------------------------------------------------------------------
def fly_the_waypoints(rig):
    """Take off and fly both waypoints; returns once the cycle has just ended."""
    rig.take_off()
    for wp in rig.bb.waypoints:
        rig.teleport(wp)
        rig.tick(15)


def test_finish_action_go_home_is_the_default_and_keeps_returning_home_to_land():
    rig = Rig()
    assert rig.bb.mission.finish_action == FinishAction.GO_HOME
    fly_the_waypoints(rig)
    assert rig.bb.get('pos_target') == [0.0, 0.0, -5.0] and 'land' not in rig.cmd.calls


def test_finish_action_hover_stays_at_the_last_waypoint_without_landing_until_stopped():
    rig = Rig(finish_action=FinishAction.HOVER)
    fly_the_waypoints(rig)
    assert rig.bb.get('pos_target') == [10.0, 10.0, -10.0]                 # holds the last waypoint, not home
    assert rig.bb.get('modo_control') == MODO_POSICION and rig.bb.get('setpoint_enabled') is True
    rig.tick(100)                                                           # as long as it takes: still there, no landing
    assert 'land' not in rig.cmd.calls and rig.bb.get('in_flight') is True and rig.bb.get('start_requested') is True
    rig.bb.set(start_requested=False)                                       # stop
    rig.tick(3)
    assert rig.bb.get('setpoint_enabled') is True and rig.bb.get('pos_target') == [10.0, 10.0, -10.0]   # keeps hovering
    assert 'land' not in rig.cmd.calls and rig.bb.current_index == 0


def test_finish_action_auto_landing_lands_at_the_last_waypoint_not_at_home():
    rig = Rig(finish_action=FinishAction.AUTO_LANDING)
    fly_the_waypoints(rig)
    assert rig.cmd.calls[-1] == 'land'
    assert rig.bb.get('pos_target') == [10.0, 10.0, -10.0]                  # it never went home
    assert rig.bb.get('in_flight') is False and rig.bb.get('setpoint_enabled') is False


def test_finish_action_go_to_first_waypoint_flies_back_and_hovers_there():
    rig = Rig(finish_action=FinishAction.GO_TO_FIRST_WAYPOINT)
    fly_the_waypoints(rig)
    assert rig.bb.get('pos_target') == [10.0, 0.0, -10.0]                   # waypoint 0
    rig.teleport([10.0, 0.0, -10.0])
    rig.tick(100)
    assert 'land' not in rig.cmd.calls and rig.bb.get('pos_target') == [10.0, 0.0, -10.0]


def test_finish_action_continue_until_stop_loops_and_a_stop_hovers_where_it_is():
    rig = Rig(finish_action=FinishAction.CONTINUE_UNTIL_STOP, dwell_time=1.0)
    rig.take_off()
    visited = []
    for _ in range(3):                                                      # three laps
        for wp in rig.bb.waypoints:
            rig.teleport(wp)
            rig.tick(15)
            visited.append(tuple(rig.bb.get('pos_target')))
    assert 'land' not in rig.cmd.calls
    assert visited.count((10.0, 0.0, -10.0)) >= 2 and visited.count((10.0, 10.0, -10.0)) >= 2   # it started over
    rig.teleport([7.0, 3.0, -10.0])                                         # somewhere along the way
    rig.bb.set(start_requested=False)                                       # stop
    rig.tick(15)
    assert rig.bb.get('setpoint_enabled') is True and 'land' not in rig.cmd.calls
    assert rig.bb.get('pos_target') == [7.0, 3.0, -10.0]                    # hovers where it was


def test_finish_action_continue_until_stop_does_not_loop_a_plain_mission():
    rig = Rig(finish_action=FinishAction.GO_HOME)
    fly_the_waypoints(rig)
    assert rig.bb.current_index >= 2                                        # it ended, it did not wrap


# --- finish_action 5: visual landing ---------------------------------------------------------------------
def visual_rig(**params):
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING, **params)
    fly_the_waypoints(rig)
    return rig


def test_visual_landing_without_a_camera_lands_at_the_last_waypoint_instead():
    rig = visual_rig()                                                      # camera_available is False by default
    assert rig.cmd.calls[-1] == 'land'
    assert rig.bb.get('pos_target') == [10.0, 10.0, -10.0]


def test_visual_landing_waits_for_the_marker_hovering_at_the_last_waypoint_then_gives_up():
    # the camera exists but the marker is not seen
    rig2 = Rig(finish_action=FinishAction.VISUAL_LANDING, visual_search_time=5.0)
    rig2.bb.set(camera_available=True)
    fly_the_waypoints(rig2)
    assert 'land' not in rig2.cmd.calls and rig2.bb.get('pos_target') == [10.0, 10.0, -10.0]
    rig2.tick(40)                                                           # 4 s: still searching
    assert 'land' not in rig2.cmd.calls
    rig2.tick(40)                                                           # past 5 s
    assert rig2.cmd.calls[-1] == 'land'


def test_visual_landing_descends_centering_on_the_marker_and_lands_when_low_and_centered():
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING)
    rig.bb.set(camera_available=True)
    fly_the_waypoints(rig)
    rig.bb.set(marker_seen=True, marker_err=[1.0, -0.5], marker_yaw_err=0.0, heading_current=0.0)
    rig.tick(3)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD and rig.bb.get('control_heading') is True
    vn, ve, vd = rig.bb.get('vel_target')
    assert vn > 0.0 and ve < 0.0 and vd == pytest.approx(0.5)               # toward the marker and down
    assert 'land' not in rig.cmd.calls
    rig.teleport([10.0, 10.0, -0.4])                                        # 0.4 m AGL
    rig.bb.set(marker_err=[0.05, 0.02])                                     # and centered
    rig.tick(3)
    assert rig.cmd.calls[-1] == 'land'


def test_visual_landing_hovers_if_the_marker_is_lost_and_lands_after_the_timeout():
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING, visual_lost_timeout=3.0)
    rig.bb.set(camera_available=True)
    fly_the_waypoints(rig)
    rig.bb.set(marker_seen=True, marker_err=[0.5, 0.0], marker_yaw_err=0.0, heading_current=0.0)
    rig.tick(3)
    rig.bb.set(marker_seen=False)                                           # lost during the descent
    rig.tick(10)
    assert rig.bb.get('vel_target') == [0.0, 0.0, 0.0] and 'land' not in rig.cmd.calls     # hovering, not guessing
    rig.tick(30)                                                            # past 3 s
    assert rig.cmd.calls[-1] == 'land'


# --- visual landing on a moving platform: velocity feedforward and the retry of a lost marker --------------------------
def moving_marker_rig(**params):
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING, **params)
    rig.bb.set(camera_available=True)
    fly_the_waypoints(rig)
    # centered marker that gains 0.5 m/s ahead of the camera while the vehicle already goes 0.5 m/s north: platform = 1.0 north
    rig.bb.set(marker_seen=True, marker_err=[0.0, 0.0], marker_yaw_err=0.0, heading_current=0.0,
               marker_vel_cam=[0.0, -0.5, 0.0], vel_current=[0.5, 0.0])
    return rig


def test_visual_landing_follows_the_platform_velocity_only_when_asked():
    rig = moving_marker_rig(visual_platform_ff=True, visual_ff_alpha=1.0)
    rig.tick(3)
    assert rig.bb.get('vel_target')[:2] == pytest.approx([1.0, 0.0])
    rig = moving_marker_rig()                                               # default: off, a static marker behaves as before
    rig.tick(3)
    assert rig.bb.get('vel_target')[:2] == pytest.approx([0.0, 0.0])


def test_visual_landing_feedforward_is_low_passed_and_clamped():
    rig = moving_marker_rig(visual_platform_ff=True, visual_ff_alpha=0.5, visual_ff_max_speed=0.8)
    rig.tick(2)                                                             # the first tick only leaves the search phase
    assert 0.0 < rig.bb.get('vel_target')[0] < 0.8                          # filtered: not the 0.8 at once
    rig.tick(30)
    assert rig.bb.get('vel_target')[0] == pytest.approx(0.8, abs=1e-3)      # and capped (the raw value is 1.0)


def test_visual_landing_keeps_pace_with_the_platform_while_the_marker_is_lost():
    rig = moving_marker_rig(visual_platform_ff=True, visual_ff_alpha=1.0)
    rig.tick(3)
    rig.bb.set(marker_seen=False)
    rig.tick(3)
    assert rig.bb.get('vel_target') == pytest.approx([1.0, 0.0, 0.0])       # last platform velocity, not a hover on the spot


def test_home_is_the_launch_point_only_when_asked():
    for flag, expected in ((True, [30.0, -20.0]), (False, [0.0, 0.0])):
        rig = Rig(home_at_launch=flag)
        rig.teleport([30.0, -20.0, 0.0])                                    # the boat has sailed away from the EKF origin
        rig.bb.set(start_requested=True)
        rig.tick(25)
        assert rig.bb.get('home_pos') == expected
        assert rig.bb.get('pos_target')[:2] == expected                     # the takeoff goes up over it


def test_close_to_the_deck_a_lost_marker_does_not_stop_the_descent_when_following_the_platform():
    rig = moving_marker_rig(visual_platform_ff=True, visual_ff_alpha=1.0, visual_lost_timeout=100.0)
    rig.tick(3)
    rig.teleport([10.0, 10.0, -1.0])                                        # 1 m AGL, below visual_blind_height
    rig.bb.set(marker_seen=False)
    rig.tick(3)
    assert rig.bb.get('vel_target') == pytest.approx([1.0, 0.0, 0.5])       # keeps the platform velocity and goes down
    assert 'land' not in rig.cmd.calls
    rig.teleport([10.0, 10.0, -0.5])                                        # below visual_land_height
    rig.tick(3)
    assert rig.cmd.calls[-1] == 'land'


def test_a_lost_marker_climbs_and_searches_again_when_retry_is_on_and_never_lands_blind():
    rig = moving_marker_rig(visual_lost_action='retry', visual_lost_timeout=2.0, visual_retry_max=2,
                            visual_retry_height=15.0, visual_search_time=2.0)
    rig.tick(3)
    rig.bb.set(marker_seen=False)
    rig.tick(25)                                                            # lost past 2 s -> climb
    assert 'land' not in rig.cmd.calls
    assert rig.bb.get('vel_target')[2] < 0.0                                # up (NED)
    rig.teleport([10.0, 10.0, -15.0])                                       # at the retry height
    rig.tick(5)
    assert rig.bb.get('modo_control') == MODO_POSICION                      # searching again, holding the height it reached
    assert rig.bb.get('pos_target')[2] == pytest.approx(-15.0)
    rig.tick(30)                                                            # not found in 2 s -> second retry
    rig.teleport([10.0, 10.0, -15.0])
    rig.tick(60)                                                            # ... and the retries run out
    rig.tick(60)
    assert 'land' not in rig.cmd.calls                                      # it hovers instead of landing on whatever is below
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD


def test_a_lost_marker_still_lands_by_default():
    rig = moving_marker_rig(visual_lost_timeout=2.0)
    rig.tick(3)
    rig.bb.set(marker_seen=False)
    rig.tick(30)
    assert rig.cmd.calls[-1] == 'land'


# --- visual landing with a gimbal: its angles are in the world frame, so it has to face where the vehicle faces -------
def gimbal_rig(heading=0.5, aligned=False, **params):
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING, **params)
    rig.bb.set(camera_available=True, gimbal_present=True, gimbal_moving=False, heading_current=heading,
               gimbal_pitch=-90.0 if aligned else -20.0, gimbal_yaw=heading if aligned else 0.0)
    fly_the_waypoints(rig)
    rig.bb.set(heading_current=heading)
    return rig


def test_visual_landing_takes_the_gimbal_and_points_it_down_at_the_heading_before_searching():
    rig = gimbal_rig(heading=0.5)
    rig.tick(3)
    assert rig.cmd.gimbal[0] == ('configure',)                              # takes the control first
    kind, pitch, yaw, flags = rig.cmd.gimbal[1]
    assert (kind, pitch, flags) == ('point', -90.0, 16) and yaw == pytest.approx(math.degrees(0.5))
    assert rig.bb.get('pos_target') == [10.0, 10.0, -10.0]                  # holds the last waypoint meanwhile
    rig.bb.set(marker_seen=True, marker_err=[1.0, 0.0], marker_yaw_err=0.0)
    rig.tick(3)
    assert rig.bb.get('vel_target')[2] == 0.0 or rig.bb.get('modo_control') != MODO_VELOCIDAD   # no descent yet


def test_visual_landing_goes_on_once_the_gimbal_looks_down_aligned_and_stopped():
    rig = gimbal_rig(heading=0.5)
    rig.tick(3)
    rig.bb.set(gimbal_pitch=-90.0, gimbal_yaw=0.5, gimbal_moving=True)      # there, but still moving
    rig.bb.set(marker_seen=True, marker_err=[1.0, 0.0], marker_yaw_err=0.0)
    rig.tick(3)
    assert rig.bb.get('modo_control') != MODO_VELOCIDAD
    rig.bb.set(gimbal_moving=False)
    rig.tick(3)
    assert rig.bb.get('modo_control') == MODO_VELOCIDAD and rig.bb.get('vel_target')[2] == pytest.approx(0.5)
    assert rig.bb.get('control_heading') is False                           # no yaw lead: the camera would lose the alignment


def test_visual_landing_lands_normally_if_the_gimbal_never_gets_there():
    rig = gimbal_rig(gimbal_align_timeout=3.0)
    rig.tick(20)
    assert 'land' not in rig.cmd.calls
    rig.tick(20)                                                            # past 3 s
    assert rig.cmd.calls[-1] == 'land' and rig.bb.get('pos_target') == [10.0, 10.0, -10.0]


def test_visual_landing_stops_the_descent_while_the_gimbal_is_not_aligned_with_the_heading():
    rig = gimbal_rig(heading=0.5, aligned=True)
    rig.tick(3)
    rig.bb.set(marker_seen=True, marker_err=[1.0, 0.0], marker_yaw_err=0.0)
    rig.tick(3)
    assert rig.bb.get('vel_target')[2] == pytest.approx(0.5)                # descending
    sent = len(rig.cmd.gimbal or [])
    rig.bb.set(heading_current=1.5)                                         # the vehicle turned
    rig.tick(15)
    assert rig.bb.get('vel_target') == [0.0, 0.0, 0.0] and 'land' not in rig.cmd.calls
    assert len(rig.cmd.gimbal) > sent and rig.cmd.gimbal[-1][2] == pytest.approx(math.degrees(1.5))


def test_visual_landing_without_gimbal_data_assumes_a_fixed_camera():
    rig = Rig(finish_action=FinishAction.VISUAL_LANDING)                    # gimbal_present is False
    rig.bb.set(camera_available=True)
    fly_the_waypoints(rig)
    rig.bb.set(marker_seen=True, marker_err=[1.0, 0.0], marker_yaw_err=0.0, heading_current=0.0)
    rig.tick(3)
    assert rig.cmd.gimbal is None and rig.bb.get('control_heading') is True


# --- a mission sent while the vehicle is already flying (hover after a finish action) ---------------------
def hovering_rig(**params):
    rig = Rig(finish_action=FinishAction.HOVER, **params)
    fly_the_waypoints(rig)
    rig.tick(20)
    return rig


NEW = [[30.0, 0.0, -12.0], [30.0, 20.0, -12.0]]


def test_a_new_mission_while_hovering_starts_without_taking_off():
    rig = hovering_rig()
    calls = len(rig.cmd.calls)
    rig.bb.mission = Mission(waypoints=NEW, finish_action=FinishAction.HOVER)       # mission_load
    rig.tick(2)                                                                        # (start_requested is still true)
    assert rig.bb.get('pos_target') == NEW[0]                                          # it flies the new mission
    assert rig.cmd.calls[calls:] == []                                                 # no engage, no arm, no takeoff


def test_the_takeoff_never_sends_a_flying_vehicle_down_to_1_m_over_home():
    rig = hovering_rig()
    rig.bb.set(start_requested=False)
    rig.tick(3)
    rig.bb.mission = Mission(waypoints=NEW, finish_action=FinishAction.HOVER)
    rig.bb.set(start_requested=True)                                                    # stop, load and start again
    targets = []
    for _ in range(40):
        rig.tick(1)
        targets.append(tuple(rig.bb.get('pos_target')))
    assert (0.0, 0.0, -1.0) not in targets and (0.0, 0.0, -10.0) not in targets        # nothing of the takeoff
    assert targets[-1] == tuple(NEW[0]) and rig.cmd.calls.count('arm') == 1 and rig.cmd.calls.count('engage') == 1


def test_a_vehicle_that_is_on_the_ground_still_takes_off_normally():
    rig = Rig()
    rig.bb.set(start_requested=True)
    rig.tick(25)
    assert rig.cmd.calls[:2] == ['engage', 'arm']                                       # in_flight is False: full takeoff


def test_a_flying_vehicle_that_left_offboard_is_an_emergency_not_a_new_takeoff():
    # existing safety rule, kept: the emergency branch comes first and holds the home point; no engage/arm/takeoff
    rig = hovering_rig()
    rig.bb.set(start_requested=False)
    rig.tick(3)
    calls = len(rig.cmd.calls)
    rig.bb.set(offboard_active=False)                                                   # e.g. the pilot took over
    rig.bb.mission = Mission(waypoints=NEW)
    rig.bb.set(start_requested=True)
    rig.tick(30)
    assert rig.bb.get('emergency') is True and rig.bb.get('pos_target') == [0.0, 0.0, -5.0]
    assert rig.cmd.calls[calls:] == []


# --- GCS commands: pause / resume / relative move ----------------------------------------------------------
def mid_mission_rig(**params):
    rig = Rig(**params)
    rig.take_off()
    rig.teleport([6.0, 0.0, -10.0])                  # on the way to waypoint 0
    rig.tick(3)
    return rig


def test_pause_holds_the_position_and_the_mission_does_not_advance_while_paused():
    rig = mid_mission_rig(dwell_time=1.0)
    assert rig.manual.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED
    rig.tick(2)
    hold = rig.bb.get('pos_target')
    assert hold == [6.0, 0.0, -10.0] and rig.bb.get('modo_control') == MODO_POSICION       # holding where it was
    rig.teleport([10.0, 0.0, -10.0])                 # drifts onto waypoint 0
    rig.tick(40)                                     # far longer than the dwell time: it would have moved on
    assert rig.bb.current_index == 0 and rig.bb.get('pos_target') == hold and rig.bb.get('start_requested') is True


def test_resume_goes_on_from_the_current_waypoint_without_taking_off_again():
    rig = mid_mission_rig()
    calls = len(rig.cmd.calls)
    rig.manual.handle(C.CMD_PAUSE_MISSION)
    rig.tick(10)
    assert rig.manual.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED
    rig.tick(3)
    assert rig.bb.get('pos_target') == [10.0, 0.0, -10.0] and rig.bb.current_index == 0   # the same waypoint
    assert rig.cmd.calls[calls:] == []                                                      # no engage / arm / land


def test_a_mission_paused_before_the_last_waypoint_still_lands_after_resuming():
    rig = mid_mission_rig(dwell_time=1.0)
    rig.manual.handle(C.CMD_PAUSE_MISSION)
    rig.tick(5)
    rig.manual.handle(C.CMD_RESUME_MISSION)
    for wp in rig.bb.waypoints:
        rig.teleport(wp)
        rig.tick(15)
    rig.teleport([0.0, 0.0, -5.0])
    rig.tick(3)
    assert rig.cmd.calls[-1] == 'land'               # finish_action GO_HOME: the whole mission was flown


def paused_rig(**params):
    rig = mid_mission_rig(**params)
    rig.manual.handle(C.CMD_PAUSE_MISSION)
    rig.tick(3)
    return rig


def test_a_relative_move_flies_to_the_point_and_holds_it():
    rig = paused_rig()
    ack = rig.manual.handle(C.CMD_MOVE_RELATIVE, 3.0, 2.0, 0.0, 0.0)             # forward 3, right 2 (facing north)
    assert ack.result == C.RESULT_IN_PROGRESS
    rig.tick(3)
    assert rig.bb.get('pos_target') == pytest.approx([9.0, 2.0, -10.0])
    assert rig.bb.get('modo_control') == MODO_POSICION and rig.bb.get('vel_xy_limit') == pytest.approx(2.0)
    assert rig.bb.pop_events() == []                                                # nothing to say until it ends
    rig.teleport([8.8, 1.9, -10.0])                                                 # arrives (within 0.5 m)
    rig.tick(3)
    done = rig.bb.pop_events()
    assert [(e['result'], e['reason']) for e in done] == [(C.RESULT_ACCEPTED, 100)]   # final ack, 100 %
    assert rig.bb.get('move_active') is False and rig.bb.get('manual') is True
    rig.tick(20)
    assert rig.bb.get('pos_target') == pytest.approx([9.0, 2.0, -10.0])               # it keeps holding the new point


def test_the_move_reports_progress_while_it_flies():
    rig = paused_rig()
    rig.manual.handle(C.CMD_MOVE_RELATIVE, 4.0, 0.0, 0.0, 0.0)
    rig.teleport([8.0, 0.0, -10.0])                                                 # halfway: 6 -> 10 is 4 m
    rig.tick(2)
    assert rig.bb.get('move_progress') == pytest.approx(50.0, abs=1.0)


def test_resume_after_a_move_flies_the_current_waypoint_from_the_new_position():
    rig = paused_rig(dwell_time=1.0)
    calls = len(rig.cmd.calls)
    rig.manual.handle(C.CMD_MOVE_RELATIVE, 0.0, 3.0, 0.0, 0.0)                       # 3 m to the right
    rig.teleport([6.0, 3.0, -10.0])
    rig.tick(5)
    rig.manual.handle(C.CMD_RESUME_MISSION)
    rig.tick(3)
    assert rig.bb.get('pos_target') == [10.0, 0.0, -10.0] and rig.bb.current_index == 0   # the same waypoint, no restart
    assert rig.cmd.calls[calls:] == []


def test_a_move_that_finds_an_obstacle_is_aborted_and_the_vehicle_backs_off_and_holds_there():
    rig = paused_rig()
    rig.manual.handle(C.CMD_MOVE_RELATIVE, 3.0, 0.0, 0.0, 0.0)
    rig.tick(3)
    rig.bb.set(d_obstaculo_frontal=1.0)                                              # something shows up inside the emergency zone
    rig.tick(3)
    events = rig.bb.pop_events()
    assert [(e['result'], e['reason']) for e in events] == [(C.RESULT_FAILED, C.REASON_OBSTACLE)]
    assert rig.bb.get('move_active') is False and rig.bb.get('modo_control') == MODO_VELOCIDAD   # backing off
    assert rig.bb.get('vel_target')[0] < 0.0
    rig.bb.set(d_obstaculo_frontal=999.0)                                            # clear again
    rig.teleport([5.0, 0.0, -10.0])
    rig.tick(5)
    assert rig.bb.get('modo_control') == MODO_POSICION
    assert rig.bb.get('pos_target') == pytest.approx([5.0, 0.0, -10.0])               # holds where it ended, not the old target


def test_a_move_that_never_arrives_times_out():
    rig = paused_rig(move_timeout_slack=2.0)
    rig.manual.handle(C.CMD_MOVE_RELATIVE, 2.0, 0.0, 0.0, 0.0)                       # 2 m at 2 m/s: gives up after 2*2/2 + 2 = 4 s
    rig.tick(30)                                                                     # 3 s: still trying
    assert rig.bb.get('move_active') is True
    rig.tick(30)                                                                     # 6 s: gave up
    assert rig.bb.get('move_active') is False
    assert [(e['result'], e['reason']) for e in rig.bb.pop_events()] == [(C.RESULT_FAILED, C.REASON_TIMEOUT)]


def test_a_cancelled_move_holds_where_the_vehicle_is():
    rig = paused_rig()
    rig.manual.handle(C.CMD_MOVE_RELATIVE, 4.0, 0.0, 0.0, 0.0)
    rig.teleport([7.0, 0.0, -10.0])
    rig.tick(2)
    assert rig.manual.handle(C.CMD_CANCEL_MOVE).result == C.RESULT_ACCEPTED
    rig.tick(3)
    assert rig.bb.get('pos_target') == pytest.approx([7.0, 0.0, -10.0])


def test_a_move_from_the_hover_at_the_end_of_a_mission_and_back_to_the_mission_ending():
    rig = Rig(finish_action=FinishAction.HOVER)
    fly_the_waypoints(rig)
    assert rig.manual.state() == 'hover'
    assert rig.manual.handle(C.CMD_MOVE_RELATIVE, 0.0, 0.0, -2.0, 0.0).result == C.RESULT_IN_PROGRESS   # 2 m up
    rig.tick(3)
    assert rig.bb.get('pos_target') == pytest.approx([10.0, 10.0, -12.0])
    rig.teleport([10.0, 10.0, -12.0])
    rig.tick(5)
    assert rig.manual.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED
    rig.tick(20)
    assert rig.bb.get('pos_target') == pytest.approx([10.0, 10.0, -12.0])             # keeps hovering up there
    assert 'land' not in rig.cmd.calls and rig.bb.get('setpoint_enabled') is True


def test_the_emergency_of_leaving_offboard_still_wins_over_a_pause():
    rig = paused_rig()
    rig.bb.set(offboard_active=False)
    rig.tick(3)
    assert rig.bb.get('emergency') is True and rig.bb.get('pos_target') == [0.0, 0.0, -5.0]   # home hold, not the pause point
