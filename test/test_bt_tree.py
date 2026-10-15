import math

import pytest

from muav_px4_offboard.bt.blackboard import MODO_POSICION, MODO_VELOCIDAD, MissionBlackboard
from muav_px4_offboard.bt.bt_nodes import BTParams
from muav_px4_offboard.bt.bt_tree import build_mission_tree
from muav_px4_offboard.core.mission import Mission


class FakeCommands:
    def __init__(self):
        self.calls = []

    def engage_offboard(self):
        self.calls.append('engage')

    def arm(self):
        self.calls.append('arm')

    def land(self):
        self.calls.append('land')


class Rig:
    """Behavior tree + blackboard + fake PX4 commands + controllable clock."""

    def __init__(self, waypoints=None, **params):
        self.bb = MissionBlackboard(Mission(waypoints=waypoints or [[10.0, 0.0, -10.0], [10.0, 10.0, -10.0]]))
        self.cmd = FakeCommands()
        self.t = 0.0
        self.tree = build_mission_tree(self.bb, self.cmd, BTParams(**params), now_fn=lambda: self.t)
        self.bb.set(offboard_active=True, armed=True)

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
