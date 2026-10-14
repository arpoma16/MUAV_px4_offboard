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
    assert ve == pytest.approx(-1.5)          # left is freer; left of north is west (-east)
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


def test_critical_proximity_holds_position():
    rig = Rig()
    rig.take_off()
    rig.teleport([3.0, 0.0, -10.0])
    rig.bb.set(d_obstaculo_frontal=1.0, d_umbral_activa=6.0)
    rig.tick(2)
    assert rig.bb.get('modo_control') == MODO_POSICION
    assert rig.bb.get('is_hovering') is True
    assert rig.bb.get('pos_target') == [3.0, 0.0, -10.0]
    # the hold point does not follow the vehicle
    rig.teleport([3.5, 0.0, -10.0])
    rig.tick(1)
    assert rig.bb.get('pos_target') == [3.0, 0.0, -10.0]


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
