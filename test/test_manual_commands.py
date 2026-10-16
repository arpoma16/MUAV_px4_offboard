import math

import pytest

from muav_px4_offboard.bt import commands as C
from muav_px4_offboard.bt.blackboard import MissionBlackboard
from muav_px4_offboard.bt.bt_nodes import BTParams
from muav_px4_offboard.bt.manual_commands import ManualCommands


def flying(**state):
    """A vehicle flying the waypoint cycle, 10 m up, facing north, with fresh obstacle data and nothing around."""
    bb = MissionBlackboard()
    values = dict(in_flight=True, armed=True, offboard_active=True, phase='cycle', start_requested=True,
                  pos_current=[0.0, 0.0, -10.0], heading_current=0.0, perception_fresh=True)
    values.update(state)
    bb.set(**values)
    return bb, ManualCommands(bb, BTParams())


def paused(**state):
    bb, cmds = flying(**state)
    assert cmds.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED
    return bb, cmds


def move(cmds, forward=0.0, right=0.0, down=0.0, speed=0.0):
    return cmds.handle(C.CMD_MOVE_RELATIVE, forward, right, down, speed)


# --------------------------------------------------------------------------------------- what is allowed when
@pytest.mark.parametrize('state, reason', [
    (dict(in_flight=False), C.REASON_NOT_FLYING),
    (dict(phase='takeoff'), C.REASON_TAKEOFF),
    (dict(phase='finish_land'), C.REASON_LANDING),
    (dict(emergency=True), C.REASON_EMERGENCY),
    (dict(offboard_active=False), C.REASON_EMERGENCY),            # flying but out of OFFBOARD: the emergency branch owns it
])
@pytest.mark.parametrize('command', [C.CMD_PAUSE_MISSION, C.CMD_RESUME_MISSION, C.CMD_MOVE_RELATIVE])
def test_nothing_is_accepted_when_the_vehicle_is_not_in_a_state_to_be_commanded(state, reason, command):
    bb, cmds = flying(**state)
    ack = cmds.handle(command, 3.0, 0.0, 0.0, 0.0)
    assert (ack.result, ack.reason) == (C.RESULT_TEMPORARILY_REJECTED, reason)
    assert bb.get('manual') is False and bb.get('move_active') is False


def test_an_unknown_command_is_unsupported():
    assert flying()[1].handle(99).result == C.RESULT_UNSUPPORTED


def test_pause_holds_a_flying_mission_and_resume_lets_it_go_on():
    bb, cmds = flying()
    assert cmds.handle(C.CMD_RESUME_MISSION) == C.Ack(C.RESULT_TEMPORARILY_REJECTED, C.REASON_NOT_PAUSED)
    assert cmds.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED
    assert bb.get('manual') is True and bb.get('hold_point') is None          # the tree captures the position it holds
    assert cmds.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED       # again: no-op
    assert cmds.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED
    assert bb.get('manual') is False and bb.get('start_requested') is True    # the mission is untouched


def test_in_the_hover_at_the_end_of_a_mission_pause_and_resume_are_no_ops():
    bb, cmds = flying(phase='finish_hover')
    assert cmds.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED and bb.get('manual') is False
    assert cmds.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED and bb.get('manual') is False


# ------------------------------------------------------------------------------------------------- the move
def test_a_move_needs_a_pause_first_while_the_mission_is_running():
    _, cmds = flying()
    assert move(cmds, 3.0) == C.Ack(C.RESULT_TEMPORARILY_REJECTED, C.REASON_MISSION_RUNNING)


@pytest.mark.parametrize('heading, args, expected', [
    (0.0, (3.0, 0.0, 0.0), [3.0, 0.0, -10.0]),                         # facing north: forward is north
    (0.0, (0.0, 2.0, 0.0), [0.0, 2.0, -10.0]),                         # right is east
    (math.pi / 2, (3.0, 0.0, 0.0), [0.0, 3.0, -10.0]),                 # facing east: forward is east
    (math.pi / 2, (0.0, 2.0, 0.0), [-2.0, 0.0, -10.0]),                # ...and right is south
    (0.0, (0.0, 0.0, 1.5), [0.0, 0.0, -8.5]),                          # down is positive (FRD): z is NED
    (0.0, (0.0, 0.0, -2.0), [0.0, 0.0, -12.0]),                        # negative: up
])
def test_the_move_is_relative_to_the_vehicle_body_frd(heading, args, expected):
    bb, cmds = paused(heading_current=heading)
    ack = move(cmds, *args)
    assert ack.result == C.RESULT_IN_PROGRESS
    assert bb.get('move_target') == pytest.approx(expected)
    assert bb.get('move_active') is True and bb.get('manual') is True
    assert ack.param2 == round(100 * math.sqrt(sum(a * a for a in args)))     # executed distance, in cm


def test_a_move_from_the_hover_at_the_end_of_a_mission_needs_no_pause():
    bb, cmds = flying(phase='finish_hover')
    assert move(cmds, 2.0).result == C.RESULT_IN_PROGRESS and bb.get('move_active') is True


def test_the_speed_is_the_default_the_one_asked_for_or_the_cruise_at_most():
    bb, cmds = paused()
    move(cmds, 3.0)
    assert bb.get('move_speed') == pytest.approx(BTParams().move_default_speed)
    cmds.handle(C.CMD_CANCEL_MOVE)
    move(cmds, 3.0, speed=1.0)
    assert bb.get('move_speed') == pytest.approx(1.0)
    cmds.handle(C.CMD_CANCEL_MOVE)
    move(cmds, 3.0, speed=50.0)
    assert bb.get('move_speed') == pytest.approx(BTParams().cruise_vel_xy)


def test_only_one_move_at_a_time_and_a_pause_or_cancel_stops_it():
    bb, cmds = paused()
    move(cmds, 3.0)
    assert move(cmds, 1.0) == C.Ack(C.RESULT_TEMPORARILY_REJECTED, C.REASON_MOVING)
    assert cmds.handle(C.CMD_CANCEL_MOVE).result == C.RESULT_ACCEPTED
    assert bb.get('move_active') is False and bb.get('manual') is True       # still paused, holding
    assert bb.pop_events()[-1]['result'] == C.RESULT_CANCELLED
    assert cmds.handle(C.CMD_CANCEL_MOVE) == C.Ack(C.RESULT_TEMPORARILY_REJECTED, C.REASON_NO_MOVE)
    move(cmds, 3.0)
    assert cmds.handle(C.CMD_PAUSE_MISSION).result == C.RESULT_ACCEPTED       # a pause while moving: stop and hold
    assert bb.get('move_active') is False and bb.get('manual') is True


@pytest.mark.parametrize('args', [(math.nan, 0.0, 0.0), (0.0, math.inf, 0.0), (25.0, 0.0, 0.0), (0.0, 0.0, -21.0),
                                  (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)])
def test_invalid_moves_are_denied(args):
    bb, cmds = paused()
    assert move(cmds, *args) == C.Ack(C.RESULT_DENIED, C.REASON_BAD_PARAMS)
    assert bb.get('move_active') is False
    assert move(cmds, 1.0, speed=-1.0).reason == C.REASON_BAD_PARAMS


# ------------------------------------------------------------------------- limited to what is safe
def test_a_move_towards_an_obstacle_is_shortened_to_stop_at_the_margin():
    bb, cmds = paused(d_obstaculo_frontal=4.0)                          # obstacle 4 m ahead, margin 2 m
    ack = move(cmds, 5.0)
    assert ack.result == C.RESULT_IN_PROGRESS and ack.param2 == 200     # only 2 m of the 5 m
    assert bb.get('move_target') == pytest.approx([2.0, 0.0, -10.0])


def test_the_remembered_map_limits_a_move_too_and_the_closest_of_both_wins():
    bb, cmds = paused(d_obstaculo_frontal=999.0, d_mapa_frontal=3.0)    # only the map knows
    assert move(cmds, 5.0).param2 == 100
    cmds.handle(C.CMD_CANCEL_MOVE)
    bb.set(d_obstaculo_frontal=2.5)                                     # and the live sensor sees it closer
    assert move(cmds, 5.0).param2 == 50


def test_a_move_with_no_room_is_denied_and_never_starts():
    bb, cmds = paused(d_obstaculo_frontal=2.2)                          # 0.2 m of room: less than the minimum
    assert move(cmds, 3.0) == C.Ack(C.RESULT_DENIED, C.REASON_OBSTACLE)
    assert bb.get('move_active') is False


def test_obstacles_in_other_directions_do_not_limit_the_move():
    bb, cmds = paused(d_trasero=0.5, d_lateral_izq=0.5, d_lateral_der=0.5, d_arriba=0.5)
    assert move(cmds, 3.0).param2 == 300                                # forward: only the front counts


@pytest.mark.parametrize('args, sector', [((0.0, 4.0, 0.0), 'd_lateral_der'), ((0.0, -4.0, 0.0), 'd_lateral_izq'),
                                          ((-4.0, 0.0, 0.0), 'd_trasero'), ((0.0, 0.0, 4.0), 'd_abajo'),
                                          ((0.0, 0.0, -4.0), 'd_arriba')])
def test_each_direction_is_limited_by_its_own_sector(args, sector):
    bb, cmds = paused(**{sector: 3.0})                                  # 1 m of room in that direction
    assert move(cmds, *args).param2 == 100


def test_a_diagonal_move_is_limited_by_the_worst_of_the_sectors_it_points_to():
    bb, cmds = paused(d_obstaculo_frontal=3.0, d_lateral_der=999.0)     # 45 degrees: front and right both count
    ack = move(cmds, 4.0, 4.0)
    assert 0 < ack.param2 < round(100 * math.hypot(4.0, 4.0))


def test_the_vertical_part_is_limited_and_the_altitude_floor_and_ceiling_hold():
    bb, cmds = paused()
    bb.set(pos_current=[0.0, 0.0, -3.0])                                # 3 m up, floor is 2 m
    ack = move(cmds, 0.0, 0.0, 5.0)
    assert ack.result == C.RESULT_IN_PROGRESS and bb.get('move_target')[2] == pytest.approx(-2.0)   # stops at the floor
    cmds.handle(C.CMD_CANCEL_MOVE)
    bb.set(pos_current=[0.0, 0.0, -2.0])
    assert move(cmds, 0.0, 0.0, 1.0) == C.Ack(C.RESULT_DENIED, C.REASON_ALTITUDE)         # already at the floor
    bb.set(pos_current=[0.0, 0.0, -119.0])
    assert move(cmds, 0.0, 0.0, -5.0).result == C.RESULT_IN_PROGRESS
    assert bb.get('move_target')[2] == pytest.approx(-120.0)                               # the ceiling


def test_without_fresh_obstacle_data_a_move_is_refused_unless_that_check_is_off():
    bb, cmds = paused()
    bb.set(perception_fresh=False)
    assert move(cmds, 3.0) == C.Ack(C.RESULT_TEMPORARILY_REJECTED, C.REASON_NO_PERCEPTION)
    off = ManualCommands(bb, BTParams(move_require_perception=False))
    assert off.handle(C.CMD_MOVE_RELATIVE, 3.0).result == C.RESULT_IN_PROGRESS


# ------------------------------------------------------------------------------------ resume, start, stop
def test_resume_after_a_move_goes_on_with_the_mission_from_where_the_vehicle_is():
    bb, cmds = paused()
    move(cmds, 3.0)
    assert cmds.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED
    assert bb.get('manual') is False and bb.get('move_active') is False and bb.get('start_requested') is True


def test_resume_in_the_hover_at_the_end_keeps_hovering_where_it_is_instead_of_flying_back():
    bb, cmds = flying(phase='finish_hover')
    move(cmds, 3.0)
    bb.set(pos_current=[3.0, 0.0, -10.0])
    assert cmds.handle(C.CMD_RESUME_MISSION).result == C.RESULT_ACCEPTED
    assert bb.get('manual') is False and bb.get('start_requested') is False             # no mission to go back to
    assert bb.get('pos_target') == [3.0, 0.0, -10.0] and bb.get('setpoint_enabled') is True


def test_a_start_leaves_the_manual_mode_and_a_stop_keeps_holding_the_position():
    bb, cmds = paused()
    cmds.on_start()
    assert bb.get('manual') is False
    bb, cmds = paused()
    bb.set(pos_current=[4.0, 1.0, -9.0])
    cmds.on_stop()
    assert bb.get('manual') is False and bb.get('pos_target') == [4.0, 1.0, -9.0]
