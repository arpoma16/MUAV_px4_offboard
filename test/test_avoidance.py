import math

from muav_px4_offboard.core.avoidance import (
    AvoidanceParams, AvoidanceState, compute_avoidance, limit_speed, sensor_for_body_angle)

INF = math.inf
PARAMS = AvoidanceParams(d_safe=3.0, d_clear=4.0, d_step=2.0, a_brake=2.0, d_margin=1.5, v_min=0.5)
# Vehicle at the origin facing north, waypoint 20 m north.
POS, TARGET, HEADING = (0.0, 0.0), (20.0, 0.0), 0.0


def run(distances, state=None, pos=POS, target=TARGET, heading=HEADING):
    state = state or AvoidanceState()
    return compute_avoidance(distances, pos, target, heading, PARAMS, state), state


def test_sensor_for_body_angle():
    assert sensor_for_body_angle(0.0) == 'front'
    assert sensor_for_body_angle(math.pi / 2) == 'left'
    assert sensor_for_body_angle(-math.pi / 2) == 'right'
    assert sensor_for_body_angle(math.pi) == 'back'


def test_free_path_returns_none():
    cmd, state = run({'front': INF, 'left': INF, 'right': INF})
    assert cmd is None and not state.engaged


def test_obstacle_beyond_safe_distance_is_ignored():
    cmd, _ = run({'front': 5.0, 'left': INF, 'right': INF})
    assert cmd is None


def test_obstacle_beyond_the_target_is_ignored():
    cmd, _ = run({'front': 2.0}, target=(1.5, 0.0))
    assert cmd is None


def test_sidesteps_to_the_freer_side():
    # Facing north: left is west (-east), right is east (+east).
    cmd, state = run({'front': 2.0, 'left': 8.0, 'right': 5.0})
    assert state.engaged and state.side == 1
    assert cmd.north == 0.0 and cmd.east == -2.0 and not cmd.blocked

    cmd, state = run({'front': 2.0, 'left': 4.0, 'right': INF})
    assert state.side == -1
    assert cmd.east == 2.0


def test_keeps_sidestepping_until_ahead_is_clear_with_hysteresis():
    state = AvoidanceState(engaged=True, side=1)
    # Between d_safe and d_clear: still engaged (hysteresis).
    cmd, state = run({'front': 3.5, 'left': INF, 'right': INF}, state)
    assert cmd is not None and state.engaged
    # Past d_clear: released.
    cmd, state = run({'front': 4.5, 'left': INF, 'right': INF}, state)
    assert cmd is None and not state.engaged


def test_waits_for_the_cone_facing_the_obstacle_before_releasing():
    # Dodged left, so the obstacle is on the right: right cone must be free too.
    state = AvoidanceState(engaged=True, side=1)
    cmd, state = run({'front': INF, 'left': INF, 'right': 1.5}, state)
    assert cmd is not None and state.engaged
    cmd, state = run({'front': INF, 'left': INF, 'right': INF}, state)
    assert cmd is None


def test_switches_side_when_the_chosen_one_closes():
    state = AvoidanceState(engaged=True, side=1)
    cmd, state = run({'front': 2.0, 'left': 1.0, 'right': INF}, state)
    assert state.side == -1 and not cmd.blocked


def test_holds_position_when_both_sides_are_closed():
    cmd, _ = run({'front': 2.0, 'left': 1.0, 'right': 1.0})
    assert cmd.blocked and (cmd.north, cmd.east) == POS


def test_uses_the_cone_looking_towards_the_travel_direction():
    # Facing north but the waypoint is to the east: the right cone is the one ahead.
    cmd, state = run({'front': INF, 'right': 2.0, 'back': 6.0, 'left': INF},
                     target=(0.0, 20.0))
    assert state.engaged
    # Lateral options are front/back; front is free (inf) so it wins -> moves north.
    assert cmd.north == 2.0 and cmd.east == 0.0


def speed(distances, pos=POS, target=TARGET, heading=HEADING, v_cruise=5.0):
    return limit_speed(distances, pos, target, heading, PARAMS, v_cruise)


def test_speed_is_cruise_when_nothing_is_ahead():
    assert speed({'front': INF}) == 5.0
    assert speed({}) == 5.0


def test_speed_is_cruise_when_the_obstacle_is_beyond_the_target():
    assert speed({'front': 8.0}, target=(5.0, 0.0)) == 5.0


def test_speed_lets_the_vehicle_stop_before_the_obstacle():
    for d in (2.0, 4.0, 6.0, 8.0):
        v = speed({'front': d})
        stop_distance = v * v / (2 * PARAMS.a_brake)
        assert stop_distance <= d - PARAMS.d_margin + 1e-9 or v == PARAMS.v_min


def test_speed_decreases_as_the_obstacle_gets_closer():
    assert speed({'front': 8.0}) > speed({'front': 5.0}) > speed({'front': 3.0})


def test_speed_never_drops_below_v_min():
    assert speed({'front': 1.0}) == PARAMS.v_min


def test_speed_uses_the_cone_towards_the_travel_direction():
    # Facing north, travelling east: only the right cone limits the speed.
    assert speed({'front': 1.0, 'right': INF}, target=(0.0, 20.0)) == 5.0
    assert speed({'front': INF, 'right': 3.0}, target=(0.0, 20.0)) < 5.0


def test_wall_from_the_crash_log_is_handled():
    # Log: 4.87 m/s towards a wall; avoidance must start while there is still room to stop.
    p = AvoidanceParams()  # real defaults (d_safe=6, a_brake=2, d_margin=1.5)
    v = limit_speed({'front': p.d_safe}, POS, TARGET, HEADING, p, 4.87)
    assert v * v / (2 * 3.0) <= p.d_safe - p.d_margin  # even with PX4's real 3 m/s^2 limit
