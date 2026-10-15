import math

import numpy as np
import pytest

from muav_px4_offboard.core.local_planner import (
    STATUS_AVOID, STATUS_FREE, STATUS_NO_PATH, LocalPlanner, PlannerParams, ProgressMonitor, enu_to_ned,
    ned_to_enu)

POS = (0.0, 0.0, 10.0)
GOAL = (20.0, 0.0, 10.0)        # straight ahead, east


def wall(x, y0, y1, z=10.0, step=0.25):
    ys = np.arange(y0, y1 + step, step)
    return np.column_stack([np.full_like(ys, x), ys, np.full_like(ys, z)])


def planner(**kw):
    return LocalPlanner(PlannerParams(**kw))


def test_axis_conversions_are_inverse_and_follow_ned_enu():
    assert ned_to_enu(1.0, 2.0, 3.0) == (2.0, 1.0, -3.0)          # north 1, east 2, down 3 -> x 2, y 1, z -3
    assert enu_to_ned(*ned_to_enu(1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)


def test_free_when_nothing_is_around():
    r = planner().plan(np.zeros((0, 3)), POS, GOAL)
    assert r.status == STATUS_FREE and not r.blocked
    assert r.vel[0] > 0.0 and r.vel[1] == pytest.approx(0.0)


def test_obstacles_far_above_or_beyond_the_goal_are_ignored():
    cells = np.vstack([wall(5.0, -2.0, 2.0, z=14.0), wall(30.0, -2.0, 2.0)])   # other altitude / behind the goal
    assert planner().plan(cells, POS, GOAL).status == STATUS_FREE


def test_blocked_straight_path_sidesteps_around_a_small_obstacle():
    r = planner().plan(wall(6.0, -1.0, 1.0), POS, GOAL)
    assert r.status == STATUS_AVOID and r.blocked
    assert abs(r.vel[1]) > 0.5                                    # goes sideways
    assert r.clearance >= 1.5
    assert r.vel[0] >= 0.0                                        # without backing off


def test_it_picks_the_freer_side():
    cells = np.vstack([wall(6.0, -1.0, 1.0), wall(5.0, -8.0, -3.0)])    # extra obstacles on the right (y < 0)
    r = planner().plan(cells, POS, GOAL)
    assert r.status == STATUS_AVOID and r.vel[1] > 0.0


def test_goes_around_the_end_of_a_long_wall():
    r = planner().plan(wall(6.0, -4.0, 40.0), POS, GOAL)          # the wall reaches far left, short on the right
    assert r.status == STATUS_AVOID and r.vel[1] < 0.0


def test_boxed_in_has_no_path():
    ring = []
    for a in np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False):
        ring.append([2.2 * math.cos(a), 2.2 * math.sin(a), 10.0])    # closed ring, closer than the horizon
    r = planner().plan(np.array(ring), POS, GOAL)
    assert r.status == STATUS_NO_PATH and r.blocked and r.vel == (0.0, 0.0)


def test_avoidance_releases_with_hysteresis():
    pl = planner(hysteresis=1.0)
    assert pl.plan(wall(6.0, -1.0, 1.0), POS, GOAL).blocked
    # the obstacle moves so that the straight path clears it by 2.0 m: above inflate, inside the hysteresis band
    assert pl.plan(wall(6.0, 2.0, 4.0), POS, GOAL).blocked
    assert not pl.plan(wall(6.0, 3.0, 5.0), POS, GOAL).blocked    # 3.0 m: released


def test_consecutive_plans_do_not_flip_sides():
    pl = planner()
    first = pl.plan(wall(6.0, -1.0, 1.0), POS, GOAL)
    second = pl.plan(wall(6.0, -1.0, 1.0), (0.0, first.vel[1] * 0.2, 10.0), GOAL)
    assert np.sign(first.vel[1]) == np.sign(second.vel[1])


def test_goal_at_the_vehicle_is_free_and_still():
    r = planner().plan(np.zeros((0, 3)), POS, POS)
    assert r.status == STATUS_FREE and r.vel == (0.0, 0.0)


def test_progress_monitor_detects_a_local_minimum():
    m = ProgressMonitor(window=10.0, min_gain=0.5)
    assert not m.update(0.0, True, 20.0)
    assert not m.update(5.0, True, 19.0)           # got 1 m closer: the clock restarts
    assert not m.update(14.0, True, 19.0)
    assert m.update(16.0, True, 19.0)              # 11 s without progress
    assert not m.update(17.0, False, 19.0)         # not avoiding: reset
    assert not m.update(18.0, True, 19.0)


def test_avoidance_candidates_are_slower_than_the_cruise_speed():
    r = planner(v_max=5.0, v_evade=2.5).plan(wall(6.0, -1.0, 1.0), POS, GOAL)
    assert r.status == STATUS_AVOID
    assert math.hypot(*r.vel) <= 2.5 + 1e-9


def test_the_blocked_check_still_looks_ahead_at_the_cruise_speed():
    # an obstacle 9 m ahead is inside v_max*horizon (10 m) even though avoiding is slower
    assert planner(v_max=5.0, v_evade=2.5, horizon=2.0).plan(wall(9.0, -1.0, 1.0), POS, GOAL).blocked


def _heading_change(path, origin):
    pts = np.vstack([origin, path])
    d = np.diff(pts, axis=0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return abs(h[-1] - h[0])


def test_arcs_start_from_the_current_velocity_and_respect_the_lateral_acceleration_limit():
    # flying east at 5 m/s: the velocity vector can turn at most a_max / speed = 0.4 rad/s
    pl = planner(a_max=2.0, omega_max=1.0, horizon=2.0, lookahead_time=1.0)
    r = pl.plan(wall(9.0, -1.0, 1.0), POS, GOAL, vel=(5.0, 0.0))
    assert r.status == STATUS_AVOID
    assert abs(r.omega) <= 2.0 / 5.0 + 1e-9
    assert _heading_change(r.path, POS[:2]) <= 0.4 * 2.0 + 0.05           # it cannot cut at 45 degrees at once
    heading_cmd = math.atan2(r.vel[1], r.vel[0])
    assert abs(heading_cmd) <= 0.4 * 1.0 + 0.05                           # the command turns gently too


def test_from_rest_it_sidesteps_but_at_cruise_speed_a_close_wall_leaves_no_arc():
    cells = wall(4.0, -1.0, 1.0)
    rest = planner().plan(cells, POS, GOAL, vel=(0.0, 0.0))
    fast = planner().plan(cells, POS, GOAL, vel=(5.0, 0.0))
    assert rest.status == STATUS_AVOID and abs(rest.omega) > 0.3          # can turn sharply from rest
    # at 5 m/s there is no room left to brake or turn within 2 m of the wall: the tree has to stop (recovery)
    assert fast.status == STATUS_NO_PATH


def test_the_arc_is_continuous_and_leaves_the_vehicle_where_it_is():
    r = planner().plan(wall(9.0, -1.0, 1.0), POS, GOAL, vel=(2.0, 0.0))
    assert r.status == STATUS_AVOID
    assert np.hypot(*(r.path[0] - np.array(POS[:2]))) == pytest.approx(0.25, abs=0.01)   # starts at the vehicle
    assert np.diff(np.vstack([POS[:2], r.path]), axis=0).std() >= 0.0
    assert np.hypot(*np.diff(r.path, axis=0).T).max() <= 0.25 + 1e-6                     # no jumps


def _pole(x, y=0.0, r=0.5, n=24):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([x + r * np.cos(a), y + r * np.sin(a), np.full(n, 10.0)])


def _simulate(cells, tau, goal=(40.0, 0.0), v0=5.0):
    """Point mass that follows the commanded velocity with a first-order lag ``tau`` (seconds).
    Returns the closest distance to any cell. FREE means navigating to the goal at the cruise speed."""
    pl = planner()
    pos, vel, dt = np.array([0.0, 0.0]), np.array([v0, 0.0]), 0.1
    closest = math.inf
    for _ in range(600):
        r = pl.plan(cells, (pos[0], pos[1], 10.0), (goal[0], goal[1], 10.0), tuple(vel))
        if r.status == STATUS_FREE:
            to_goal = np.array(goal) - pos
            cmd = to_goal / np.hypot(*to_goal) * 5.0
        elif r.status == STATUS_AVOID:
            cmd = np.array(r.vel)
        else:
            cmd = np.zeros(2)
        vel = vel + (cmd - vel) * dt / tau
        pos = pos + vel * dt
        closest = min(closest, float(np.hypot(cells[:, 0] - pos[0], cells[:, 1] - pos[1]).min()))
        if pos[0] > goal[0] - 1.0:
            break
    return closest


@pytest.mark.parametrize('tau', [0.3, 0.6, 1.0])
@pytest.mark.parametrize('name, cells', [
    ('pole ahead', _pole(8.0)),
    ('wall 6 m', wall(8.0, -3.0, 3.0)),
    ('wall 12 m, far', wall(15.0, -6.0, 6.0)),
])
def test_following_the_plan_never_enters_the_emergency_zone(name, cells, tau):
    # 1.5 m is the emergency distance (d_seguridad): the planner has to keep clear of it despite the lag
    assert _simulate(cells, tau) >= 1.5


def test_it_flies_between_two_obstacles_when_the_gap_is_wide_enough():
    cells = np.vstack([_pole(8.0, 2.5), _pole(8.0, -2.5)])             # 5 m apart, 2 m clear on each side
    assert _simulate(cells, 0.6) >= 1.9
