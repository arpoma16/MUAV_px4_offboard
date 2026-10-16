"""How the local map behaves while the vehicle moves.

The window is an array centered on the vehicle. When the vehicle moves, the array shifts by whole cells in the OPPOSITE
direction (an obstacle sits at lower indices after the vehicle moved to +x) while every remembered obstacle keeps its
WORLD position; the new readings are put where the sensors say the obstacle is in the world, so they land on the cells
that already hold it. If most of what is measured lands on occupied cells (``confirmed``), the vehicle is travelling
ALONG the obstacle instead of finding a new one.
"""

import math

import numpy as np
import pytest

from muav_px4_offboard.core.local_map import IntegrateStats, LocalMap3D, cone_arc_points
from muav_px4_offboard.core.local_planner import STATUS_AVOID, LocalPlanner, PlannerParams

RES = 0.25
Z = 10.0
HALF_FOV = 0.2618


def make_map(center=(0.0, 0.0, Z), **kw):
    m = LocalMap3D(RES, (20.0, 20.0, 10.0), memory_time=8.0, max_confidence=3.0, **kw)
    m.recenter(np.array(center))
    return m


def sorted_centers(m):
    c = m.occupied_centers()
    return c[np.lexsort(c.T[::-1])]


def wall_y(m, x, y0, y1, z=Z):
    ys = np.arange(y0, y1 + 0.01, RES)
    m.integrate(np.column_stack([np.full_like(ys, x), ys, np.full_like(ys, z)]), 1.0)


# ------------------------------------------------------------------------------------------ the window moves
@pytest.mark.parametrize('move', [(3.0, 0.0, 0.0), (-3.0, 0.0, 0.0), (0.0, 2.5, 0.0), (0.0, -2.5, 0.0),
                                  (2.0, -2.0, 0.0), (-1.5, 1.5, 0.0), (0.0, 0.0, 1.5), (0.0, 0.0, -1.5),
                                  (1.0, 1.0, 1.0)])
def test_remembered_obstacles_keep_their_world_position_whichever_way_the_vehicle_moves(move):
    m = make_map()
    wall_y(m, 3.0, -2.0, 2.0)
    wall_y(m, 3.0, -2.0, 2.0, z=Z + 1.0)
    before = sorted_centers(m)
    # move in small steps, as the real vehicle does (each recenter shifts whole cells)
    steps = 12
    for i in range(1, steps + 1):
        m.recenter(np.array([0.0, 0.0, Z]) + np.array(move) * i / steps)
    after = sorted_centers(m)
    assert after.shape == before.shape
    assert after == pytest.approx(before)


def test_the_array_shifts_the_opposite_way_to_the_motion_and_the_vehicle_stays_in_the_middle():
    m = make_map()
    wall_y(m, 3.0, 0.0, 0.0)
    index_before = m.world_to_index([3.0, 0.0, Z])
    assert tuple(m.grid.shape) == (80, 80, 40)
    assert np.argmax(m.grid[:, int(index_before[1]), int(index_before[2])]) == index_before[0]
    shift = m.recenter(np.array([2.0, 0.0, Z]))                       # the vehicle moves 2 m to +x
    assert tuple(shift) == (8, 0, 0)                                  # the window moves with it...
    index_after = m.world_to_index([3.0, 0.0, Z])
    assert tuple(index_after - index_before) == (-8, 0, 0)            # ...so the obstacle is 8 cells lower in the array
    assert m.grid[tuple(index_after)] >= m.threshold                  # and it is still there
    assert np.all(np.abs(np.array([2.0, 0.0, Z]) - m.window_center()) <= RES)   # the vehicle is at the center


def test_moving_right_shifts_the_cells_left_in_the_vehicle_frame():
    # "the vehicle moves right, so the occupied cells move left": seen from the vehicle, the obstacle gets farther to the left
    m = make_map()
    wall_y(m, 3.0, 0.0, 0.0)
    obstacle = np.array([3.0, 0.0, Z])
    rel_before = obstacle - np.array([0.0, 0.0, Z])
    m.recenter(np.array([0.0, -2.0, Z]))                              # the vehicle moves 2 m to its right (-y), facing +x
    rel_after = sorted_centers(m)[0] - np.array([0.0, -2.0, Z])
    assert rel_after[1] - rel_before[1] == pytest.approx(2.0, abs=RES)   # the obstacle is now 2 m more to the left (+y)
    assert rel_after[0] == pytest.approx(rel_before[0], abs=RES)


def test_cells_that_leave_the_window_are_dropped_and_counted():
    m = make_map()
    wall_y(m, 9.0, -2.0, 2.0)                                         # near the +x edge of a 20 m window
    occupied = len(m.occupied_centers())
    m.recenter(np.array([-6.0, 0.0, Z]))                              # the window moves away from it
    assert len(m.occupied_centers()) == 0
    assert m.last_dropped == occupied
    m.recenter(np.array([-6.0, 0.0, Z]))
    assert m.last_dropped == 0                                        # no shift, nothing dropped


def test_a_jump_larger_than_the_window_clears_everything_without_breaking():
    m = make_map()
    wall_y(m, 3.0, -2.0, 2.0)
    m.recenter(np.array([500.0, 0.0, Z]))
    assert len(m.occupied_centers()) == 0
    m.integrate([[500.0, 3.0, Z]], 1.0)
    assert m.occupied_centers() == pytest.approx(np.array([[500.125, 3.125, Z + 0.125]]))


def test_sub_cell_motion_does_not_shift_the_window():
    m = make_map()
    for dx in (0.05, 0.09, 0.11):                                     # less than half a cell from the center
        assert not m.recenter(np.array([dx, 0.0, Z])).any()


# ------------------------------------------------------------------ new readings against what the map knows
def cone_front(pos, wall_x):
    """Front cone reading of a flat wall facing the vehicle: the axis ray hits at the perpendicular distance."""
    return wall_x - pos[0]


def observe(m, pos, wall_x):
    here = np.array([pos[0], pos[1], Z])
    m.recenter(here)
    pts, w = cone_arc_points(here, 0.0, cone_front(pos, wall_x), HALF_FOV, RES, 0.75, extent=2.0)
    return m.integrate(pts, 0.6 * w, gain=0.1 * w)


def test_integrate_reports_what_was_already_known():
    m = make_map()
    assert m.integrate([[3.0, 0.0, Z]], 1.0) == IntegrateStats(touched=1, confirmed=0, new=1)
    assert m.integrate([[3.0, 0.0, Z]], 1.0) == IntegrateStats(touched=1, confirmed=1, new=0)
    assert m.integrate([[3.0, 0.0, Z], [4.0, 0.0, Z]], 1.0) == IntegrateStats(touched=2, confirmed=1, new=1)
    assert m.integrate(np.zeros((0, 3))) == IntegrateStats()
    assert m.integrate([[999.0, 0.0, Z]], 1.0) == IntegrateStats()                   # outside the window


def along_the_wall(shape, extent=2.0):
    """Travel 10 m along a wall 8 m away with the front cone; returns (re-seen share of the occupied evidence, map)."""
    m = make_map()
    stats = []
    for i in range(41):                                               # a reading every 0.25 m of travel
        here = np.array([0.0, 0.25 * i, Z])
        m.recenter(here)
        pts, w = cone_arc_points(here, 0.0, 8.0, HALF_FOV, RES, 0.75, extent=extent, shape=shape)
        stats.append(m.integrate(pts, 0.6 * w, gain=0.1 * w))
    settled = stats[10:]                                              # after the first readings
    occupied = sum(s.touched - s.weak for s in settled)
    return sum(s.confirmed for s in settled) / occupied, m


@pytest.mark.parametrize('shape, expected', [('arc', 0.7), ('flat', 0.85)])
def test_travelling_along_a_wall_mostly_re_sees_what_the_map_already_knows(shape, expected):
    re_seen, m = along_the_wall(shape)
    assert re_seen >= expected                                        # the new readings do not change the picture
    occ = m.occupied_centers()
    assert occ[:, 0].min() > 7.7 and occ[:, 0].max() < 8.3            # the occupied cells are the wall, not a bowl in front
    assert occ[:, 1].max() - occ[:, 1].min() > 8.0                    # and the known wall grows with the trip
    assert (m.occupied_points()[:, 3] > 1.0).any()                    # re-seen cells gain confidence, they are not duplicated


def test_a_flat_cone_shape_is_consistent_with_a_flat_wall_and_the_arc_sweeps_a_circle():
    arc, _ = along_the_wall('arc')
    flat, _ = along_the_wall('flat')
    assert flat > arc


def test_weak_tails_are_reported_apart_from_the_occupied_evidence():
    m = make_map()
    here = np.array([0.0, 0.0, Z])
    pts, w = cone_arc_points(here, 0.0, 8.0, HALF_FOV, RES, 0.75, extent=2.0)
    first = m.integrate(pts, 0.6 * w, gain=0.1 * w)
    assert first.weak > 0 and first.touched - first.weak > 0          # a few occupied cells, many weak ones
    assert first.confirmed == 0 and first.re_seen == 0.0              # nothing was known
    occupied_before = len(m.occupied_centers())
    second = m.integrate(pts, 0.6 * w, gain=0.1 * w)
    assert second.confirmed == occupied_before                        # the same reading again: all the occupied cells are re-seen
    assert 0.7 < second.re_seen < 1.0                                 # ...plus a few weak ones that become occupied with the extra evidence
    assert len(m.occupied_centers()) > occupied_before                # the obstacle widens as it keeps being seen
    assert math.isnan(IntegrateStats().re_seen)                       # no data, no ratio


def test_approaching_a_wall_head_on_re_sees_the_axis_but_brings_new_cells_off_axis():
    m = make_map()
    first = observe(m, (0.0, 0.0), wall_x=8.0)
    assert first.confirmed == 0                                       # a new obstacle: nothing was known
    again = observe(m, (1.0, 0.0), wall_x=8.0)                        # 1 m closer: the arc is at another radius
    assert again.confirmed >= 1 and again.new > 0                     # the axis cell is re-seen, the rest of the arc is new


def test_the_map_is_not_matched_to_a_vehicle_that_does_not_move_when_nothing_changes():
    m = make_map()
    observe(m, (0.0, 0.0), wall_x=8.0)
    count = len(m.occupied_centers())
    for _ in range(30):
        s = observe(m, (0.0, 0.0), wall_x=8.0)
    assert s.new == 0 or s.confirmed >= s.touched * 0.5               # stationary: it keeps confirming what it knows
    assert len(m.occupied_centers()) >= count                         # and the known wall only gets bigger (evidence)


# ------------------------------------------------------------------------------- the plan follows the map
def test_the_plan_does_not_depend_on_where_the_window_is():
    # the planner takes world coordinates, so re-centering the window (the array shifting) cannot change the plan
    ys = np.arange(-1.0, 1.01, RES)
    wall = np.column_stack([np.full_like(ys, 9.0), ys, np.full_like(ys, Z)])
    m = make_map()
    m.integrate(wall, 1.0)
    planner = LocalPlanner(PlannerParams())
    first = planner.plan(m.occupied_centers(), (0.0, 0.0, Z), (30.0, 0.0, Z), vel=(2.0, 0.0), t=0.0)
    m.recenter(np.array([1.0, 0.5, Z]))                               # the window follows a vehicle that moved 1 m
    m.recenter(np.array([0.0, 0.0, Z]))                               # and back
    second = LocalPlanner(PlannerParams()).plan(m.occupied_centers(), (0.0, 0.0, Z), (30.0, 0.0, Z), vel=(2.0, 0.0), t=0.0)
    assert first.status == second.status == STATUS_AVOID
    assert first.vel == pytest.approx(second.vel)
    assert first.path == pytest.approx(second.path)


def test_the_plan_is_recomputed_from_the_shifted_map_as_the_vehicle_moves_along_the_obstacle():
    ys = np.arange(-3.0, 3.01, RES)
    wall = np.column_stack([np.full_like(ys, 9.0), ys, np.full_like(ys, Z)])
    m = make_map()
    m.integrate(wall, 1.0)
    planner = LocalPlanner(PlannerParams())
    pos = np.array([0.0, 0.0])
    sides = []
    for _ in range(20):                                               # the vehicle sidesteps along the wall at 2 m/s
        m.recenter(np.array([pos[0], pos[1], Z]))
        r = planner.plan(m.occupied_centers(), (pos[0], pos[1], Z), (30.0, 0.0, Z), vel=(1.0, 1.0), t=0.1 * len(sides))
        sides.append(r.status)
        pos = pos + np.array([0.1, 0.2]) * (1 if r.status == STATUS_AVOID else 0)
    assert STATUS_AVOID in sides                                      # it keeps planning around the remembered wall
