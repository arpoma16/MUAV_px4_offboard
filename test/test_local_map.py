import math

import numpy as np
import pytest

from muav_px4_offboard.core import perception as P
from muav_px4_offboard.core.local_map import LocalMap3D, cone_arc_points

ORIGIN = np.array([0.0, 0.0, 10.0])      # vehicle position (ENU)


def make_map(**kw):
    m = LocalMap3D(resolution=0.25, size=(20.0, 20.0, 10.0), memory_time=kw.pop('memory_time', 8.0))
    m.recenter(ORIGIN)
    return m


def distances(m, yaw=0.0, pos=ORIGIN):
    return m.directional_distances(pos, yaw)


def test_empty_map_sees_nothing():
    assert distances(make_map()) == (P.NO_OBSTACLE,) * 6


@pytest.mark.parametrize('point, index', [
    ([2.0, 0.0, 10.0], 0),       # front
    ([-2.0, 0.0, 10.0], 1),      # back
    ([0.0, 2.0, 10.0], 2),       # left
    ([0.0, -2.0, 10.0], 3),      # right
    ([0.0, 0.0, 12.0], 4),       # up
    ([0.0, 0.0, 8.0], 5),        # down
])
def test_each_direction_is_seen_with_the_right_distance(point, index):
    m = make_map()
    m.integrate([point])
    d = distances(m)
    assert d[index] == pytest.approx(2.0, abs=0.25)
    assert all(v == P.NO_OBSTACLE for i, v in enumerate(d) if i != index)


def test_sectors_follow_the_heading():
    m = make_map()
    m.integrate([[0.0, 2.0, 10.0]])                       # north in ENU
    front, back, left, right, _, _ = distances(m, yaw=math.pi / 2)    # facing north
    assert front == pytest.approx(2.0, abs=0.25) and left == right == back == P.NO_OBSTACLE


def test_no_blind_wedge_between_front_and_left():
    # 30 degrees off the axis at 3 m: invisible to the corridor + 45..135 sectors, not to the map
    m = make_map()
    m.integrate([[3.0 * math.cos(math.radians(30)), 3.0 * math.sin(math.radians(30)), 10.0]])
    assert distances(m)[0] == pytest.approx(3.0, abs=0.3)


def test_obstacle_is_remembered_after_it_leaves_the_view_and_forgotten_later():
    m = make_map(memory_time=8.0)
    m.integrate([[0.0, 2.0, 10.0]])
    m.decay(4.0)
    assert distances(m)[2] == pytest.approx(2.0, abs=0.25)      # still known (confidence ~0.7)
    m.decay(5.0)
    assert distances(m)[2] == P.NO_OBSTACLE                     # ~0.28 < threshold


def test_a_new_hit_refreshes_the_memory():
    m = make_map(memory_time=8.0)
    m.integrate([[0.0, 2.0, 10.0]])
    m.decay(6.0)
    m.integrate([[0.0, 2.0, 10.0]])
    m.decay(6.0)
    assert distances(m)[2] == pytest.approx(2.0, abs=0.25)


def test_cells_keep_their_world_position_when_the_vehicle_moves():
    m = make_map()
    m.integrate([[2.0, 0.0, 10.0]])
    new_pos = np.array([5.0, 3.0, 10.0])
    m.recenter(new_pos)
    # the obstacle is now 3 m behind and 3 m to the right: radial distance sqrt(9 + 9)
    d = m.directional_distances(new_pos, 0.0)
    assert d[1] == pytest.approx(math.hypot(3.0, 3.0), abs=0.4) or d[3] == pytest.approx(math.hypot(3.0, 3.0), abs=0.4)


def test_cells_far_outside_the_window_are_dropped():
    m = make_map()
    m.integrate([[2.0, 0.0, 10.0]])
    m.recenter(np.array([100.0, 0.0, 10.0]))
    assert not (m.grid >= m.threshold).any()


def test_points_on_the_vehicle_are_not_integrated_and_close_cells_are_ignored():
    m = make_map()
    m.integrate([[0.3, 0.0, 10.0]], exclude_center=ORIGIN, exclude_radius=0.5)   # gimbal / legs
    assert not (m.grid >= m.threshold).any()
    m.integrate([[0.3, 0.0, 10.0]])
    assert distances(m)[0] == P.NO_OBSTACLE                                        # inside self_radius at query time


def test_horizontal_sectors_ignore_obstacles_far_above_or_below():
    m = make_map()
    m.integrate([[2.0, 0.0, 13.0], [2.0, 0.0, 7.0]])      # 3 m above / below the vehicle altitude
    assert distances(m)[0] == P.NO_OBSTACLE


def test_yaw_from_quaternion():
    s = math.sin(math.pi / 4.0)
    assert P.yaw_from_quat(0.0, 0.0, s, s) == pytest.approx(math.pi / 2)    # 90 deg about z
    assert P.yaw_from_quat(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0)


def test_occupied_points_carry_the_cell_center_and_confidence():
    m = make_map()
    assert m.occupied_points().shape == (0, 4)
    m.integrate([[2.1, 0.1, 10.1]], value=0.8)
    pts = m.occupied_points()
    assert pts.shape == (1, 4) and pts.dtype == np.float32
    assert pts[0, :3] == pytest.approx([2.125, 0.125, 10.125], abs=1e-6)     # center of the 0.25 m cell
    assert pts[0, 3] == pytest.approx(0.8)


def test_confidence_accumulates_while_the_obstacle_keeps_being_seen():
    m = LocalMap3D(0.25, (20.0, 20.0, 10.0), memory_time=8.0, max_confidence=3.0)
    m.recenter(ORIGIN)
    point = [[0.0, 2.0, 10.0]]
    m.integrate(point, 0.6, gain=0.1)
    assert m.occupied_points()[0, 3] == pytest.approx(0.6)                 # first sighting
    for _ in range(9):
        m.integrate(point, 0.6, gain=0.1)
    assert m.occupied_points()[0, 3] == pytest.approx(1.5)                 # 0.6 + 9 * 0.1
    m.integrate(point * 1, 0.6, gain=10.0)
    assert m.occupied_points()[0, 3] == pytest.approx(3.0)                 # capped at max_confidence


def test_a_longer_sighting_is_remembered_longer():
    def remembered_for(sightings):
        m = LocalMap3D(0.25, (20.0, 20.0, 10.0), memory_time=8.0, max_confidence=3.0)
        m.recenter(ORIGIN)
        for _ in range(sightings):
            m.integrate([[0.0, 2.0, 10.0]], 0.6, gain=0.1)
        t = 0.0
        while distances(m)[2] != P.NO_OBSTACLE and t < 60.0:
            m.decay(0.5)
            t += 0.5
        return t
    glimpse, long_look = remembered_for(1), remembered_for(15)
    assert glimpse == pytest.approx(2.1, abs=0.6)                           # a single cone hit: ~2 s
    assert long_look > 3 * glimpse                                          # seen for ~1.5 s: much longer


def test_a_cell_counts_once_per_call_however_many_points_fall_in_it():
    m = LocalMap3D(0.25, (20.0, 20.0, 10.0), max_confidence=3.0)
    m.recenter(ORIGIN)
    m.integrate([[0.0, 2.0, 10.0]], 0.6, gain=0.1)
    m.integrate([[0.01, 2.01, 10.01]] * 50, 0.6, gain=0.1)                  # 50 points, one cell
    assert m.occupied_points()[0, 3] == pytest.approx(0.7)


def test_default_behaviour_is_unchanged_without_gain():
    m = make_map()
    m.integrate([[0.0, 2.0, 10.0]], 0.8)
    m.integrate([[0.0, 2.0, 10.0]], 0.8)
    assert m.occupied_points()[0, 3] == pytest.approx(0.8)


def test_cone_arc_is_centered_symmetric_gaussian_and_at_the_reading_distance():
    pts, w = cone_arc_points(ORIGIN, 0.0, 8.0, 0.2618, 0.25, 0.5)
    assert len(pts) % 2 == 1 and len(pts) >= 2 * 8.0 * math.sin(0.2618) / 0.25 - 1       # odd, one cell every 0.25 m
    assert np.hypot(pts[:, 0] - ORIGIN[0], pts[:, 1] - ORIGIN[1]) == pytest.approx(8.0)
    assert w[len(w) // 2] == pytest.approx(1.0) and w == pytest.approx(w[::-1])
    assert w[0] == pytest.approx(math.exp(-2.0))                                         # edge of the cone: 2 sigma
    assert np.all(np.diff(w[: len(w) // 2 + 1]) > 0)                                     # rises towards the axis
    assert np.all(pts[:, 2] == ORIGIN[2])


def test_cone_arc_follows_the_cone_axis_and_has_a_single_point_when_it_is_too_close():
    pts, _ = cone_arc_points(ORIGIN, math.pi / 2, 5.0, 0.2618, 0.25)
    assert pts[len(pts) // 2] == pytest.approx([ORIGIN[0], ORIGIN[1] + 5.0, ORIGIN[2]])  # the axis points to +y
    assert len(cone_arc_points(ORIGIN, 0.0, 0.2, 0.2618, 0.25)[0]) == 1


def test_per_point_values_and_gains_are_supported():
    m = make_map()
    m.integrate([[2.0, 0.0, 10.0], [0.0, 2.0, 10.0]], np.array([0.9, 0.3]), gain=np.array([0.0, 0.0]))
    d = distances(m)
    assert d[0] == pytest.approx(2.0, abs=0.25)           # 0.9 >= threshold: occupied
    assert d[2] == P.NO_OBSTACLE                          # 0.3 < threshold: stored but not occupied yet


def test_a_weak_mark_becomes_occupied_after_being_seen_long_enough():
    m = LocalMap3D(0.25, (20.0, 20.0, 10.0), memory_time=8.0, max_confidence=3.0)
    m.recenter(ORIGIN)
    edge = [[0.0, 2.0, 10.0]]
    m.integrate(edge, 0.08, gain=0.0135)                  # the edge of a cone arc
    assert distances(m)[2] == P.NO_OBSTACLE
    for _ in range(40):                                   # ~4 s at 10 Hz
        m.integrate(edge, 0.08, gain=0.0135)
    assert distances(m)[2] == pytest.approx(2.0, abs=0.25)


def test_the_arc_widens_as_the_obstacle_keeps_being_seen():
    m = LocalMap3D(0.25, (20.0, 20.0, 10.0), memory_time=8.0, max_confidence=3.0)
    m.recenter(ORIGIN)
    pts, w = cone_arc_points(ORIGIN, 0.0, 6.0, 0.2618, 0.25, 0.5)

    def occupied_width():
        occ = m.occupied_centers()
        return 0.0 if len(occ) == 0 else float(occ[:, 1].max() - occ[:, 1].min())

    m.integrate(pts, 0.6 * w, gain=0.1 * w)
    first = occupied_width()
    for _ in range(30):                                   # 3 s of detection at 10 Hz
        m.integrate(pts, 0.6 * w, gain=0.1 * w)
    assert 0.0 < first < occupied_width()
    assert occupied_width() > 2.0                         # ends up covering most of the cone


def test_flat_cone_shape_is_a_segment_perpendicular_to_the_axis_at_the_reading_depth():
    pts, w = cone_arc_points(ORIGIN, 0.0, 8.0, 0.2618, 0.25, 0.75, extent=1.0, shape='flat')
    assert pts[:, 0] == pytest.approx(ORIGIN[0] + 8.0)                          # all at depth 8 m: a flat wall
    assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(2 * 8.0 * math.tan(0.2618), abs=0.3)
    assert w[len(w) // 2] == pytest.approx(1.0) and w == pytest.approx(w[::-1])
    arc, _ = cone_arc_points(ORIGIN, 0.0, 8.0, 0.2618, 0.25, 0.75, extent=1.0, shape='arc')
    assert arc[0, 0] < pts[0, 0]                                                # the arc bends back towards the vehicle


def test_flat_cone_shape_follows_the_cone_axis():
    pts, _ = cone_arc_points(ORIGIN, math.pi / 2, 5.0, 0.2618, 0.25, 0.75, shape='flat')
    assert pts[:, 1] == pytest.approx(ORIGIN[1] + 5.0)                          # axis +y: the segment is at y = 5, along x


def test_slice_xy_is_the_top_down_view_of_the_window_at_the_vehicle_height():
    m = make_map()
    m.integrate([[2.0, 1.0, 10.0], [2.0, 1.0, 20.0], [-3.0, -2.0, 10.4]], 1.0)       # the second one is out of the vertical window
    layer = m.slice_xy(10.0, 0.6)
    assert layer.shape == (80, 80)
    assert (layer >= m.threshold).sum() == 2                                        # the two at the vehicle height
    ix, iy, _ = m.world_to_index([2.0, 1.0, 10.0])
    assert layer[ix, iy] == pytest.approx(1.0)
