import math

import numpy as np
import pytest

from muav_px4_offboard.core import perception as P

HALF_VFOV = 0.1221


def test_activation_distance_matches_the_spec_formula():
    # d_activa = d_seg + v*t + v^2/(2a)  with t=0.3, a=2.0, d_seg=1.5
    assert P.activation_distance(0.0, 0.3, 2.0, 1.5) == pytest.approx(1.5)
    assert P.activation_distance(5.0, 0.3, 2.0, 1.5) == pytest.approx(1.5 + 1.5 + 6.25)
    assert P.activation_distance(-5.0, 0.3, 2.0, 1.5) == pytest.approx(9.25)   # speed is a magnitude


def test_cone_reading_that_is_the_ground_is_discarded_on_the_floor():
    # The log showed 1.78 m on every side with the drone on the ground (sensor ~0.24 m up)
    assert P.cone_without_ground(1.78, 0.24, 0.0, HALF_VFOV) == P.NO_OBSTACLE


def test_cone_reading_in_the_air_is_kept():
    assert P.cone_without_ground(3.0, 10.0, 0.0, HALF_VFOV) == 3.0


def test_nose_down_pitch_makes_the_cone_hit_the_ground_sooner():
    h = 2.0
    ground_level = (h - 0.35) / math.sin(HALF_VFOV)           # ~13.5 m, beyond a 10 m sensor
    assert P.cone_without_ground(9.0, h, 0.0, HALF_VFOV) == 9.0
    pitch_down = math.radians(-20.0)
    assert P.cone_without_ground(9.0, h, pitch_down, HALF_VFOV) == P.NO_OBSTACLE
    assert ground_level > 10.0


def test_a_closer_obstacle_is_kept_even_when_the_ground_would_be_seen_farther():
    assert P.cone_without_ground(1.0, 2.0, math.radians(-20.0), HALF_VFOV) == 1.0


def test_inf_reading_means_no_obstacle():
    assert P.cone_without_ground(math.inf, 10.0, 0.0, HALF_VFOV) == P.NO_OBSTACLE


def test_filter_drops_ground_points_and_points_outside_the_flight_corridor():
    body = np.array([[4.0, 0.0, 0.0],    # wall at drone height
                     [3.0, 0.0, -9.9],   # ground (z_world 0.1 < 0.35)
                     [5.0, 0.0, 3.0]])   # 3 m above the drone: outside +-0.5 m
    z_world = np.array([10.0, 0.1, 13.0])
    kept = P.filter_points(body, z_world, z_ground=0.0, z_drone=10.0, margin=0.35, band=0.5)
    assert kept.tolist() == [[4.0, 0.0, 0.0]]


def test_filter_without_corridor_only_removes_the_ground():
    body = np.array([[4.0, 0.0, 0.0], [3.0, 0.0, -9.9]])
    kept = P.filter_points(body, np.array([10.0, 0.1]), z_ground=0.0, z_drone=None)
    assert len(kept) == 1


def test_frontal_distance_uses_the_corridor_in_front():
    pts = np.array([[8.0, 0.2, 0.0], [5.0, 0.5, 0.0], [3.0, 3.0, 0.0], [-2.0, 0.0, 0.0]])
    assert P.frontal_distance(pts, half_width=1.0) == 5.0       # (3, 3) is outside the corridor, -2 is behind
    assert P.frontal_distance(np.empty((0, 3))) == P.NO_OBSTACLE


def test_lateral_distances_split_left_and_right():
    pts = np.array([[0.0, 4.0, 0.0],     # left, 90 deg
                    [0.0, -2.5, 0.0],    # right
                    [6.0, 0.5, 0.0]])    # almost frontal: in neither sector
    left, right = P.lateral_distances(pts)
    assert left == pytest.approx(4.0) and right == pytest.approx(2.5)


def test_transform_points_applies_rotation_then_translation():
    # 90 deg yaw: child x axis points along parent +y
    q = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    out = P.transform_points([[1.0, 0.0, 0.0]], (10.0, 0.0, 2.0), q)
    assert out[0] == pytest.approx([10.0, 1.0, 2.0])


def test_down_cone_ignores_the_ground_and_keeps_obstacles_below():
    assert P.down_without_ground(math.inf, 10.0, 0.0) == P.NO_OBSTACLE
    assert P.down_without_ground(10.0, 10.0, 0.0) == P.NO_OBSTACLE          # the ground itself
    assert P.down_without_ground(11.5, 10.0, math.radians(30.0)) == P.NO_OBSTACLE   # ground, tilted (10/cos30)
    assert P.down_without_ground(10.4, 10.0, math.radians(30.0)) == 10.4             # shorter than the ground
    assert P.down_without_ground(2.0, 10.0, 0.0) == 2.0                    # something under the vehicle


def test_rear_distance_only_sees_the_rear_sector():
    pts = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-3.0, 0.5, 0.0], [-1.5, -0.2, 0.0]])
    assert P.rear_distance(pts) == pytest.approx(math.hypot(1.5, 0.2))
    assert P.rear_distance(np.array([[2.0, 0.0, 0.0]])) == P.NO_OBSTACLE
