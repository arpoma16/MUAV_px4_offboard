import math

import pytest

from muav_px4_offboard.core.visual_landing import (
    VisualLandingParams, body_to_ned, descent_command, marker_error_from_camera, marker_heading_error)


def test_camera_frame_to_body_error():
    # camera optical frame of a nadir camera: x image-right, y image-down. A marker at the top of the image (y < 0)
    # is in front of the vehicle, one at the right of the image (x > 0) is to its right
    assert marker_error_from_camera(0.0, -1.0) == (1.0, 0.0)
    assert marker_error_from_camera(2.0, 0.0) == (-0.0, 2.0)


def test_marker_heading_error_is_the_rotation_about_the_boresight():
    s = math.sin(0.2)
    assert marker_heading_error(0.0, 0.0, s, math.cos(0.2)) == pytest.approx(0.4)      # quaternion of 0.4 rad about z
    assert marker_heading_error(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0)


def test_body_to_ned_follows_the_heading():
    assert body_to_ned(1.0, 0.0, 0.0) == pytest.approx((1.0, 0.0))                    # facing north: forward is north
    assert body_to_ned(1.0, 0.0, math.pi / 2) == pytest.approx((0.0, 1.0))            # facing east: forward is east
    assert body_to_ned(0.0, 1.0, 0.0) == pytest.approx((0.0, 1.0))                    # facing north: right is east


def test_it_moves_towards_the_marker_while_descending():
    cmd = descent_command(1.0, -0.5, 0.0, 0.0, agl=5.0)                               # marker 1 m ahead, 0.5 m to the left
    vn, ve, vd = cmd.vel_ned
    assert vn > 0.0 and ve < 0.0 and vd == pytest.approx(0.5) and not cmd.land_now


def test_horizontal_speed_is_clamped_and_yaw_leads_the_heading_by_a_limited_angle():
    p = VisualLandingParams(max_xy_speed=1.0, max_yaw_lead=0.5)
    cmd = descent_command(50.0, 0.0, 3.0, 0.2, agl=5.0, p=p)
    assert math.hypot(cmd.vel_ned[0], cmd.vel_ned[1]) == pytest.approx(1.0)           # clamped (split north/east by the heading)
    assert cmd.yaw == pytest.approx(0.7)                                              # heading 0.2 + the 0.5 rad lead cap
    assert descent_command(0.0, 0.0, -0.2, 0.0, agl=5.0).yaw == pytest.approx(-0.2)   # small error: proportional


def test_it_lands_only_when_low_and_centered():
    assert descent_command(0.05, 0.05, 0.0, 0.0, agl=0.5).land_now                     # low and centered
    assert not descent_command(0.5, 0.0, 0.0, 0.0, agl=0.5).land_now                  # low but off-center
    assert not descent_command(0.0, 0.0, 0.0, 0.0, agl=3.0).land_now                  # centered but high
