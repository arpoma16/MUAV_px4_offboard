import math

import pytest

from muav_px4_offboard.core import gimbal as G


def quat(yaw=0.0, pitch=0.0, roll=0.0):
    """[w, x, y, z] of the ZYX rotation (yaw about down, then pitch about right, then roll about forward)."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


@pytest.mark.parametrize('yaw', [0.0, 0.7, -2.0, math.pi - 0.1])
@pytest.mark.parametrize('pitch', [0.0, -0.4, math.radians(-60.0), math.radians(20.0)])
def test_attitude_recovers_the_world_pitch_and_yaw(yaw, pitch):
    got_pitch, got_yaw = G.attitude(quat(yaw, pitch), 0, heading=1.234)         # heading is ignored in the world frame
    assert got_pitch == pytest.approx(pitch, abs=1e-6)
    assert G.wrap_pi(got_yaw - yaw) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('yaw', [0.0, 0.7, -2.0, 3.0])
def test_the_yaw_is_defined_when_pointing_straight_down(yaw):
    pitch, got_yaw = G.attitude(quat(yaw, -math.pi / 2), 0, heading=0.0)        # Euler yaw is degenerate here
    assert math.degrees(pitch) == pytest.approx(-90.0, abs=1e-4)
    assert G.wrap_pi(got_yaw - yaw) == pytest.approx(0.0, abs=1e-4)


def test_the_yaw_is_added_to_the_heading_when_reported_in_the_vehicle_frame():
    _, yaw = G.attitude(quat(0.3, -1.0), G.DEVICE_FLAGS_YAW_IN_VEHICLE_FRAME, heading=1.0)
    assert yaw == pytest.approx(1.3, abs=1e-6)


def test_rotating_the_vehicle_does_not_change_a_world_frame_report():
    q = quat(0.5, -math.pi / 2)
    assert G.attitude(q, 0, heading=0.0) == G.attitude(q, 0, heading=2.0)


def test_aligned_down_needs_the_pitch_and_the_yaw():
    p = G.GimbalParams(pitch_tol_deg=5.0, yaw_tol_deg=5.0)
    down = math.radians(-90.0)
    assert G.aligned_down(down, 1.0, 1.0, p)
    assert G.aligned_down(down + math.radians(4.0), 1.0 + math.radians(4.0), 1.0, p)
    assert not G.aligned_down(math.radians(-45.0), 1.0, 1.0, p)                 # not pointing down
    assert not G.aligned_down(down, 1.0 + math.radians(20.0), 1.0, p)           # the vehicle faces elsewhere
    assert G.aligned_down(down, math.pi - 0.01, -math.pi + 0.01, p)             # across the +-pi wrap


def test_moving_is_the_angular_speed_over_a_threshold():
    p = G.GimbalParams(moving_rate=0.05)
    assert not G.is_moving(0.0, 0.0, 0.01, p)
    assert G.is_moving(0.0, 0.1, 0.0, p)
    assert G.is_moving(0.04, 0.04, 0.04, p)


def test_command_params_match_the_documented_commands():
    cfg = G.configure_params()
    assert (cfg['param1'], cfg['param2'], cfg['param3'], cfg['param4']) == (-2.0, -2.0, -1.0, -1.0)
    cmd = G.pitchyaw_params(-90.0, 45.0)
    assert cmd['param1'] == -90.0 and cmd['param2'] == 45.0 and cmd['param5'] == 16.0
    assert math.isnan(cmd['param3']) and math.isnan(cmd['param4'])


@pytest.mark.parametrize('flags', [G.GIMBAL_MANAGER_FLAGS_YAW_LOCK, G.GIMBAL_MANAGER_FLAGS_YAW_IN_EARTH_FRAME,
                                   G.GIMBAL_MANAGER_FLAGS_YAW_LOCK | G.GIMBAL_MANAGER_FLAGS_YAW_IN_EARTH_FRAME])
def test_the_commanded_yaw_is_the_heading_in_the_world_frame(flags):
    assert G.command_yaw_deg(37.0, flags) == 37.0


@pytest.mark.parametrize('flags', [0, G.GIMBAL_MANAGER_FLAGS_YAW_IN_VEHICLE_FRAME,
                                   G.GIMBAL_MANAGER_FLAGS_YAW_LOCK | G.GIMBAL_MANAGER_FLAGS_YAW_IN_VEHICLE_FRAME])
def test_the_commanded_yaw_is_zero_in_the_vehicle_frame(flags):
    assert G.command_yaw_deg(37.0, flags) == 0.0
