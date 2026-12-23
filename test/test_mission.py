import math

import pytest

from muav_px4_offboard.core.coordinate_transform import gps_to_ned, local_origin, ned_to_gps
from muav_px4_offboard.core.mission import (
    DEFAULT_HEADING,MAX_WP_ALTITUDE_AGL, FinishAction, Mission, MissionError, YawMode, coerce_finish_action,
    coerce_yaw_mode)

REF = (43.4726, -8.1788, 100.0)


def square(**kw):
    return Mission(waypoints=[[10.0, 0.0, -10.0], [10.0, 10.0, -10.0]], **kw)


def test_empty_mission_is_rejected():
    with pytest.raises(MissionError):
        Mission(waypoints=[])


def test_yaw_is_padded_with_nan():
    m = square(yaw_deg=[45.0])
    assert m.yaw_deg[0] == 45.0 and math.isnan(m.yaw_deg[1])


def test_advance_walks_the_waypoints_and_rewinds_after_the_last():
    m = square()
    assert m.advance() is True and m.index == 1
    assert m.advance() is False and m.index == 0


def test_face_path_heads_to_the_current_waypoint():
    m = square(yaw_mode=YawMode.FACE_PATH)
    assert m.heading((0.0, 0.0)) == pytest.approx(0.0)           # waypoint is north
    m.advance()
    assert m.heading((10.0, 0.0)) == pytest.approx(math.pi / 2)  # waypoint is east


def test_wp_yaw_uses_the_waypoint_yaw_and_falls_back_to_face_path():
    m = square(yaw_mode=YawMode.WP_YAW, yaw_deg=[90.0])
    assert m.heading((0.0, 0.0)) == pytest.approx(math.pi / 2)
    m.advance()  # yaw undefined -> face path
    assert m.heading((10.0, 0.0)) == pytest.approx(math.pi / 2)


def test_fixed_yaw_uses_the_default_heading_and_does_not_control_it_in_free_yaw():
    assert square(yaw_mode=YawMode.FIXED_YAW).heading((0.0, 0.0)) == DEFAULT_HEADING
    assert square(yaw_mode=YawMode.FREE_YAW).controls_heading() is False
    assert square(yaw_mode=YawMode.FACE_PATH).controls_heading() is True


def test_from_geodetic_converts_to_ned_with_agl_altitude():
    # ~111 m north of the reference
    m = Mission.from_geodetic([(REF[0] + 0.001, REF[1], 10.0)], REF)
    assert m.waypoints[0][0] == pytest.approx(111.2, abs=1.0)
    assert m.waypoints[0][1] == pytest.approx(0.0, abs=0.5)
    assert m.waypoints[0][2] == pytest.approx(-10.0)


def test_waypoints_use_the_spherical_projection_of_px4():
    # 0.027 deg along the meridian on PX4's sphere (R = 6371 km). On the WGS84 ellipsoid it is 3.3 m less.
    m = Mission.from_geodetic([(REF[0] + 0.027, REF[1], 10.0)], REF)
    assert m.waypoints[0][0] == pytest.approx(math.radians(0.027) * 6371000.0, abs=0.01)


def test_ned_to_gps_is_the_inverse_of_gps_to_ned():
    lat, lon = ned_to_gps(-2900.0, 1300.0, REF[0], REF[1])
    assert gps_to_ned(lat, lon, 5.0, *REF) == pytest.approx((-2900.0, 1300.0, -5.0), abs=0.001)


class _LocalPosition:
    """VehicleLocalPosition of a vehicle that is 50 m north of the origin of its local frame."""

    x, y, z = 50.0, 0.0, -5.0
    ref_lat, ref_lon, ref_alt = REF

    def __init__(self, xy_global=True):
        self.xy_global = xy_global


def test_waypoints_are_relative_to_the_px4_origin_wherever_the_vehicle_is():
    from muav_px4_offboard.core.mission import mission_from_request
    req = _Req([_Wp(REF[0], REF[1], 10.0)])
    mission, _ = mission_from_request(req, local_origin(_LocalPosition()))
    assert mission.waypoints[0] == pytest.approx([0.0, 0.0, -10.0], abs=0.001)


@pytest.mark.parametrize('local_position', [None, _LocalPosition(xy_global=False)])
def test_a_mission_is_rejected_while_px4_has_no_global_origin(local_position):
    from muav_px4_offboard.core.mission import mission_from_request
    with pytest.raises(MissionError, match='global position'):
        mission_from_request(_Req([_Wp(REF[0], REF[1], 10.0)]), local_origin(local_position))


def test_from_geodetic_rejects_altitudes_out_of_range():
    with pytest.raises(MissionError, match='waypoint 2'):
        Mission.from_geodetic([(REF[0], REF[1], 10.0), (REF[0], REF[1], MAX_WP_ALTITUDE_AGL + 1)], REF)
    with pytest.raises(MissionError):
        Mission.from_geodetic([(REF[0], REF[1], -5.0)], REF)  # below home


def test_coerce_yaw_mode():
    assert coerce_yaw_mode(3) == (YawMode.WP_YAW, True)
    assert coerce_yaw_mode(99) == (YawMode.FACE_PATH, False)


def test_default_mission_is_flyable():
    m = Mission.default()
    assert len(m) == 4 and m.current == [5.0, 0.0, -10.0]


class _Wp:
    def __init__(self, lat, lon, alt):
        self.latitude, self.longitude, self.altitude = lat, lon, alt


class _Arr:
    def __init__(self, data):
        self.data = data


class _Req:
    def __init__(self, waypoints, yaw=None, yaw_mode=1):
        self.waypoint = waypoints
        self.yaw = yaw
        self.yaw_mode = yaw_mode


def test_mission_from_request_builds_mission_and_reports_notes():
    from muav_px4_offboard.core.mission import mission_from_request
    req = _Req([_Wp(REF[0] + 0.001, REF[1], 10.0), _Wp(REF[0] + 0.002, REF[1], 10.0)],
               yaw=_Arr([30.0]), yaw_mode=3)
    mission, notes = mission_from_request(req, REF)
    assert mission.yaw_mode == YawMode.WP_YAW and len(mission) == 2
    assert mission.yaw_deg[0] == 30.0 and math.isnan(mission.yaw_deg[1])
    assert any('sin yaw' in n for n in notes)


def test_mission_from_request_invalid_yaw_mode_is_a_note_not_an_error():
    from muav_px4_offboard.core.mission import mission_from_request
    mission, notes = mission_from_request(_Req([_Wp(REF[0], REF[1], 10.0)], yaw_mode=42), REF)
    assert mission.yaw_mode == YawMode.FACE_PATH and notes


def test_mission_from_request_rejects_an_empty_mission():
    from muav_px4_offboard.core.mission import mission_from_request
    with pytest.raises(MissionError):
        mission_from_request(_Req([]), REF)


# --- finish_action ---------------------------------------------------------------------------------------
@pytest.mark.parametrize('value, expected', [
    (0, FinishAction.HOVER), (1, FinishAction.GO_HOME), (2, FinishAction.AUTO_LANDING),
    (3, FinishAction.GO_TO_FIRST_WAYPOINT), (4, FinishAction.CONTINUE_UNTIL_STOP), (5, FinishAction.VISUAL_LANDING)])
def test_every_finish_action_of_the_gcs_message_is_known(value, expected):
    assert coerce_finish_action(value) == (expected, True)


def test_a_missing_finish_action_goes_home_and_an_unknown_one_is_reported():
    assert coerce_finish_action(None) == (FinishAction.GO_HOME, True)          # a client with no such field
    assert coerce_finish_action(9) == (FinishAction.GO_HOME, False)
    assert coerce_finish_action(-1) == (FinishAction.GO_HOME, False)
    assert Mission(waypoints=[[1.0, 0.0, -5.0]]).finish_action == FinishAction.GO_HOME   # internal missions: as before


class _ReqFinish(_Req):
    def __init__(self, finish_action, **kw):
        super().__init__([_Wp(REF[0] + 0.001, REF[1], 10.0)], **kw)
        self.finish_action = finish_action


def test_mission_from_request_carries_the_finish_action():
    from muav_px4_offboard.core.mission import mission_from_request
    mission, notes = mission_from_request(_ReqFinish(0), REF)
    assert mission.finish_action == FinishAction.HOVER and not any('finish_action' in n for n in notes)
    assert mission_from_request(_ReqFinish(5), REF)[0].finish_action == FinishAction.VISUAL_LANDING


def test_mission_from_request_without_the_field_goes_home_and_a_bad_value_is_a_note():
    from muav_px4_offboard.core.mission import mission_from_request
    mission, notes = mission_from_request(_Req([_Wp(REF[0], REF[1], 10.0)]), REF)            # no finish_action attribute
    assert mission.finish_action == FinishAction.GO_HOME and not any('finish_action' in n for n in notes)
    mission, notes = mission_from_request(_ReqFinish(42), REF)
    assert mission.finish_action == FinishAction.GO_HOME and any('finish_action' in n for n in notes)
