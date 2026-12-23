"""Mission model: waypoints in NED, per-waypoint yaw and progress through them.

Pure python (no ROS) so it can be shared by the FSM and the behavior-tree nodes and unit-tested alone.
Conventions: positions are NED (north, east, down) in meters, yaw in degrees as received from the GCS,
headings returned in radians from north.
"""

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum

from muav_px4_offboard.core.coordinate_transform import gps_to_ned

# Sanity bounds for a waypoint's NED down component (meters, positive = below home).
# A waypoint outside this range is almost certainly a bad altitude reference
# (e.g. AGL/MSL mismatch) rather than a real flight target, so it gets rejected
# at mission-load time instead of silently flying the vehicle into the ground.
MAX_WP_ALTITUDE_AGL = 120.0   # highest allowed climb above home (down <= -MAX_WP_ALTITUDE_AGL is rejected)
MIN_WP_ALTITUDE_AGL = 0.5     # tolerance below home level (down > MIN_WP_ALTITUDE_AGL is rejected)

DEFAULT_HEADING = 1.57079     # rad, used when the yaw mode does not define a heading


class YawMode(Enum):
    """How the heading is chosen while flying the mission."""
    FIXED_YAW = 0
    FACE_PATH = 1
    FREE_YAW = 2
    WP_YAW = 3


class FinishAction(IntEnum):
    """What the vehicle does when the last waypoint is done (``finish_action`` of the GCS Mission message)."""
    HOVER = 0                       # MISSION_FINISHED_NO_ACTION: hover at the last waypoint
    GO_HOME = 1                     # return to home and land
    AUTO_LANDING = 2                # land at the last waypoint
    GO_TO_FIRST_WAYPOINT = 3        # fly back to waypoint 0 and hover there
    CONTINUE_UNTIL_STOP = 4         # start over from waypoint 0, again and again, until a stop is requested
    VISUAL_LANDING = 5              # land at the last waypoint guided by the downward camera (ArUco marker)


class MissionError(ValueError):
    """The mission cannot be flown; the message says why."""


def coerce_yaw_mode(value, default: YawMode = YawMode.FACE_PATH):
    """Return (YawMode, valid). An unknown value falls back to ``default`` with valid=False."""
    try:
        return YawMode(value), True
    except ValueError:
        return default, False


def coerce_finish_action(value, default: FinishAction = FinishAction.GO_HOME):
    """Return (FinishAction, valid). ``None`` (the client has no such field) and unknown values give ``default``;
    only an unknown value is reported as invalid."""
    if value is None:
        return default, True
    try:
        return FinishAction(int(value)), True
    except ValueError:
        return default, False


@dataclass
class Mission:
    waypoints: list                      # [[north, east, down], ...]
    yaw_deg: list = field(default_factory=list)   # one per waypoint, NaN = not defined
    yaw_mode: YawMode = YawMode.FACE_PATH
    index: int = 0
    finish_action: FinishAction = FinishAction.GO_HOME

    def __post_init__(self):
        if not self.waypoints:
            raise MissionError('a mission needs at least one waypoint')
        # Pad/trim so yaw_deg always lines up with waypoints
        padded = list(self.yaw_deg)[:len(self.waypoints)]
        padded += [math.nan] * (len(self.waypoints) - len(padded))
        self.yaw_deg = padded

    @classmethod
    def default(cls) -> 'Mission':
        """Small square flown when no mission was loaded."""
        return cls(
            waypoints=[[5.0, 0.0, -10.0], [5.0, 5.0, -10.0], [0.0, 5.0, -10.0], [0.0, 0.0, -10.0]],
            yaw_deg=[0.0, 0.0, 0.0, 0.0],
        )

    @classmethod
    def from_geodetic(cls, waypoints_llh, ref_llh, yaw_deg=None, yaw_mode: YawMode = YawMode.FACE_PATH,
                      finish_action: FinishAction = FinishAction.GO_HOME) -> 'Mission':
        """Build a mission from (lat, lon, altitude_agl) tuples relative to ``ref_llh``.

        Raises MissionError (naming the offending waypoint) if the altitude is out of the safe range.
        """
        waypoints = []
        for i, (lat, lon, alt) in enumerate(waypoints_llh):
            ned = gps_to_ned(lat, lon, alt, ref_llh[0], ref_llh[1], ref_llh[2])
            down = ned[2]
            if down > MIN_WP_ALTITUDE_AGL or down < -MAX_WP_ALTITUDE_AGL:
                raise MissionError(
                    f'waypoint {i + 1} rejected: altitude AGL={alt:.2f}m gives NED down={down:.2f}m, '
                    f'outside the safe range [-{MAX_WP_ALTITUDE_AGL}, {MIN_WP_ALTITUDE_AGL}]')
            waypoints.append(list(ned))
        return cls(waypoints=waypoints, yaw_deg=list(yaw_deg or []), yaw_mode=yaw_mode, finish_action=finish_action)

    def __len__(self) -> int:
        return len(self.waypoints)

    @property
    def current(self) -> list:
        return self.waypoints[self.index]

    def advance(self) -> bool:
        """Move to the next waypoint. Returns False (and rewinds to the first) after the last one."""
        if self.index < len(self.waypoints) - 1:
            self.index += 1
            return True
        self.index = 0
        return False

    def reset(self) -> None:
        self.index = 0

    def heading(self, pos_ne) -> float:
        """Heading (rad from north) to use while flying to the current waypoint from ``pos_ne``."""
        if self.yaw_mode == YawMode.FACE_PATH or (
                self.yaw_mode == YawMode.WP_YAW and math.isnan(self.yaw_deg[self.index])):
            n, e, _ = self.current
            return math.atan2(e - pos_ne[1], n - pos_ne[0])
        if self.yaw_mode == YawMode.WP_YAW:
            return math.radians(self.yaw_deg[self.index])
        return DEFAULT_HEADING

    def controls_heading(self) -> bool:
        """True when the vehicle yaw should follow ``heading()`` (otherwise PX4 keeps its own)."""
        return self.yaw_mode in (YawMode.FACE_PATH, YawMode.WP_YAW)


def mission_from_request(req, ref_llh):
    """Build a Mission from a LoadMission request body (duck-typed: waypoint[], yaw, yaw_mode).

    ``ref_llh`` is the origin of PX4's local frame (``local_origin``), None while PX4 has no global position.
    Returns (mission, notes) where ``notes`` are human-readable warnings; raises MissionError if rejected.
    """
    if ref_llh is None:
        raise MissionError('PX4 has no global position yet (xy_global), the waypoints cannot be placed')
    notes = []
    yaw_mode, valid = coerce_yaw_mode(getattr(req, 'yaw_mode', None))
    if not valid:
        notes.append(f'yaw_mode invalido o no especificado, usando {yaw_mode.name} por defecto')

    yaw = getattr(req, 'yaw', None)
    yaw_deg = list(yaw.data) if yaw is not None else []
    waypoints = [(wp.latitude, wp.longitude, wp.altitude) for wp in req.waypoint]
    if 0 < len(yaw_deg) < len(waypoints):
        notes.append('hay waypoints sin yaw definido, se usara el modo de yaw por defecto')

    raw_finish = getattr(req, 'finish_action', None)
    finish_action, valid = coerce_finish_action(raw_finish)
    if not valid:
        notes.append(f'finish_action {raw_finish} invalido, usando {finish_action.name} por defecto')

    return Mission.from_geodetic(waypoints, ref_llh, yaw_deg=yaw_deg, yaw_mode=yaw_mode,
                                 finish_action=finish_action), notes
