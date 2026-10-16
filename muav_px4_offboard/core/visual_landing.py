"""Visual landing control law (pure python, no ROS).

Ported from vision/vision_landing.py, which is a stand-alone test node (it arms, climbs and descends on its own and
publishes its own OFFBOARD setpoints, so it cannot run next to the behavior tree). What is reused here is its control
law: the ArUco marker seen by a DOWNWARD camera gives the error to null while descending at a constant rate, and the
vehicle lands once it is low and centered. Conventions, as in that node:

* ``aruco_estimated/pose`` is the marker in the camera optical frame (X image-right, Y image-down, Z along the boresight),
  with the camera rigidly mounted pointing along body-down (a gimbal pointing straight down and aligned with the body
  does the same). That gives the body (FRD) error: forward = -y_cam, right = x_cam.
* The marker's rotation about the boresight is the vehicle-to-marker heading error.
* NED: positive down, yaw clockwise from north.
"""

import math
from dataclasses import dataclass


@dataclass
class VisualLandingParams:
    descent_speed: float = 0.5       # m/s, constant descent while centering
    xy_kp: float = 0.8               # 1/s, marker error (m) -> horizontal velocity (m/s)
    max_xy_speed: float = 1.0        # m/s, clamp of that velocity
    centered_tolerance: float = 0.15 # m, horizontal error considered centered
    land_height: float = 0.6         # m AGL, final NAV_LAND once below this and centered
    yaw_kp: float = 1.0              # rad of yaw lead per rad of marker heading error
    max_yaw_lead: float = 0.5        # rad, how far ahead of the current heading the yaw setpoint is put


@dataclass
class VisualLandingCommand:
    vel_ned: tuple                   # (north, east, down) m/s
    yaw: float                       # rad, absolute yaw setpoint (NED)
    land_now: bool                   # low and centered: hand over to NAV_LAND


def marker_error_from_camera(cam_x: float, cam_y: float):
    """Marker position in the camera frame -> (forward, right) error in the body frame, metres."""
    return -cam_y, cam_x


def marker_heading_error(qx: float, qy: float, qz: float, qw: float) -> float:
    """Yaw of the marker about the camera boresight = vehicle-to-marker heading error, rad."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def body_to_ned(forward: float, right: float, heading: float):
    """Rotate a body-frame (forward, right) vector to (north, east) given the heading."""
    return (forward * math.cos(heading) - right * math.sin(heading),
            forward * math.sin(heading) + right * math.cos(heading))


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def descent_command(err_forward: float, err_right: float, heading_err: float, heading: float, agl: float,
                    p: VisualLandingParams = None) -> VisualLandingCommand:
    """Velocity that centers the vehicle over the marker while it descends, and whether to land now."""
    p = p or VisualLandingParams()
    v_forward = _clamp(p.xy_kp * err_forward, p.max_xy_speed)
    v_right = _clamp(p.xy_kp * err_right, p.max_xy_speed)
    v_north, v_east = body_to_ned(v_forward, v_right, heading)
    lead = _clamp(p.yaw_kp * heading_err, p.max_yaw_lead)
    yaw = (heading + lead + math.pi) % (2.0 * math.pi) - math.pi
    land_now = agl <= p.land_height and math.hypot(err_forward, err_right) <= p.centered_tolerance
    return VisualLandingCommand((v_north, v_east, p.descent_speed), yaw, land_now)
