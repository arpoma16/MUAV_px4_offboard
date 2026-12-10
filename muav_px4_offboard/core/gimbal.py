"""Gimbal helpers (pure python, no ROS): read the attitude PX4 reports and build the commands that point it.

PX4 only exports ``gimbal_device_attitude_status`` over DDS (not the manager status), so that topic is how the mission knows
the gimbal exists and whether it is moving. The attitude is read in the WORLD frame: pitch against the horizon and yaw from
north (NED), so turning the vehicle does not change what the gimbal reports while it keeps pointing the same way. If the
report says the yaw is in the vehicle frame (``DEVICE_FLAGS_YAW_IN_VEHICLE_FRAME``) the heading is added.

Pointing straight down makes the Euler yaw undefined (gimbal lock), so the yaw is taken from the horizontal projection of
the gimbal axes: the boresight (x) while it is mostly horizontal, and the opposite of the gimbal z axis when it points down.
Both give the direction the top of the image faces, which is the "forward" of the downward camera.
"""

import math
from dataclasses import dataclass

DEVICE_FLAGS_YAW_IN_VEHICLE_FRAME = 32          # px4_msgs/GimbalDeviceAttitudeStatus
GIMBAL_MANAGER_FLAGS_YAW_LOCK = 16              # DO_GIMBAL_MANAGER_PITCHYAW param5: yaw fixed in the world

GIMBAL_MANAGER_FLAGS_YAW_IN_VEHICLE_FRAME = 32  # DO_GIMBAL_MANAGER_PITCHYAW param5: yaw relative to the vehicle heading
GIMBAL_MANAGER_FLAGS_YAW_IN_EARTH_FRAME = 64    # ... relative to north

DOWN_PITCH_DEG = -90.0


@dataclass
class GimbalParams:
    pitch_tol_deg: float = 5.0         # deg, how far from straight down still counts as pointing down
    yaw_tol_deg: float = 5.0           # deg, how far from the vehicle heading still counts as aligned
    moving_rate: float = 0.05          # rad/s, angular speed above which the gimbal is moving
    yaw_flags: int = GIMBAL_MANAGER_FLAGS_YAW_LOCK    # param5 of the pitch/yaw command


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def attitude(q, flags: int, heading: float):
    """(pitch, yaw) of the gimbal in the world frame, rad. ``q`` is [w, x, y, z]; ``heading`` is the vehicle yaw."""
    w, x, y, z = (float(v) for v in q)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-6:
        return 0.0, 0.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - x * z))))
    ax = (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z))                 # horizontal part of the boresight
    az = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x))                       # ... and of the gimbal z axis
    if math.hypot(*ax) >= math.hypot(*az):
        yaw = math.atan2(ax[1], ax[0])
    else:
        yaw = math.atan2(-az[1], -az[0])
    if flags & DEVICE_FLAGS_YAW_IN_VEHICLE_FRAME:
        yaw = wrap_pi(yaw + heading)
    return pitch, yaw


def is_moving(wx: float, wy: float, wz: float, p: GimbalParams = None) -> bool:
    p = p or GimbalParams()
    return math.sqrt(wx * wx + wy * wy + wz * wz) > p.moving_rate


def points_down(pitch: float, p: GimbalParams = None) -> bool:
    p = p or GimbalParams()
    return abs(math.degrees(pitch) - DOWN_PITCH_DEG) <= p.pitch_tol_deg


def yaw_aligned(yaw: float, heading: float, p: GimbalParams = None) -> bool:
    p = p or GimbalParams()
    return abs(math.degrees(wrap_pi(yaw - heading))) <= p.yaw_tol_deg


def aligned_down(pitch: float, yaw: float, heading: float, p: GimbalParams = None) -> bool:
    """Pointing straight down with the top of the image facing where the vehicle faces."""
    return points_down(pitch, p) and yaw_aligned(yaw, heading, p)


# --- commands (VehicleCommand params) --------------------------------------------------------------
def configure_params() -> dict:
    """DO_GIMBAL_MANAGER_CONFIGURE (1001): this component takes the primary control (-2 = the sender itself)."""
    return {'param1': -2.0, 'param2': -2.0, 'param3': -1.0, 'param4': -1.0, 'param7': 0.0}


def command_yaw_deg(heading_deg: float, flags: int) -> float:
    """Yaw to command so the top of the image faces the vehicle heading.

    World frame (YAW_LOCK / YAW_IN_EARTH_FRAME): the heading itself. Vehicle frame (YAW_IN_VEHICLE_FRAME, or no frame flag at
    all): 0, since the yaw is already relative to the heading; sending the heading there would turn the gimbal by that much.
    """
    vehicle = bool(flags & GIMBAL_MANAGER_FLAGS_YAW_IN_VEHICLE_FRAME)
    world = bool(flags & (GIMBAL_MANAGER_FLAGS_YAW_LOCK | GIMBAL_MANAGER_FLAGS_YAW_IN_EARTH_FRAME))
    return float(heading_deg) if world and not vehicle else 0.0


def pitchyaw_params(pitch_deg: float, yaw_deg: float, flags: int = GIMBAL_MANAGER_FLAGS_YAW_LOCK) -> dict:
    """DO_GIMBAL_MANAGER_PITCHYAW (1000): angles in degrees, NaN rates (ignored), flags in param5."""
    return {'param1': float(pitch_deg), 'param2': float(yaw_deg), 'param3': math.nan, 'param4': math.nan,
            'param5': float(flags), 'param7': 0.0}
