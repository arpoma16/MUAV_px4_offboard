"""Reactive obstacle avoidance from the six distance cones of ObstacleInfo.

Pure python (no ROS) so it can be unit-tested without Gazebo.

Conventions:
- Positions are NED (north, east) in meters; heading is the vehicle yaw in rad from north.
- Sensors are named in the body frame of ObstacleInfo (FLU): front=+X, left=+Y, back=-X, right=-Y.
- ``distances`` maps a side name to the minimum distance seen by its cone (math.inf = nothing seen).
"""

import math
from dataclasses import dataclass

HORIZONTAL_SIDES = ('front', 'left', 'back', 'right')


@dataclass
class AvoidanceParams:
    d_safe: float = 3.0    # engage when the obstacle ahead is closer than this (m)
    d_clear: float = 4.0   # release once it is farther than this (m); > d_safe for hysteresis
    d_step: float = 2.0    # lateral distance of each sidestep setpoint (m)


@dataclass
class AvoidanceState:
    engaged: bool = False
    side: int = 0          # +1 sidestep to the left of the travel direction, -1 to the right


@dataclass
class AvoidanceCommand:
    north: float
    east: float
    blocked: bool = False  # both lateral sides are closed: hold position


def sensor_for_body_angle(angle: float) -> str:
    """Horizontal sensor looking towards a direction given as angle in the body frame (0=front, +pi/2=left)."""
    a = math.atan2(math.sin(angle), math.cos(angle))
    if abs(a) <= math.pi / 4:
        return 'front'
    if abs(a) >= 3 * math.pi / 4:
        return 'back'
    return 'left' if a > 0 else 'right'


def compute_avoidance(distances, pos_ne, target_ne, heading, params: AvoidanceParams,
                      state: AvoidanceState):
    """Return an AvoidanceCommand to sidestep, or None when the path to the target is free.

    Mutates ``state`` (engaged / chosen side) to keep the maneuver stable between ticks.
    """
    dn = target_ne[0] - pos_ne[0]
    de = target_ne[1] - pos_ne[1]
    dist_target = math.hypot(dn, de)
    if dist_target < 1e-3:
        state.engaged = False
        state.side = 0
        return None
    tn, te = dn / dist_target, de / dist_target

    # Direction of travel expressed in the body frame -> which cone looks where we are going.
    fwd = (math.cos(heading), math.sin(heading))
    left = (math.sin(heading), -math.cos(heading))
    theta = math.atan2(tn * left[0] + te * left[1], tn * fwd[0] + te * fwd[1])
    ahead = sensor_for_body_angle(theta)
    left_sensor = sensor_for_body_angle(theta + math.pi / 2)
    right_sensor = sensor_for_body_angle(theta - math.pi / 2)

    d_ahead = distances.get(ahead, math.inf)
    # An obstacle beyond the target is not in the way.
    relevant = d_ahead < dist_target

    if not state.engaged:
        if not (relevant and d_ahead < params.d_safe):
            return None
        d_left = distances.get(left_sensor, math.inf)
        d_right = distances.get(right_sensor, math.inf)
        state.side = 1 if d_left >= d_right else -1
        state.engaged = True
    else:
        # The cone facing the obstacle we are dodging must also be free, or we would clip its corner
        # as soon as the cone ahead stops seeing it.
        facing_obstacle = right_sensor if state.side > 0 else left_sensor
        ahead_clear = (not relevant) or d_ahead > params.d_clear
        if ahead_clear and distances.get(facing_obstacle, math.inf) > params.d_safe:
            state.engaged = False
            state.side = 0
            return None

    side_sensor = left_sensor if state.side > 0 else right_sensor
    if distances.get(side_sensor, math.inf) < params.d_safe:
        other_sensor = right_sensor if state.side > 0 else left_sensor
        if distances.get(other_sensor, math.inf) < params.d_safe:
            return AvoidanceCommand(pos_ne[0], pos_ne[1], blocked=True)
        state.side = -state.side

    # Left of the travel direction in NED is (te, -tn).
    return AvoidanceCommand(
        pos_ne[0] + params.d_step * state.side * te,
        pos_ne[1] - params.d_step * state.side * tn,
    )
