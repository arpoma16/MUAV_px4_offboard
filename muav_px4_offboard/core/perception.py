"""Obstacle perception math: dynamic activation distance and ground-aware distance extraction.

Pure python/numpy (no ROS) so the filters can be unit-tested with synthetic points.
Body frame is FLU (x forward, y left, z up); the world/odom frame is ENU (z up).
"""

import math

import numpy as np

NO_OBSTACLE = 999.0


def braking_distance(v: float, t_reaccion: float, a_max: float) -> float:
    """d_frenado(v) = v * t_reaccion + v^2 / (2 * a_max)."""
    v = abs(v)
    return v * t_reaccion + v * v / (2.0 * a_max)


def activation_distance(v: float, t_reaccion: float, a_max: float, d_seguridad: float) -> float:
    """d_activa(v) = d_seguridad + d_frenado(v)."""
    return d_seguridad + braking_distance(v, t_reaccion, a_max)


def cone_without_ground(distance: float, height_agl: float, pitch: float, half_vfov: float,
                        margin: float = 0.35) -> float:
    """Discard a cone reading that is most likely the ground.

    The lowest ray of the cone points ``half_vfov`` below the horizon, plus the nose-down pitch
    (pitch < 0 is nose down). A reading that reaches the ground (up to ``margin`` above it) is dropped.
    Returns the distance, or NO_OBSTACLE when it is filtered or nothing was seen.
    """
    if not math.isfinite(distance):
        return NO_OBSTACLE
    usable = height_agl - margin
    if usable <= 0.0:
        return NO_OBSTACLE  # the sensor is inside the ground margin: its lower rays only see the floor
    sin_down = math.sin(half_vfov + max(0.0, -pitch))
    ground_range = usable / sin_down if sin_down > 1e-6 else math.inf
    return NO_OBSTACLE if distance >= ground_range else distance


def down_without_ground(distance: float, height_agl: float, pitch: float, margin: float = 0.35) -> float:
    """Keep a downward cone reading only if it is an obstacle below the vehicle, not the ground.

    Over flat ground the downward ray reads about ``height_agl / cos(pitch)``. A reading clearly shorter
    than that (by more than ``margin``) is something between the vehicle and the ground.
    Returns the distance, or NO_OBSTACLE when it is the ground or nothing was seen.
    """
    if not math.isfinite(distance):
        return NO_OBSTACLE
    ground_range = max(height_agl, 0.0) / max(math.cos(pitch), 0.2)
    return distance if distance < ground_range - margin else NO_OBSTACLE


def _clean(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    return pts[np.isfinite(pts).all(axis=1)]


def filter_points(points_body, z_world, z_ground=0.0, z_drone=None, margin=0.35, band=0.5):
    """Keep points that are above the ground margin and, if ``z_drone`` is given, inside the vertical
    flight corridor (+-``band`` around the drone altitude).

    ``points_body`` and ``z_world`` are the same points in the body frame and their world height.
    Returns the kept points in the body frame.
    """
    pts = np.asarray(points_body, dtype=float).reshape(-1, 3)
    z = np.asarray(z_world, dtype=float).reshape(-1)
    keep = np.isfinite(pts).all(axis=1) & np.isfinite(z) & (z >= z_ground + margin)
    if z_drone is not None:
        keep &= np.abs(z - z_drone) <= band
    return pts[keep]


def frontal_distance(points_body, half_width: float = 1.0, max_range: float = 50.0) -> float:
    """Closest point inside the frontal corridor (x > 0, |y| <= half_width)."""
    pts = _clean(points_body)
    if pts.size == 0:
        return NO_OBSTACLE
    mask = (pts[:, 0] > 0.0) & (np.abs(pts[:, 1]) <= half_width)
    if not mask.any():
        return NO_OBSTACLE
    d = float(np.min(pts[mask, 0]))
    return d if d <= max_range else NO_OBSTACLE


def lateral_distances(points_body, max_range: float = 50.0):
    """Closest point in the left (45..135 deg) and right (-135..-45 deg) sectors, as (left, right)."""
    pts = _clean(points_body)
    if pts.size == 0:
        return NO_OBSTACLE, NO_OBSTACLE
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    dist = np.hypot(pts[:, 0], pts[:, 1])

    def closest(mask):
        if not mask.any():
            return NO_OBSTACLE
        d = float(np.min(dist[mask]))
        return d if d <= max_range else NO_OBSTACLE

    return closest((ang >= 45.0) & (ang <= 135.0)), closest((ang <= -45.0) & (ang >= -135.0))


def rear_distance(points_body, max_range: float = 50.0) -> float:
    """Closest point in the rear sector (|angle| >= 135 deg from the heading)."""
    pts = _clean(points_body)
    if pts.size == 0:
        return NO_OBSTACLE
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    mask = np.abs(ang) >= 135.0
    if not mask.any():
        return NO_OBSTACLE
    d = float(np.min(np.hypot(pts[mask, 0], pts[mask, 1])))
    return d if d <= max_range else NO_OBSTACLE


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    """Yaw (rad, counter-clockwise from +x) of a quaternion (x, y, z, w)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def transform_points(points, translation, quat_xyzw) -> np.ndarray:
    """Apply a rigid transform (as given by tf2: child pose in parent) to Nx3 points."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    rot = quat_to_matrix(*quat_xyzw)
    return pts @ rot.T + np.asarray(translation, dtype=float)
