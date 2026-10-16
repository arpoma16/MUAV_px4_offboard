"""Local 3D obstacle memory: a voxel grid around the vehicle that remembers what the sensors saw.

Pure python/numpy (no ROS) so it can be unit-tested with synthetic points. World frame is ENU (z up,
the 'odom' frame of the perception node); yaw is the heading counter-clockwise from +x (east).

The grid is anchored to the world and follows the vehicle by whole cells (``recenter``). Every cell holds
a confidence: the first sighting sets it to ``value``, every further sighting while it is still remembered adds
``gain`` (up to ``max_confidence``), and it halves every ``memory_time`` seconds (``decay``). The longer an obstacle
is seen, the more confident and the longer it is remembered (a cell at confidence c outlives its last sighting by
``memory_time * log2(c / threshold)`` seconds), while an obstacle that is no longer seen fades out. A cell is "occupied" while its confidence is >= ``threshold``. There is no ray tracing:
free space is never cleared actively, only by the decay.
"""

import math
from typing import NamedTuple

import numpy as np

from muav_px4_offboard.core.perception import NO_OBSTACLE


class IntegrateStats(NamedTuple):
    """What an ``integrate`` call did, to tell a vehicle that moves ALONG an obstacle from one that finds new ones.

    ``touched`` cells were updated. ``confirmed`` of them were already occupied (the sensors see again what the map
    knows), ``new`` were not, and ``weak`` of those are still below the occupancy threshold (the weak tails of a cone,
    which only count if the obstacle keeps being seen). So ``re_seen`` is the share of the OCCUPIED evidence that the
    map already had: near 1 while travelling along an obstacle, low when new obstacles appear."""
    touched: int = 0
    confirmed: int = 0
    new: int = 0
    weak: int = 0

    @property
    def re_seen(self) -> float:
        occupied = self.touched - self.weak
        return self.confirmed / occupied if occupied > 0 else math.nan


def cone_arc_points(position, base_angle, distance, half_angle, resolution, sigma_fraction=0.5, max_points=61,
                    extent=1.0, shape='arc'):
    """Cells that a distance cone covers at its reading: an arc around ``base_angle``.

    A cone only reports the closest distance within its field of view, not where the obstacle is inside it nor
    how wide it is. The arc is where it can be. Its points are weighted with a Gaussian of sigma
    ``sigma_fraction * half_angle``: 1 on the axis, exp(-0.5 / sigma_fraction**2) at the edge of the cone (the
    likeliest place is the axis, but there is still some chance of an obstacle just outside the field of view, since
    the rays that were measured are only a sample of it).

    ``extent`` is how far the arc goes, in half angles of the cone: 1 stops at the edge of the cone, 2 doubles it
    (the weights in that tail are low, so those cells only become occupied if the obstacle keeps being seen).
    ``shape`` is where those points lie: 'arc' is a circle of radius ``distance`` (the closest every ray could have hit,
    the most conservative), 'flat' is a segment perpendicular to the axis at depth ``distance`` (what a wall facing the
    vehicle looks like). Moving along a flat wall, 'flat' readings land on the cells that are already there (the map is
    consistent); 'arc' readings sweep a circle and leave new cells, up to ``distance * (1 - cos(extent * half_angle))``
    in front of the wall.
    Returns (points Nx3 at the height of ``position``, weights N in (0, 1]).
    """
    reach_angle = min(half_angle * extent, 1.2 if shape == 'flat' else 1.5)
    width = 2.0 * distance * (math.tan(reach_angle) if shape == 'flat' else math.sin(reach_angle))
    n = min(max(int(math.ceil(width / resolution)) | 1, 1), max_points | 1)         # odd: includes the axis
    offsets = np.linspace(-reach_angle, reach_angle, n) if n > 1 else np.zeros(1)
    if shape == 'flat':
        axis = np.array([math.cos(base_angle), math.sin(base_angle)])
        side = np.array([-axis[1], axis[0]])
        xy = np.asarray(position[:2], dtype=float) + distance * axis + np.outer(distance * np.tan(offsets), side)
        points = np.column_stack([xy, np.full(n, float(position[2]))])
    else:
        angles = base_angle + offsets
        points = np.column_stack([position[0] + distance * np.cos(angles), position[1] + distance * np.sin(angles),
                                  np.full(n, float(position[2]))])
    weights = np.exp(-0.5 * (offsets / (sigma_fraction * half_angle)) ** 2)
    return points, weights


def wrap_angle(a):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class LocalMap3D:

    def __init__(self, resolution=0.25, size=(20.0, 20.0, 10.0), memory_time=8.0, threshold=0.5,
                 max_confidence=1.0):
        self.res = float(resolution)
        self.shape = tuple(max(1, int(round(s / self.res))) for s in size)
        self.memory_time = float(memory_time)
        self.threshold = float(threshold)
        self.max_confidence = float(max_confidence)
        self.grid = np.zeros(self.shape, dtype=np.float32)
        self.origin = np.zeros(3)        # world coordinates of the corner of cell [0, 0, 0]
        self._centered = False
        self.last_dropped = 0            # occupied cells that the last recenter pushed out of the window

    # --- grid maintenance -----------------------------------------------------------------------
    def recenter(self, center) -> np.ndarray:
        """Move the grid by whole cells so that it stays centered on ``center`` (cells keep their world position).

        Returns the shift applied, in cells (x, y, z). When the vehicle moves +2 m in x the window follows it: the
        array shifts by -8 cells (at 0.25 m), so a remembered obstacle sits 8 indices lower while its world position
        is unchanged, and the vehicle stays in the middle of the array. Cells pushed out of the window are dropped
        (``last_dropped`` counts the occupied ones)."""
        desired = np.asarray(center, dtype=float) - np.array(self.shape) * self.res / 2.0
        self.last_dropped = 0
        if not self._centered:
            self.origin = np.floor(desired / self.res) * self.res
            self._centered = True
            return np.zeros(3, dtype=int)
        shift = np.round((desired - self.origin) / self.res).astype(int)
        if not shift.any():
            return shift
        occupied_before = int((self.grid >= self.threshold).sum())
        for axis in range(3):
            s = int(shift[axis])
            if s == 0:
                continue
            n = self.shape[axis]
            if abs(s) >= n:
                self.grid[:] = 0.0
                continue
            self.grid = np.roll(self.grid, -s, axis=axis)
            cleared = [slice(None)] * 3
            cleared[axis] = slice(n - s, None) if s > 0 else slice(0, -s)
            self.grid[tuple(cleared)] = 0.0
        self.origin = self.origin + shift * self.res
        self.last_dropped = max(0, occupied_before - int((self.grid >= self.threshold).sum()))
        return shift

    def world_to_index(self, point) -> np.ndarray:
        """Integer cell index (x, y, z) that contains a world point (may be outside the window)."""
        return np.floor((np.asarray(point, dtype=float) - self.origin) / self.res).astype(int)

    def window_center(self) -> np.ndarray:
        """World coordinates of the center of the window."""
        return self.origin + np.array(self.shape) * self.res / 2.0

    def slice_xy(self, z, band) -> np.ndarray:
        """Top-down view for debugging: the highest confidence in each (x, y) column among the cells within ``band`` of
        the height ``z``. Array [nx, ny]."""
        lo = int(np.clip(math.floor((z - band - self.origin[2]) / self.res), 0, self.shape[2] - 1))
        hi = int(np.clip(math.floor((z + band - self.origin[2]) / self.res), 0, self.shape[2] - 1))
        return self.grid[:, :, lo:hi + 1].max(axis=2)

    def decay(self, dt: float) -> None:
        """Forget: the confidence halves every ``memory_time`` seconds."""
        if dt <= 0.0:
            return
        np.multiply(self.grid, 0.5 ** (dt / self.memory_time), out=self.grid)
        self.grid[self.grid < 0.01] = 0.0

    def integrate(self, points, value=1.0, exclude_center=None, exclude_radius=0.0, gain=0.0) -> IntegrateStats:
        """Mark the cells that contain ``points`` (Nx3, world frame).

        A cell becomes ``max(confidence + gain, value)``: a first sighting sets ``value`` and every further one
        adds ``gain`` (capped at ``max_confidence``), also while it is still below the occupancy threshold, so a
        weak mark gets occupied after being seen long enough. ``value`` and ``gain`` may be arrays (one per
        point). Each cell counts once per call: with several points in it the largest value and gain apply.

        Points closer than ``exclude_radius`` to ``exclude_center`` are skipped: they are the vehicle
        itself (gimbal, legs), not obstacles, and would leave a phantom trail as the vehicle moves.

        Returns an ``IntegrateStats``: how many cells were touched and, of those, how many were already occupied.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        vals = np.broadcast_to(np.asarray(value, dtype=float), (len(pts),))
        gains = np.broadcast_to(np.asarray(gain, dtype=float), (len(pts),))
        keep = np.isfinite(pts).all(axis=1)
        if exclude_center is not None and exclude_radius > 0.0 and pts.size:
            keep &= np.linalg.norm(pts - np.asarray(exclude_center, dtype=float), axis=1) > exclude_radius
        pts, vals, gains = pts[keep], vals[keep], gains[keep]
        if pts.size == 0:
            return IntegrateStats()
        idx = np.floor((pts - self.origin) / self.res).astype(int)
        inside = ((idx >= 0) & (idx < np.array(self.shape))).all(axis=1)
        idx, vals, gains = idx[inside], vals[inside], gains[inside]
        if idx.size == 0:
            return IntegrateStats()
        cells, inverse = np.unique(idx, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        value_per_cell, gain_per_cell = np.zeros(len(cells)), np.zeros(len(cells))
        np.maximum.at(value_per_cell, inverse, vals)
        np.maximum.at(gain_per_cell, inverse, gains)
        ix, iy, iz = cells[:, 0], cells[:, 1], cells[:, 2]
        cur = self.grid[ix, iy, iz]
        confirmed = int((cur >= self.threshold).sum())
        new = np.maximum(cur + gain_per_cell, value_per_cell)
        updated = np.minimum(new, np.maximum(self.max_confidence, value_per_cell))
        self.grid[ix, iy, iz] = updated
        return IntegrateStats(len(cells), confirmed, len(cells) - confirmed, int((updated < self.threshold).sum()))

    # --- queries --------------------------------------------------------------------------------
    def occupied_centers(self) -> np.ndarray:
        """World coordinates of the centers of the occupied cells (Nx3)."""
        occ = np.argwhere(self.grid >= self.threshold)
        return self.origin + (occ + 0.5) * self.res

    def occupied_points(self) -> np.ndarray:
        """Occupied cells as an Nx4 float32 array (x, y, z of the cell center, confidence), for visualization."""
        occ = np.argwhere(self.grid >= self.threshold)
        out = np.empty((len(occ), 4), dtype=np.float32)
        out[:, :3] = self.origin + (occ + 0.5) * self.res
        out[:, 3] = self.grid[occ[:, 0], occ[:, 1], occ[:, 2]] if len(occ) else 0.0
        return out

    def directional_distances(self, position, yaw, vertical_band=0.6, footprint_radius=0.6,
                              self_radius=0.5, max_range=10.0):
        """Closest occupied cell per direction: (front, back, left, right, up, down), NO_OBSTACLE if none.

        Horizontal directions are four 90-degree sectors around the heading, with no gaps, using the
        radial distance of the cells within ``vertical_band`` of the vehicle altitude. Up and down use the
        cells inside a cylinder of ``footprint_radius`` above/below the vehicle. Cells closer than
        ``self_radius`` are ignored.
        """
        none = (NO_OBSTACLE,) * 6
        centers = self.occupied_centers()
        if centers.size == 0:
            return none
        rel = centers - np.asarray(position, dtype=float)
        dxy = np.hypot(rel[:, 0], rel[:, 1])
        dz = rel[:, 2]
        away = np.sqrt(dxy ** 2 + dz ** 2) >= self_radius

        def closest(mask, dist):
            m = mask & away & (dist <= max_range)
            return float(dist[m].min()) if m.any() else NO_OBSTACLE

        band = np.abs(dz) <= vertical_band
        ang = wrap_angle(np.arctan2(rel[:, 1], rel[:, 0]) - yaw)
        quarter, three_quarters = math.pi / 4.0, 3.0 * math.pi / 4.0
        front = closest(band & (np.abs(ang) < quarter), dxy)
        back = closest(band & (np.abs(ang) >= three_quarters), dxy)
        left = closest(band & (ang >= quarter) & (ang < three_quarters), dxy)
        right = closest(band & (ang >= -three_quarters) & (ang < -quarter), dxy)
        column = dxy <= footprint_radius
        up = closest(column & (dz > 0.0), dz)
        down = closest(column & (dz < 0.0), -dz)
        return front, back, left, right, up, down
