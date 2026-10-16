"""Local planner: horizontal dynamic-window search over the remembered obstacle cells.

Pure python/numpy/scipy (no ROS) so it can be unit-tested with synthetic cells. World frame is ENU, the
frame of the local map (core/local_map.py). The altitude is held by the caller: only the horizontal
velocity is planned, using the cells within ``band`` of the vehicle altitude.

Every cycle it checks the straight segment to the goal. If it keeps ``inflate`` metres from every cell
there is nothing to do (FREE). Otherwise it rolls out a fan of ARCS that start from the vehicle's CURRENT
velocity (heading and speed): the speed changes at most ``a_max`` and the heading turns at most
min(``omega_max``, ``a_max`` / speed) rad/s (a lateral acceleration limit), for ``horizon`` seconds; then
the path continues straight until ``v_max * horizon`` metres ahead (as far as the straight check), so the
vehicle cannot "hide" an obstacle behind a short horizon. Arcs that come within ``inflate`` of a cell are
dropped and the best one by progress, clearance, smoothness and speed wins (AVOID). If none keeps
``inflate`` it retries with ``hard_inflate``; with none valid there is NO_PATH.

The command is the velocity of the chosen arc a short lookahead ahead, so the vehicle follows a tangent
curve instead of cutting at an angle it cannot take.

Side lock (like Nav2's DWB OscillationCritic): once an arc passing to one side of the straight path to the goal is
chosen, arcs passing to the OTHER side are illegal while avoidance goes on, until ``side_lock_time`` seconds pass
without avoiding, the goal changes, or no arc is left on the locked side (then it may flip). It also survives the
FREE phases between maneuvers. Off by default: in a closed-loop benchmark (4 cones -> map -> planner -> emergency
against walls of 6-30 m) it made no difference or was worse, the real cause of the hairpins being the blind wedges
between the cones (see ``evasion_face_velocity``). It is kept for scenarios where the planner itself dithers.
Known limit: it is only broken when no arc at all is valid on the locked side, so it can prefer fleeing along it to flipping.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

STATUS_NONE, STATUS_FREE, STATUS_AVOID, STATUS_NO_PATH = 0, 1, 2, 3


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def ned_to_enu(n: float, e: float, d: float):
    """NED vector -> ENU vector (axes only, no origin)."""
    return e, n, -d


def enu_to_ned(x: float, y: float, z: float):
    """ENU vector -> NED vector (axes only, no origin)."""
    return y, x, -z


@dataclass
class PlannerParams:
    v_max: float = 5.0              # m/s, cruise speed: sets how far ahead everything is checked
    v_evade: float = 2.5            # m/s, top speed of the avoidance arcs (slower than the cruise)
    horizon: float = 2.0            # s, how long the arc keeps turning (then it goes straight)
    step: float = 0.25              # m, spacing of the collision samples
    inflate: float = 2.0            # m, preferred clearance: arcs must keep it, the straight path is blocked below it
    hard_inflate: float = 1.7       # m, fallback clearance when no arc keeps ``inflate`` (just above the emergency)
    hysteresis: float = 1.0         # m, extra distance to release a blocked straight path
    band: float = 0.6               # m, cells within +-band of the vehicle altitude count
    max_range: float = 12.0         # m, cells farther than this are ignored
    a_max: float = 2.0              # m/s^2, acceleration limit (speed change and lateral)
    omega_max: float = 1.0          # rad/s, top turn rate of the velocity vector
    n_omega: int = 13               # arcs per speed (odd: includes the straight one)
    speed_fractions: tuple = (1.0, 0.6, 0.3)   # of v_evade; the slow ones let it brake before a tight turn
    min_heading_speed: float = 0.5  # m/s, below this the heading is taken from the goal, not from the velocity
    lookahead_time: float = 1.0     # s, the command is the velocity the arc has this far ahead
    w_goal: float = 1.0
    w_clear: float = 0.6
    w_smooth: float = 0.3
    w_speed: float = 0.2
    clear_cap: float = 3.0          # m beyond the clearance limit that still adds clearance score
    side_deadband: float = 1.0      # m, an arc ending within this of the straight path counts as "no side"
    side_lock_time: float = 0.0     # s, the chosen side is kept this long after the last avoidance (0 = off, see note)


@dataclass
class PlanResult:
    status: int = STATUS_NONE
    vel: tuple = (0.0, 0.0)         # ENU m/s
    clearance: float = math.inf     # m, min distance to a cell along the straight path (or the chosen arc)
    blocked: bool = False           # the straight path to the goal is not clear
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # chosen arc (or straight) trajectory
    dist_goal: float = 0.0
    omega: float = 0.0              # rad/s, turn rate of the chosen arc
    side: int = 0                   # +1 / -1: the chosen arc passes to the left / right of the straight path
    flipped: bool = False           # the side lock had to be broken (no valid arc was left on the locked side)


class LocalPlanner:

    def __init__(self, params: PlannerParams = None):
        self.p = params or PlannerParams()
        self._engaged = False
        self._prev_omega = None
        self._lock_side = 0          # +1 left / -1 right of the straight path, 0 none
        self._lock_t = None          # time of the last avoidance that kept the lock
        self._lock_goal = None

    def reset(self) -> None:
        self._engaged = False
        self._prev_omega = None
        self._lock_side = 0

    # --- helpers --------------------------------------------------------------------------------
    def _tree(self, cells, pos):
        pts = np.asarray(cells, dtype=float).reshape(-1, 3)
        if len(pts):
            near = (np.abs(pts[:, 2] - pos[2]) <= self.p.band) & \
                   (np.hypot(pts[:, 0] - pos[0], pts[:, 1] - pos[1]) <= self.p.max_range)
            pts = pts[near]
        return cKDTree(pts[:, :2]) if len(pts) else None

    @staticmethod
    def _clearance(tree, samples) -> float:
        if tree is None or len(samples) == 0:
            return math.inf
        return float(tree.query(samples)[0].min())

    def _samples(self, origin, direction, length):
        n = max(1, int(math.ceil(length / self.p.step)))
        steps = np.linspace(length / n, length, n)
        return origin + np.outer(steps, direction)

    def _rollout(self, origin, heading, speed0, target_speed, omega, reach):
        """Arc from the current state: speed moves to ``target_speed`` within a_max, the heading turns at
        ``omega`` for ``horizon`` seconds and then stays. Returns ``reach`` metres of path, one point per step,
        and the heading and elapsed time at every point."""
        p = self.p
        n = max(1, int(math.ceil(reach / p.step)))
        pts = np.empty((n, 2))
        headings, times = np.empty(n), np.empty(n)
        x, y, th, s, t = float(origin[0]), float(origin[1]), heading, max(speed0, 0.0), 0.0
        for i in range(n):
            if target_speed > s:
                s_new = min(target_speed, math.sqrt(s * s + 2.0 * p.a_max * p.step))
            else:
                s_new = max(target_speed, math.sqrt(max(s * s - 2.0 * p.a_max * p.step, 0.0)))
            dt = p.step / max(0.5 * (s + s_new), 0.2)         # time spent on this step (floored at rest)
            if t < p.horizon:
                th += omega * min(dt, p.horizon - t)
            t += dt
            s = s_new
            x += p.step * math.cos(th)
            y += p.step * math.sin(th)
            pts[i] = (x, y)
            headings[i], times[i] = th, t
        return pts, headings, times

    def _command(self, headings, times, speed):
        """Velocity of the arc ``lookahead_time`` ahead: its heading then, at ``speed``. (The direction to a
        nearby point on the arc would be almost the current heading and the vehicle would not turn.)"""
        k = min(int(np.searchsorted(times, self.p.lookahead_time)), len(times) - 1)
        return (speed * math.cos(headings[k]), speed * math.sin(headings[k]))

    # --- planning -------------------------------------------------------------------------------
    def _lock_active(self, goal, t) -> bool:
        """The side lock needs a clock (``t``); it ends with the time limit or when the goal moves."""
        p = self.p
        if self._lock_side == 0 or t is None or p.side_lock_time <= 0.0 or self._lock_t is None:
            return False
        if t - self._lock_t > p.side_lock_time or math.hypot(goal[0] - self._lock_goal[0],
                                                              goal[1] - self._lock_goal[1]) > 1.0:
            self._lock_side = 0
            return False
        return True

    def plan(self, cells, pos, goal, vel=(0.0, 0.0), t=None) -> PlanResult:
        """``cells``: Nx3 occupied cells (ENU), ``pos``: vehicle (x, y, z), ``goal``: (x, y[, z]),
        ``vel``: current horizontal velocity (vx, vy) of the vehicle, ``t``: current time in seconds (enables
        the side lock; without it the lock is off)."""
        p = self.p
        origin = np.asarray(pos[:2], dtype=float)
        to_goal = np.asarray(goal[:2], dtype=float) - origin
        dist_goal = float(np.hypot(*to_goal))
        if dist_goal < 1e-3:
            self._engaged = False
            return PlanResult(STATUS_FREE, (0.0, 0.0), math.inf, False, np.zeros((0, 2)), dist_goal)
        goal_dir = to_goal / dist_goal
        tree = self._tree(cells, pos)
        reach = p.v_max * p.horizon

        straight = self._samples(origin, goal_dir, min(dist_goal, reach))
        clear_straight = self._clearance(tree, straight)
        blocked = clear_straight < p.inflate + (p.hysteresis if self._engaged else 0.0)
        self._engaged = blocked
        if not blocked:
            self._prev_omega = None
            return PlanResult(STATUS_FREE, tuple(goal_dir * min(p.v_max, dist_goal)), clear_straight, False,
                              straight, dist_goal)

        speed0 = float(np.hypot(*vel))
        heading0 = math.atan2(vel[1], vel[0]) if speed0 >= p.min_heading_speed else \
            math.atan2(goal_dir[1], goal_dir[0])
        omega_eff = min(p.omega_max, p.a_max / max(speed0, p.min_heading_speed))   # lateral acceleration limit
        omegas = np.linspace(-omega_eff, omega_eff, p.n_omega)
        v_evade = min(p.v_evade, p.v_max)

        # Roll out every arc once; the clearance limit is applied afterwards (preferred, then the fallback)
        arcs = []
        for fraction in p.speed_fractions:
            for omega in omegas:
                path, headings, times = self._rollout(origin, heading0, speed0, v_evade * fraction,
                                                      float(omega), reach)
                arcs.append((float(omega), v_evade * fraction, path, self._clearance(tree, path), headings, times))

        lock = self._lock_side if self._lock_active(goal, t) else 0

        def lateral_side(path):
            end = path[-1] - origin
            lat = goal_dir[0] * end[1] - goal_dir[1] * end[0]      # > 0: the arc ends to the left of the goal line
            return 0 if abs(lat) < p.side_deadband else (1 if lat > 0 else -1)

        # Preference order: the locked side at the preferred clearance, the locked side at the hard clearance,
        # and only then (nothing valid on that side) the other side
        passes = [(p.inflate, lock), (p.hard_inflate, lock)] + ([(p.inflate, 0), (p.hard_inflate, 0)] if lock else [])
        for limit, locked_to in passes:
            best_score, best = -math.inf, None
            for omega, speed, path, clearance, headings, times in arcs:
                if clearance < limit:
                    continue
                side = lateral_side(path)
                if locked_to and side == -locked_to:
                    continue                                       # illegal: it would flip the side
                progress = (dist_goal - float(np.hypot(*(path[-1] - np.asarray(goal[:2]))))) / reach
                clear_score = min(clearance - limit, p.clear_cap) / p.clear_cap
                smooth = 0.0 if self._prev_omega is None else -abs(omega - self._prev_omega) / (2.0 * p.omega_max)
                score = (p.w_goal * max(-1.0, min(1.0, progress)) + p.w_clear * clear_score +
                         p.w_smooth * smooth + p.w_speed * speed / v_evade)
                if score > best_score:
                    best_score, best = score, (omega, speed, path, clearance, headings, times, side)
            if best is not None:
                self._prev_omega = best[0]
                side = best[6]
                if t is not None and p.side_lock_time > 0.0:
                    if side != 0:
                        self._lock_side, self._lock_goal = side, tuple(goal[:2])
                    if self._lock_side != 0:
                        self._lock_t = t                           # avoiding: the lock stays alive
                return PlanResult(STATUS_AVOID, self._command(best[4], best[5], best[1]), best[3], True, best[2],
                                  dist_goal, best[0], side, flipped=bool(lock and locked_to == 0))

        self._prev_omega = None
        self._lock_side = 0
        return PlanResult(STATUS_NO_PATH, (0.0, 0.0), clear_straight, True, straight, dist_goal)


class ProgressMonitor:
    """Detects a local minimum: avoiding for ``window`` seconds without getting ``min_gain`` m closer to the goal."""

    def __init__(self, window: float = 15.0, min_gain: float = 0.5):
        self.window, self.min_gain = window, min_gain
        self.reset()

    def reset(self) -> None:
        self._best = None
        self._t_best = None

    def update(self, t: float, active: bool, dist_goal: float) -> bool:
        if not active:
            self.reset()
            return False
        if self._best is None or dist_goal < self._best - self.min_gain:
            self._best, self._t_best = dist_goal, t
            return False
        return (t - self._t_best) > self.window


class VelocityEstimator:
    """Horizontal velocity from a stream of positions, for when nothing else provides it (e.g. the vehicle is held or
    moved by hand while the planner is being debugged). Uses the oldest sample at least ``window`` seconds old."""

    def __init__(self, window: float = 0.3, keep: float = 1.0):
        self.window, self.keep = window, keep
        self._samples = []

    def update(self, t: float, pos) -> tuple:
        self._samples.append((t, (float(pos[0]), float(pos[1]))))
        while self._samples and t - self._samples[0][0] > self.keep:
            self._samples.pop(0)
        old = [s for s in self._samples if t - s[0] >= self.window]
        if not old:
            return (0.0, 0.0)
        t0, p0 = old[-1]
        return ((pos[0] - p0[0]) / (t - t0), (pos[1] - p0[1]) / (t - t0))

    def reset(self) -> None:
        self._samples = []


class SandboxGoal:
    """A goal picked by hand (RViz) to watch the planner while no mission is flying. It ends when the vehicle gets within
    ``reach`` of it, after ``timeout`` seconds, or when a new one is set. A mission goal always takes precedence."""

    def __init__(self, reach: float = 1.0, timeout: float = 120.0):
        self.reach, self.timeout = reach, timeout
        self._goal = None
        self._t = None

    def set(self, xy, t: float) -> None:
        self._goal, self._t = (float(xy[0]), float(xy[1])), t

    def clear(self) -> None:
        self._goal = None

    def active(self, pos, t: float):
        """Returns (goal xy or None, reason it ended or None)."""
        if self._goal is None:
            return None, None
        if t - self._t > self.timeout:
            self._goal = None
            return None, 'timeout'
        if math.hypot(self._goal[0] - pos[0], self._goal[1] - pos[1]) <= self.reach:
            self._goal = None
            return None, 'reached'
        return self._goal, None
