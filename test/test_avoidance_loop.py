"""Closed-loop benchmark of the whole avoidance chain against a wall, with only the four distance cones as sensor:

    4 cones (min distance of 5 rays, +-15 deg) -> LocalMap3D (arcs + accumulation) -> LocalPlanner -> emergency

The vehicle is a point mass that follows the commanded velocity with a first-order lag. It is NOT PX4: the numbers
are a sanity check of the logic and a baseline to compare changes against, not a prediction of the real flight.

What it showed (and the reason for ``evasion_face_velocity``): the cones only look along the four body axes, so a
vehicle that sidesteps while keeping its nose on the goal moves through a blind wedge, sees the wall when it is already
inside the safety margin and ends up in the emergency / back-and-forth. Yawing towards the direction of travel fixes it.
"""

import math

import numpy as np

from muav_px4_offboard.core.local_map import LocalMap3D, cone_arc_points
from muav_px4_offboard.core.local_planner import STATUS_AVOID, STATUS_FREE, LocalPlanner, PlannerParams

HALF_FOV = 0.2618          # +-15 deg, the cones of the sim model
Z = 10.0


def cone_reading(pos, base_angle, wall_x, half_width, max_range=10.0, n_rays=5):
    """Closest hit of the wall x = wall_x (|y| <= half_width) over the rays of one cone."""
    best = math.inf
    for a in base_angle + np.linspace(-HALF_FOV, HALF_FOV, n_rays):
        c, s = math.cos(a), math.sin(a)
        if abs(c) < 1e-9:
            continue
        t = (wall_x - pos[0]) / c
        if 0.0 < t <= max_range and abs(pos[1] + t * s) <= half_width:
            best = min(best, t)
    return best


def fly(half_width, face_velocity, tau=0.6, goal=(40.0, 0.0), wall_x=10.0, tmax=90.0, yaw_rate=1.0,
        extent=2.0, sigma_fraction=0.75, gap_poles=None):
    """Returns dict(ok, time, emergencies, closest). Emergency = a simple map-only version of the tree's one."""
    m = LocalMap3D(0.25, (24.0, 24.0, 10.0), memory_time=8.0, max_confidence=3.0)
    planner = LocalPlanner(PlannerParams())
    pos, vel, yaw, dt, t = np.zeros(2), np.array([5.0, 0.0]), 0.0, 0.1, 0.0
    ys = np.linspace(-half_width, half_width, int(2 * half_width / 0.1) + 1)
    wall = np.column_stack([np.full_like(ys, wall_x), ys])
    in_emergency, entries, closest = False, 0, math.inf
    while t < tmax and pos[0] < goal[0] - 1.0:
        here = np.array([pos[0], pos[1], Z])
        m.recenter(here)
        m.decay(dt)
        for offset in (0.0, math.pi, math.pi / 2, -math.pi / 2):
            d = cone_reading(pos, yaw + offset, wall_x, half_width)
            if math.isfinite(d):
                pts, w = cone_arc_points(here, yaw + offset, d, HALF_FOV, 0.25, sigma_fraction, extent=extent)
                m.integrate(pts, 0.6 * w, gain=0.1 * w)
        front, back, left, right = m.directional_distances(here, yaw)[:4]
        engaged = min(front, back, left, right) <= (2.5 if in_emergency else 1.5)
        if engaged and not in_emergency:
            entries += 1
        in_emergency = engaged
        if engaged:
            push = lambda d: 0.5 * (2.7 - d) if d < 2.7 else 0.0       # noqa: E731
            away = np.array([push(back) - push(front), push(right) - push(left)])
            n = float(np.hypot(*away))
            cmd = np.zeros(2) if n < 1e-2 else away / n * min(max(n, 0.15), 0.6)      # in the body frame, yaw ~ x axis
            cmd = np.array([cmd[0] * math.cos(yaw) - cmd[1] * math.sin(yaw), cmd[0] * math.sin(yaw) + cmd[1] * math.cos(yaw)])
        else:
            r = planner.plan(m.occupied_centers(), (pos[0], pos[1], Z), (goal[0], goal[1], Z), tuple(vel), t=t)
            if r.status == STATUS_FREE:
                to_goal = np.array(goal) - pos
                cmd = to_goal / np.hypot(*to_goal) * 5.0                   # navigating to the waypoint at cruise speed
            elif r.status == STATUS_AVOID:
                cmd = np.array(r.vel)
            else:
                cmd = np.zeros(2)
        # yaw: towards the goal (FACE_PATH) or, if requested, towards the direction of travel
        if face_velocity and np.hypot(*vel) > 0.5:
            err = (math.atan2(vel[1], vel[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
            yaw += max(-yaw_rate * dt, min(yaw_rate * dt, err))
        elif not face_velocity:
            yaw = 0.0
        vel = vel + (cmd - vel) * dt / tau
        pos = pos + vel * dt
        t += dt
        closest = min(closest, float(np.hypot(wall[:, 0] - pos[0], wall[:, 1] - pos[1]).min()))
    return dict(ok=pos[0] >= goal[0] - 1.0, time=t, emergencies=entries, closest=closest)


def test_a_vehicle_that_looks_where_it_goes_crosses_walls_without_the_emergency():
    for half_width in (6.0, 15.0):                      # 12 m and 30 m wide
        r = fly(half_width, face_velocity=True)
        assert r['ok'] and r['time'] < 25.0, (half_width, r)
        assert r['emergencies'] == 0 and r['closest'] > 1.5, (half_width, r)


def test_facing_the_goal_while_sidestepping_leaves_a_blind_wedge_that_traps_it_at_a_wide_wall():
    # The cause, documented: with the cones fixed on the body axes and the nose on the goal, a 30 m wall is not
    # crossed within 90 s (back-and-forth between the planner and the emergency).
    r = fly(15.0, face_velocity=False)
    assert not r['ok'] or r['emergencies'] >= 3, r
