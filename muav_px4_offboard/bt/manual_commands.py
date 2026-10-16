"""GCS commands that take the vehicle out of the mission: pause, resume, move relative to it, cancel the move.

Pure python (no ROS): the engine hands the request to ``ManualCommands.handle`` and sends back the ``Ack``. The commands
only set flags on the blackboard; the tree does the flying (the ``manual`` branch of ``bt_tree``: hold the position, or fly
to ``move_target``). A move is LIMITED, never detoured: it is shortened to what is safe, rejected if there is no room, and
aborted by the tree if an obstacle gets inside the emergency zone while moving.

Which command is accepted depends on what the vehicle is doing (``state``):

    ground, takeoff, landing, emergency  -> rejected (nothing to pause / not a moment to move)
    mission  (flying the waypoints)       -> PAUSE ok; RESUME no (not paused); MOVE no (pause first)
    paused   (holding after a pause)      -> PAUSE no-op; RESUME ok; MOVE ok
    moving                                -> PAUSE cancels the move and holds; RESUME ok; CANCEL ok; MOVE no (one at a time)
    hover    (end of mission, or idle)    -> PAUSE no-op; RESUME no-op; MOVE ok
"""

import math

from muav_px4_offboard.bt.blackboard import MODO_POSICION
from muav_px4_offboard.bt.bt_nodes import direction_distance
from muav_px4_offboard.bt.commands import (
    Ack, CMD_CANCEL_MOVE, CMD_MOVE_RELATIVE, CMD_PAUSE_MISSION, CMD_RESUME_MISSION, REASON_ALTITUDE, REASON_BAD_PARAMS,
    REASON_EMERGENCY, REASON_LANDING, REASON_MISSION_RUNNING, REASON_MOVING, REASON_NO_MOVE, REASON_NO_PERCEPTION,
    REASON_NOT_FLYING, REASON_NOT_PAUSED, REASON_OBSTACLE, REASON_TAKEOFF, RESULT_ACCEPTED, RESULT_CANCELLED,
    RESULT_DENIED, RESULT_IN_PROGRESS, RESULT_TEMPORARILY_REJECTED, RESULT_UNSUPPORTED, finish_move)
from muav_px4_offboard.core.mission import MAX_WP_ALTITUDE_AGL
from muav_px4_offboard.core.visual_landing import body_to_ned

# Phases that say where the mission is (set by the nodes of the tree)
PHASE_TAKEOFF, PHASE_CYCLE, PHASE_FINISH_HOVER, PHASE_FINISH_LAND, PHASE_HOVER = (
    'takeoff', 'cycle', 'finish_hover', 'finish_land', 'hover')

_NOT_ALLOWED = {'ground': REASON_NOT_FLYING, 'takeoff': REASON_TAKEOFF, 'finish_land': REASON_LANDING,
                'emergency': REASON_EMERGENCY}


class ManualCommands:

    def __init__(self, bb, params):
        self.bb = bb
        self.p = params          # BTParams (duck-typed: only attributes are read)

    # --- what the vehicle is doing ---------------------------------------------------------------
    def state(self) -> str:
        bb = self.bb
        if bb.get('emergency') or (bb.get('in_flight') and not bb.get('offboard_active')):
            return 'emergency'
        if not bb.get('in_flight'):
            return 'ground'
        phase = bb.get('phase')
        if phase in (PHASE_TAKEOFF, PHASE_FINISH_LAND):
            return phase
        if bb.get('manual'):
            return 'moving' if bb.get('move_active') else 'paused'
        return 'mission' if phase == PHASE_CYCLE else 'hover'

    # --- entry point -----------------------------------------------------------------------------
    def handle(self, command: int, p1: float = 0.0, p2: float = 0.0, p3: float = 0.0, p4: float = 0.0) -> Ack:
        if command == CMD_PAUSE_MISSION:
            return self._pause()
        if command == CMD_RESUME_MISSION:
            return self._resume()
        if command == CMD_MOVE_RELATIVE:
            return self._move(p1, p2, p3, p4)
        if command == CMD_CANCEL_MOVE:
            return self._cancel()
        return Ack(RESULT_UNSUPPORTED)

    def on_start(self) -> None:
        """A start request (new or restarted mission) leaves the manual mode: the mission flies from here."""
        self._cancel_move_silently()
        self.bb.set(manual=False, hold_point=None)

    def on_stop(self) -> None:
        """A stop request ends the mission; if it was being held by a command, keep holding that point."""
        if self.bb.get('manual'):
            self._cancel_move_silently()
            self.bb.set(manual=False, hold_point=None)
            self._hold_here()

    # --- helpers ---------------------------------------------------------------------------------
    def _hold_here(self) -> None:
        self.bb.set(modo_control=MODO_POSICION, pos_target=list(self.bb.get('pos_current')), control_heading=False,
                    is_hovering=False, setpoint_enabled=True)

    def _cancel_move_silently(self) -> None:
        if self.bb.get('move_active'):
            finish_move(self.bb, RESULT_CANCELLED)

    def _pause(self) -> Ack:
        state = self.state()
        if state in _NOT_ALLOWED:
            return Ack(RESULT_TEMPORARILY_REJECTED, _NOT_ALLOWED[state])
        if state == 'mission':
            self.bb.set(manual=True, hold_point=None)                 # the manual branch holds where it is
        elif state == 'moving':
            finish_move(self.bb, RESULT_CANCELLED)                    # stop and hold
        return Ack(RESULT_ACCEPTED)

    def _resume(self) -> Ack:
        state = self.state()
        if state in _NOT_ALLOWED:
            return Ack(RESULT_TEMPORARILY_REJECTED, _NOT_ALLOWED[state])
        if state in ('paused', 'moving'):
            self._cancel_move_silently()
            self.bb.set(manual=False, hold_point=None)
            if self.bb.get('phase') != PHASE_CYCLE:                   # not mid-mission: there is nothing to continue
                self.bb.set(start_requested=False)                    # (the hover of the end of the mission): keep hovering
                self._hold_here()
            return Ack(RESULT_ACCEPTED)
        if state == 'mission':
            return Ack(RESULT_TEMPORARILY_REJECTED, REASON_NOT_PAUSED)
        return Ack(RESULT_ACCEPTED)                                   # hover: nothing to resume

    def _cancel(self) -> Ack:
        if not self.bb.get('move_active'):
            return Ack(RESULT_TEMPORARILY_REJECTED, REASON_NO_MOVE)
        finish_move(self.bb, RESULT_CANCELLED)
        return Ack(RESULT_ACCEPTED)

    # --- the move --------------------------------------------------------------------------------
    def _safe_length(self, forward: float, right: float, down: float):
        """Fraction (0-1) of the requested move that keeps ``move_margin`` from the closest known obstacle in that direction.

        The horizontal part is limited by the obstacle distance of the 90-degree sector it points to (live sensors and
        remembered map, closest wins; near a sector boundary both count), the vertical one by the up/down distance. The
        sectors are coarse, so an obstacle that is not exactly on the path can shorten a move: it errs on the safe side.
        """
        margin = self.p.move_margin
        fractions = [1.0]
        horizontal = math.hypot(forward, right)
        if horizontal > 1e-6:
            angle = math.degrees(math.atan2(right, forward))          # body FRD: 0 ahead, +90 to the right
            sectors = {'front': abs(angle) <= 55.0, 'right': 35.0 <= angle <= 145.0,
                       'back': abs(angle) >= 125.0, 'left': -145.0 <= angle <= -35.0}
            room = min(direction_distance(self.bb, name) for name, hit in sectors.items() if hit) - margin
            fractions.append(max(0.0, room) / horizontal)
        if abs(down) > 1e-6:
            room = direction_distance(self.bb, 'down' if down > 0 else 'up') - margin
            fractions.append(max(0.0, room) / abs(down))
        return max(0.0, min(fractions))

    def _move(self, forward: float, right: float, down: float, speed: float) -> Ack:
        state = self.state()
        if state in _NOT_ALLOWED:
            return Ack(RESULT_TEMPORARILY_REJECTED, _NOT_ALLOWED[state])
        if state == 'mission':
            return Ack(RESULT_TEMPORARILY_REJECTED, REASON_MISSION_RUNNING)
        if state == 'moving':
            return Ack(RESULT_TEMPORARILY_REJECTED, REASON_MOVING)

        p = self.p
        values = (forward, right, down, speed)
        horizontal = math.hypot(forward, right)
        if (not all(math.isfinite(v) for v in values) or speed < 0.0 or horizontal > p.move_max_distance
                or abs(down) > p.move_max_distance or math.sqrt(horizontal ** 2 + down ** 2) < p.move_min_distance):
            return Ack(RESULT_DENIED, REASON_BAD_PARAMS)
        if p.move_require_perception and not self.bb.get('perception_fresh'):
            return Ack(RESULT_TEMPORARILY_REJECTED, REASON_NO_PERCEPTION)       # cannot tell if the way is free

        fraction = self._safe_length(forward, right, down)
        pos = self.bb.get('pos_current')
        if down != 0.0:                                                          # altitude limits (AGL = -z, NED)
            floor, ceiling = p.move_min_altitude, MAX_WP_ALTITUDE_AGL
            allowed = (-pos[2] - floor) / down if down > 0 else (ceiling - (-pos[2])) / -down
            if allowed <= 0.0:
                return Ack(RESULT_DENIED, REASON_ALTITUDE)
            fraction = min(fraction, allowed)
        length = fraction * math.sqrt(horizontal ** 2 + down ** 2)
        if length < p.move_min_distance:
            return Ack(RESULT_DENIED, REASON_OBSTACLE)

        n, e = body_to_ned(forward * fraction, right * fraction, self.bb.get('heading_current'))   # heading frozen now
        target = [pos[0] + n, pos[1] + e, pos[2] + down * fraction]
        speed = min(speed if speed > 0.0 else p.move_default_speed, p.cruise_vel_xy)
        self.bb.set(manual=True, hold_point=None, move_active=True, move_target=target, move_speed=speed,
                    move_total=length, move_progress=0.0)
        return Ack(RESULT_IN_PROGRESS, 0, int(round(length * 100.0)))
