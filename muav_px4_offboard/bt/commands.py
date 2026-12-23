"""GCS commands of the mission tree: ids, results and reasons (mirror of MUAV_GCS_interfaces OffboardCommand / OffboardCommandAck).

Plain integers so the logic can be tested without the ROS interface package; the engine checks at start-up that they
still match the messages. Kept apart from ``bt_nodes`` and ``manual_commands`` so both can import it.
"""

from dataclasses import dataclass

# OffboardCommand.msg
CMD_PAUSE_MISSION, CMD_RESUME_MISSION, CMD_MOVE_RELATIVE, CMD_CANCEL_MOVE = 32, 33, 34, 35

# OffboardCommandAck.msg: result
RESULT_ACCEPTED, RESULT_TEMPORARILY_REJECTED, RESULT_DENIED, RESULT_UNSUPPORTED = 0, 1, 2, 3
RESULT_FAILED, RESULT_IN_PROGRESS, RESULT_CANCELLED = 4, 5, 6

# OffboardCommandAck.msg: reasons
(REASON_NONE, REASON_NOT_FLYING, REASON_TAKEOFF, REASON_LANDING, REASON_EMERGENCY, REASON_MISSION_RUNNING,
 REASON_NOT_PAUSED, REASON_MOVING, REASON_NO_MOVE, REASON_BAD_PARAMS, REASON_OBSTACLE, REASON_NO_PERCEPTION,
 REASON_ALTITUDE, REASON_TIMEOUT) = range(14)


@dataclass
class Ack:
    result: int
    reason: int = REASON_NONE      # OffboardCommandAck.result_param1 (the progress while IN_PROGRESS)
    param2: int = 0                # OffboardCommandAck.result_param2 (a move: executed distance in cm)


def finish_move(bb, result: int, reason: int = REASON_NONE, progress: int = 0, hold=None) -> None:
    """End the move in progress: the vehicle holds ``hold`` (None: where it is) and the GCS gets the final ack."""
    total_cm = int(round(bb.get('move_total') * 100.0))
    bb.set(move_active=False, hold_point=hold, move_progress=float(progress))
    bb.push_event({'command': CMD_MOVE_RELATIVE, 'result': result, 'reason': reason if result != RESULT_ACCEPTED else progress,
                   'param2': total_cm})
