"""Behavior tree for the FLYING phase of the offboard mission.

The tree is reactive (memory=False): it is re-evaluated from the root on every tick, so avoidance
always has priority over following the waypoint.

    Selector "flying"
    ├─ Sequence "avoid"
    │   ├─ ObstacleAhead      (condition: is there something in the way?)
    │   └─ Sidestep           (action: fly the avoidance setpoint)
    └─ FollowWaypoint         (action: fly to the current waypoint)

The behaviours only call the callables they are given, so the tree has no ROS dependency.
"""

import py_trees
from py_trees.common import Status


class Condition(py_trees.behaviour.Behaviour):
    """SUCCESS when ``fn()`` is truthy, FAILURE otherwise."""

    def __init__(self, name, fn):
        super().__init__(name)
        self._fn = fn

    def update(self):
        return Status.SUCCESS if self._fn() else Status.FAILURE


class Action(py_trees.behaviour.Behaviour):
    """Run ``fn()`` on every tick and keep RUNNING."""

    def __init__(self, name, fn):
        super().__init__(name)
        self._fn = fn

    def update(self):
        self._fn()
        return Status.RUNNING


def build_flying_tree(obstacle_ahead, sidestep, follow_waypoint):
    """Build the FLYING behavior tree from the three callables."""
    root = py_trees.composites.Selector(
        name='flying',
        memory=False,
        children=[
            py_trees.composites.Sequence(
                name='avoid',
                memory=False,
                children=[
                    Condition('ObstacleAhead', obstacle_ahead),
                    Action('Sidestep', sidestep),
                ],
            ),
            Action('FollowWaypoint', follow_waypoint),
        ],
    )
    return py_trees.trees.BehaviourTree(root)
