"""Behavior-tree assembly of the autonomous mission (py_trees, no XML).

    Selector "Raiz"                                   (reactive: re-evaluated from the root each tick)
    ├─ Sequence "EmergenciaModo"
    │   ├─ ConditionOffboardPerdido
    │   └─ ActionRetornoEmergencia
    └─ Sequence "MisionCompleta"                      (memory: runs the phases in order)
        ├─ ConditionMisionIniciada
        ├─ ActionDespegue
        ├─ FailureIsSuccess(SuccessIsRunning(CicloWaypoints))   <- KeepRunningUntilFailure of the spec
        │   └─ Sequence "CicloWaypoints"
        │       ├─ ConditionQuedanWaypoints
        │       ├─ Selector "NavegacionSegura"
        │       │   ├─ Sequence "Emergencia":   ConditionEmergencia -> ActionHoverEmergencia
        │       │   ├─ Sequence "SinCamino":    ConditionSinCamino -> ActionRecuperacionSinCamino
        │       │   ├─ Sequence "EsquivaLocal": ConditionObstaculoInRuta -> ActionEvasionLocal
        │       │   └─ ActionNavegarWPActual
        │       └─ ActionAvanzarWP
        └─ ActionAterrizar
"""

import time

import py_trees

from muav_px4_offboard.bt.bt_nodes import (
    ActionAterrizar, ActionAvanzarWP, ActionDespegue, ActionEvasionLocal, ActionHoverEmergencia,
    ActionNavegarWPActual, ActionRecuperacionSinCamino, ActionRetornoEmergencia, BTParams,
    ConditionEmergencia, ConditionMisionIniciada, ConditionObstaculoInRuta, ConditionOffboardPerdido,
    ConditionQuedanWaypoints, ConditionSinCamino)


def build_mission_tree(bb, commands, params: BTParams = None, now_fn=time.monotonic, logger=None):
    """Build the mission tree. ``commands`` must provide engage_offboard(), arm() and land()."""
    p = params or BTParams()
    composites = py_trees.composites
    decorators = py_trees.decorators

    navegacion_segura = composites.Selector(
        name='NavegacionSegura', memory=False,
        children=[
            composites.Sequence(name='Emergencia', memory=False, children=[
                ConditionEmergencia('ConditionEmergencia', bb, p, logger),
                ActionHoverEmergencia('ActionHoverEmergencia', bb, p, logger),
            ]),
            composites.Sequence(name='SinCamino', memory=False, children=[
                ConditionSinCamino('ConditionSinCamino', bb, p, logger),
                ActionRecuperacionSinCamino('ActionRecuperacionSinCamino', bb, p, now_fn, logger),
            ]),
            composites.Sequence(name='EsquivaLocal', memory=False, children=[
                ConditionObstaculoInRuta('ConditionObstaculoInRuta', bb, p, logger),
                ActionEvasionLocal('ActionEvasionLocal', bb, p, logger),
            ]),
            ActionNavegarWPActual('ActionNavegarWPActual', bb, p, now_fn, logger),
        ])

    ciclo_waypoints = composites.Sequence(name='CicloWaypoints', memory=False, children=[
        ConditionQuedanWaypoints('ConditionQuedanWaypoints', bb, p, logger),
        navegacion_segura,
        ActionAvanzarWP('ActionAvanzarWP', bb, p, logger),
    ])
    # KeepRunningUntilFailure (BehaviorTree.CPP): SUCCESS is turned into RUNNING so the cycle repeats;
    # when no waypoints remain it FAILS, and FailureIsSuccess lets the sequence move on to the landing.
    ciclo_hasta_fin = decorators.FailureIsSuccess(
        name='FinCiclo',
        child=decorators.SuccessIsRunning(name='KeepRunningUntilFailure', child=ciclo_waypoints))

    mision = composites.Sequence(name='MisionCompleta', memory=True, children=[
        ConditionMisionIniciada('ConditionMisionIniciada', bb, p, logger),
        ActionDespegue('ActionDespegue', bb, p, commands, logger),
        ciclo_hasta_fin,
        ActionAterrizar('ActionAterrizar', bb, p, commands, logger),
    ])

    root = composites.Selector(name='Raiz', memory=False, children=[
        composites.Sequence(name='EmergenciaModo', memory=False, children=[
            ConditionOffboardPerdido('ConditionOffboardPerdido', bb, p, logger),
            ActionRetornoEmergencia('ActionRetornoEmergencia', bb, p, logger),
        ]),
        mision,
    ])
    return py_trees.trees.BehaviourTree(root)
