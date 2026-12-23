# Comandos de la GCS: pausar, reanudar y mover

Servicio `<ns>/offboard/command` (`muav_gcs_interfaces/srv/OffboardCommand`). La respuesta es inmediata; el avance y el
final de un movimiento llegan por el topic `<ns>/offboard/out/command_ack` (`OffboardCommandAck`).

| Comando | ID | Parámetros |
|---|---|---|
| `OFFBOARD_CMD_PAUSE_MISSION` | 32 | |
| `OFFBOARD_CMD_RESUME_MISSION` | 33 | |
| `OFFBOARD_CMD_MOVE_RELATIVE` | 34 | `param1` adelante [m], `param2` derecha [m], `param3` abajo [m] (negativo = arriba), `param4` velocidad [m/s] (0 = por defecto) |
| `OFFBOARD_CMD_CANCEL_MOVE` | 35 | |

```bash
ros2 service call /uav_1/offboard/command muav_gcs_interfaces/srv/OffboardCommand "{request: {command: 32}}"      # pausar
ros2 service call /uav_1/offboard/command muav_gcs_interfaces/srv/OffboardCommand "{request: {command: 34, param1: 3.0, param2: 0.0, param3: 0.0}}"   # 3 m adelante
ros2 service call /uav_1/offboard/command muav_gcs_interfaces/srv/OffboardCommand "{request: {command: 33}}"      # reanudar
ros2 topic echo /uav_1/offboard/out/command_ack
```

## Cuándo se acepta cada comando

| Estado | Pausar | Reanudar | Mover | Cancelar |
|---|---|---|---|---|
| En tierra / despegando / aterrizando / emergencia | rechazado (`result_param1` = motivo) | rechazado | rechazado | |
| Misión en el ciclo de waypoints | sí | rechazado (`NOT_PAUSED`) | rechazado (`MISSION_RUNNING`: pausar primero) | |
| Pausada | no-op | sí: sigue desde el waypoint actual, volando desde donde esté | sí | |
| Moviéndose | cancela el movimiento y mantiene | sí | rechazado (`MOVING`) | sí |
| Hover (fin de misión: `finish_action` 0, 3 o 4) | no-op | no-op: se queda en hover donde está | sí | |

## El movimiento

- **Relativo al dron, ejes FRD** (x adelante, y derecha, z abajo), con el rumbo congelado en el momento del comando.
- **Se limita, no se esquiva.** Se recorta a la distancia a la que queda `move_margin` (2 m) del obstáculo más cercano en esa
  dirección (sensores y mapa de memoria; el más cercano manda). `result_param2` del ack inicial es la distancia que se
  ejecutará, en cm. Si queda menos de `move_min_distance` (0,3 m) se rechaza (`DENIED`, `OBSTACLE`).
- **Si aparece un obstáculo dentro de la zona de emergencia mientras se mueve**, se aborta (`FAILED`, `OBSTACLE`), el dron
  retrocede hasta quedar libre y mantiene esa posición.
- **Sin datos de obstáculos frescos se rechaza** (`NO_PERCEPTION`): no se puede verificar el camino
  (`move_require_perception: false` lo desactiva).
- **Altura:** no baja de `move_min_altitude` (2 m AGL) ni sube de 120 m; se recorta.
- Un solo movimiento a la vez. Plazo: el doble de la duración esperada más `move_timeout_slack` (`FAILED`, `TIMEOUT`).

## Qué NO hace todavía
- La comprobación de colisión usa los 4 sectores de 90° y las distancias arriba/abajo: es conservadora (un obstáculo
  fuera del camino pero en el mismo sector acorta el movimiento). El planificador local tiene el mapa fino y podría
  comprobar el trayecto exacto.
- `start_stop` sale de la pausa; `start_stop false` termina la misión y mantiene la posición.
- Tras una emergencia (salida de OFFBOARD) no se aceptan comandos.
