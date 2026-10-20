# TODO

## Percepción del BT: hueco angular del lidar (pendiente)

Con lidar, `perception_node` calcula el frente con un corredor (x > 0, |y| <= `corridor_half_width`)
y los laterales con sectores de 45° a 135° (`core/perception.py`: `frontal_distance`,
`lateral_distances`). Un obstáculo entre el corredor y los 45° (p. ej. a 30° del eje y 3 m) no lo ve
ninguno de los dos. Lo mismo vale para el sector trasero y para los huecos entre cones.

Solución acotada: `sector_distances` con la distancia radial mínima (`hypot(x, y)`) por cuadrantes de
90° (frente, izquierda, atrás, derecha) y usarla solo para la emergencia (`ConditionEmergencia` /
`ActionHoverEmergencia`). Habría que publicar una distancia frontal radial aparte de la del corredor,
que sigue siendo la de la evasión.

Estado: sin implementar. Puede quedar absorbido por el ítem siguiente.

## Memoria local de obstáculos + planificador local (decidido: grilla 3D propia)

Los puntos ciegos no se eliminan con más sectores. Se hará un mapa local 3D propio alrededor del dron
(ocupación acumulada en el tiempo, con decaimiento) y un planificador local que calcule la
trayectoria de evasión, en lugar de reaccionar a la distancia instantánea. Sin dependencias nuevas
(numpy), con la lógica en `core/` para poder testearla sin ROS. Plan en discusión.

## Futuro: probar la prevención de colisiones de PX4 (opción D)

PX4 puede frenar o desviar el setpoint por sí mismo si recibe `obstacle_distance` (el mensaje
`ObstacleDistance` existe en `px4_msgs`). Es reactivo, sin memoria ni planificación, así que no
sustituye al mapa local, pero sirve como red de seguridad en el firmware y como punto de comparación.
Pendiente de probar (parámetros `CP_*` de PX4, p. ej. `CP_DIST`).

## Planificador local: pendiente tras la fase 2

- Validar en simulación y calibrar pesos (`planner_w_*`), `planner_horizon`, `recovery_*` y `stuck_*`.
- Evasión vertical (hoy solo horizontal con altura mantenida; el mapa ya es 3D).
- Mínimos locales grandes (pared que rodea al dron): solo se detectan (`stuck_window`), no se resuelven;
  haría falta un planificador global.
- La vuelta a home tras abortar vuela en línea recta con evasión, sin planificar un camino de salida.

## Plan sacado de la revisión de Nav2 (docs/nav2_reference.md)

Hecho:
- Ítem 1, medir: `test/test_avoidance_loop.py` simula conos -> mapa -> planificador -> emergencia contra paredes.
- Ítem 2, anti-inversión de lado: implementado (`side_lock_time`) pero APAGADO: el banco no mostró beneficio y puede
  preferir huir antes que cambiar de lado. La causa real de las horquillas eran las cuñas ciegas entre los conos:
  se arregló con `evasion_face_velocity` (el yaw apunta hacia donde se mueve al esquivar).

Pendiente (por prioridad):
- Raytracing / limpieza del mapa (un cono que lee `d` implica espacio libre hasta `d`).
- Con paredes de 20-24 m todavía hay roces de 0,4-1,2 m y alguna emergencia en el banco: revisar.
- Camino de referencia persistente + planificador global lento, replanificación por eventos.
- Suavizado de la salida (promedio ponderado o filtro) y costo gradual de la holgura.
- Emergencia como monitor de colisión separado, con zonas que dependan de la velocidad.
- Validar `evasion_face_velocity` en vuelo real: PX4 limita la velocidad de giro del yaw (el banco usa 1 rad/s).

## finish_action (Mission.msg) en el BT

Hecho: 0 hover, 1 volver a home y aterrizar, 2 aterrizar en el último waypoint, 3 volver al waypoint 0 y hover,
4 repetir hasta detener (el stop hace hover donde esté), 5 aterrizaje visual con caída a 2 si no hay cámara,
no se ve el marcador (`visual_search_time`) o se pierde (`visual_lost_timeout`). Valor por defecto del mensaje: 1.

Pendiente / a tener en cuenta:
- Hay que recompilar `muav_gcs_interfaces` (y lo que dependa de ella) para que el default 1 del mensaje exista;
  hasta entonces un cliente que no lo setea manda 0 = hover.
- Tras un hover (0, 3 o 4) un nuevo `start_stop true` pasa por `ActionDespegue`, que sube a `takeoff_height` sobre
  (0, 0): el dron vuelve sobre home antes de empezar. Un reinicio "en el aire" desde donde está no existe todavía.
- Un `stop` a mitad de vuelo solo se atiende en el modo 4; en los demás el árbol (Sequence con memoria) sigue la misión.
- Aterrizaje visual: `vision_landing.py` es un nodo de prueba autónomo (arma, sube y desciende solo, y publica sus propios
  setpoints): no se puede correr a la vez que el BT. El BT reutiliza su ley de control (`core/visual_landing.py`) y lee
  `aruco_estimated/{pose,detected}`; hay que lanzar `aruco_detector` y `aruco_pose_estimator` aparte. Supone cámara hacia
  abajo, o un gimbal apuntando abajo y alineado con el cuerpo (`camera_roll_offset` de vision_landing no está portado).
- Gimbal (aterrizaje visual): `core/gimbal.py`. PX4 solo exporta por DDS `gimbal_device_attitude_status` (no el estado del
  manager): de ahí salen "existe" (llega el topic) y "se mueve" (velocidad angular). Los ángulos son del MUNDO (yaw 0 = norte):
  el BT toma el control (1001), lo apunta a pitch -90 con el yaw del dron (1000, flags 16 = YAW_LOCK) y no baja si no está
  alineado; con gimbal no hay adelanto de yaw por el marcador, para no desalinear la cámara. Sin gimbal asume cámara fija.
  Pendiente: confirmar en el sim que `x500_gimbal` publica ese topic y que el flag 16 es el correcto; no se mira el ack
  DENIED del 1000 (solo se reenvía cada `gimbal_resend_period`); la ley de control no compensa un desfase de yaw.
- Sin validar en simulación ni en vuelo: el aterrizaje visual y el pose del marcador (signos de error y de yaw).

## Comandos de la GCS: pausar / reanudar / mover (docs/gcs_commands.md)

Hecho: servicio `<ns>/offboard/gcs_command`, acks en `<ns>/offboard/out/gcs_command_ack`, rama `ComandoManual` del árbol.
Pendiente:
- Recompilar `muav_gcs_interfaces` (IDs 32-35 y motivos del ack nuevos) y `muav_px4_offboard`.
- Comprobar el trayecto exacto con el mapa del planificador local en vez de los sectores de 90°.
- El punto de pausa es la posición del primer tick: con velocidad alta el dron la sobrepasa un poco al frenar.
- Un movimiento absoluto (por ejemplo con el 2D Goal Pose de RViz) reutilizaría esta misma rama.
- Sin validar en simulación.
