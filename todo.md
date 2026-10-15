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
