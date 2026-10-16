# Nav2 como referencia para el evitamiento de obstáculos del dron

Fuente: clon local `navigation2/` (rama jazzy, solo lectura). Todas las rutas son relativas a `navigation2/`
salvo las de nuestro sistema (`MUAV_px4_offboard/muav_px4_offboard/...`, abreviadas `muav/...`).

Convención de marcas:
- **[V]** verificado leyendo código/yaml (con ruta:línea).
- **[M]** de memoria, NO verificado en este clon.
- **[I]** inferencia / propuesta mía para el dron, no es algo que Nav2 haga.

Aviso de alcance: `nav2_params.yaml` de bringup trae **MPPI** como controlador (`nav2_bringup/params/nav2_params.yaml:98`).
DWB solo está en los yaml multirobot y de tests; RPP no está en ningún yaml de bringup, por eso sus valores salen de los
defaults del código (`parameter_handler.cpp`).

---------------------------------------------------------------------------------------------------------------------

## 0. Diagnóstico de nuestro sistema (lo que vamos a comparar)

| Hecho nuestro [V] | Dónde |
|---|---|
| Replanifica desde cero cada ciclo (10 Hz) sin camino guardado; solo recuerda `_prev_omega` y `_engaged` | `muav/core/local_planner.py:82-83,141-197`; `muav/bt/local_planner_node.py:63,116` |
| El único "camino de referencia" es la recta posición->goal | `muav/core/local_planner.py:150-157` |
| Término de suavidad = solo `|omega - omega_prev|`, y `_prev_omega` se borra al pasar a FREE o NO_PATH | `local_planner.py:160,186,196` |
| Histéresis solo sobre "recta bloqueada" (1 m extra), no sobre el lado elegido | `local_planner.py:157-158` |
| Mapa 3D con confianza que decae; sin raytracing ("free space is never cleared actively") | `muav/core/local_map.py:8-11` |
| Recuperación: espera 3 s -> retrocede 2 s (si `rear_free`) -> 3 rondas -> abortar a casa | `muav/bt/bt_nodes.py:35-38,263-292` |

Causa probable del vaivén [I]: frente a una pared plana los arcos izquierda/derecha son casi simétricos en puntaje; sin un
camino de referencia que rompa la simetría, un cambio mínimo en el mapa (decay/nuevas celdas) invierte el ganador, y el
término de suavidad (peso 0.3, `local_planner.py:62`) es débil frente a progress/clearance. Nav2 evita esto con tres
mecanismos: camino global persistente como referencia, estado entre ciclos (warm start / flags de oscilación) y
replanificación por eventos (secciones 1-3).

---------------------------------------------------------------------------------------------------------------------

## 1. Planificador global vs controlador local

### Qué hace cada pieza (verificado)

| Pieza | Frecuencia | Quién guarda el camino | Evidencia |
|---|---|---|---|
| `planner_server` | **No tiene loop propio**: es un action server (`ComputePathToPose`), plan one-shot al recibir goal. `expected_planner_frequency` (default 1.0) solo sirve para **avisar** si un plan tarda más de 1/f | Nadie: devuelve el `Path` en el resultado | `nav2_planner/src/planner_server.cpp:55,137-145,460-465,551` |
| Frecuencia efectiva del plan | La fija el **BT** (`RateController hz=1.0` en el árbol por defecto) | El **blackboard** del BT (`{path}`) | `nav2_bt_navigator/behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml:13-15,22-23` |
| `controller_server` | `controller_frequency` default **20 Hz** (yaml 20.0), loop `WallRate` dentro de la acción `FollowPath` | **`controller_server`/plugin**: `current_path_` + `setPlan()` del plugin | `nav2_controller/src/controller_server.cpp:52,503,625-643`; `nav2_bringup/params/nav2_params.yaml:70` |
| Costmaps | `update_frequency` local **5 Hz**, global **1 Hz**; `publish_frequency` 2/1 Hz | La capa (memoria propia) | `nav2_params.yaml:191-192,233-234`; default 5.0 en `nav2_costmap_2d/src/costmap_2d_ros.cpp:135` |
| BT | `bt_loop_duration: 10` (ms) = tick a 100 Hz, solo supervisa | Blackboard | `nav2_params.yaml:46` |

- El planificador **siempre** arranca desde la pose actual salvo `use_start=true`: `nav2_msgs/action/ComputePathToPose.action:5`,
  `planner_server.cpp:327-331,537`. Cada replan es un camino nuevo; Nav2 **no** garantiza continuidad entre planes (por eso
  el BT los espacia y valida, ver sección 3).
- Interfaz de plugins (nav2_core): el controlador solo expone `setPlan(path)` y `computeVelocityCommands(pose, vel, goal_checker)`
  (`nav2_core/include/nav2_core/controller.hpp:99,114`); el planificador solo `createPlan(start, goal)`
  (`nav2_core/include/nav2_core/global_planner.hpp:77`). Separación limpia: el controlador **no conoce el mapa global ni replanifica**.

### Ciclo del `controller_server` (cada 1/20 s) [V] `controller_server.cpp:503-549`
1. Cancelación (516). 2. Espera a que el costmap local esté "current" (`isCurrent`, 527; si no, `ControllerTimedOut`).
3. `updateGlobalPath()` (534): si el BT mandó un goal nuevo (preempt) llama `setPlannerPath` con el camino nuevo (724-768).
4. `isGoalReached()` (536). 5. `computeAndPublishVelocity()` (541): pose del robot -> `progress_checker->check` (655) ->
`computeVelocityCommands(pose, twist_odom, goal_checker)` (666) -> publica Twist.
6. Si el plugin lanza `NoValidControl`: con `failure_tolerance>0` publica velocidad cero y espera hasta ese tiempo antes de
`PatienceExceeded` (675-692); yaml usa **0.3 s** (`nav2_params.yaml:75`), default 0.0 (`controller_server.cpp:65`).
7. `SimpleProgressChecker`: si no se movió `required_movement_radius`=0.5 m en `movement_time_allowance`=10 s -> `FailedToMakeProgress`
(`nav2_params.yaml:84-85`; `nav2_controller/plugins/simple_progress_checker.cpp:41-48,62-66`). Es el análogo de nuestro `ProgressMonitor`.

Cómo recibe el camino: el BT `FollowPath` copia `{path}` del blackboard al goal de la acción; si el camino cambia mientras corre,
marca `goal_updated_` y reenvía (`nav2_behavior_tree/plugins/action/follow_path_action.cpp:31-37,58-70`). El controlador ve el camino
nuevo en el paso 3 del loop, sin reiniciar.

**Qué adoptar**
- Camino persistente propio (lista de waypoints + índice del más cercano) que el controlador consume, separado del que lo genera.
- Dos frecuencias distintas: planificador lento y/o por evento (0.5-2 Hz), controlador rápido (10-20 Hz).
- Excepciones tipadas del controlador (`NoValidControl`) + tolerancia temporal (`failure_tolerance`) antes de escalar a recuperación:
  hoy nosotros pasamos de "sin camino" a recuperación sin ese colchón [I].
- Progress checker (distancia mínima en una ventana de tiempo) como detector de atasco; ya tenemos algo equivalente.

**Qué NO aplica a un dron**
- `isGoalReached` con tolerancia de yaw, `rotate_to_heading`, odometría 2D (x, y, theta): el dron es 3D y holonómico en XY.
- `controller_frequency` 20 Hz asume `cmd_vel` directo al motor; nuestro lazo interno es PX4 (setpoints de velocidad), basta 10 Hz si la latencia lo permite [I].

**Riesgos**
- Un camino persistente envejece: hay que invalidarlo con eventos (sección 3) o el dron sigue un camino que cruza obstáculos nuevos.
- Nav2 es 2D: no trae planificador global 3D. Habría que escribir A*/Theta* sobre `LocalMap3D` inflado [I]. (No leí nav2_smac/navfn/theta_star; que no hay 3D es [M]).

---------------------------------------------------------------------------------------------------------------------

## 2. Controlador local: DWB, MPPI, RPP

Todos reciben **(pose, velocidad actual, camino global podado)** cada ciclo; ninguno inventa el rumbo: lo puntúan contra el camino.

### 2.1 DWB (`nav2_dwb_controller`)
- **Ventana dinámica** [V]: `XYThetaIterator::startNewIteration(vel_actual, dt)` crea un iterador por eje alrededor de la velocidad
  actual acotado por aceleración/deceleración y min/max (`dwb_plugins/src/xy_theta_iterator.cpp:68-87`). `StandardTrajectoryGenerator`
  usa `dt = sim_time` (ventana ancha, `standard_traj_generator.cpp:106-110`); `LimitedAccelGenerator` usa `1/controller_frequency`
  (ventana estrecha = un ciclo de aceleración, `limited_accel_generator.cpp:82-86`).
- **Trayectorias**: velocidad constante proyectada `sim_time` (default 1.7 s, `standard_traj_generator.cpp:60`). Muestras por defecto
  vx 20, vy 5, vtheta 20 (`xy_theta_iterator.cpp:55-61`).
- **Evaluación**: suma ponderada de críticos; un crítico puede lanzar `IllegalTrajectoryException` (trayectoria descartada). Gana el
  de **menor** costo total (`dwb_local_planner.cpp:366-431,434-462`). Corto-circuito si ya supera al mejor (455-458).
- **Plan podado**: `prune_plan` true, `prune_distance` 2.0, `forward_prune_distance` 2.0; borra los puntos ya pasados y
  recorta el camino hacia adelante (`dwb_local_planner.cpp:88-95,486-520,557-558`). Los críticos de camino solo ven ese tramo.
- **Críticos** del yaml multirobot: `RotateToGoal 32, Oscillation, BaseObstacle 0.02, GoalAlign 0, PathAlign 0, PathDist 32, GoalDist 24`
  (`nav2_bringup/params/nav2_multirobot_params_1.yaml:118-126`). `BaseObstacle` descarta si pisa letal/inscrito/desconocido
  (`dwb_critics/src/base_obstacle.cpp:64-96`); `PathDist` ancla al camino.
- **Anti-vaivén explícito**: `OscillationCritic` (`dwb_critics/src/oscillation.cpp`). Tras cada comando registra el signo de vx/vy/theta;
  si el signo se **invierte** marca "solo positivo/solo negativo" (63-80) y **declara ilegal** cualquier trayectoria que vuelva al
  signo anterior (82-85, 222-230) hasta que el robot se mueva `oscillation_reset_dist` 0.05 m, gire 0.2 rad, o pase
  `oscillation_reset_time` (default -1 = desactivado) (101-111, 176-199). Strafe/giro solo cuentan si `|vx| <= x_only_threshold` 0.05 (215-218).
- **Sin trayectoria válida**: `NoLegalTrajectoriesException` -> `NoValidControl` (`dwb_local_planner.cpp:346-361,417-427`) -> `failure_tolerance`.

### 2.2 MPPI (`nav2_mppi_controller`) - el de bringup
- **Dependencia de la velocidad actual** [V]: estado inicial = `robot_speed` (`optimizer.cpp:230`, `updateInitialStateVelocities` 324-333);
  la secuencia de control se recorta por límites de aceleración **paso a paso** desde `control_sequence_(0)` (`applyControlSequenceConstraints`, 282-314).
- **Candidatos**: `batch_size` 2000 trayectorias = secuencia actual + ruido gaussiano (`vx_std` 0.2, `wz_std` 0.4), `time_steps` 56 x `model_dt` 0.05 = **2.8 s**
  (`noise_generator.cpp:65-73`; `nav2_params.yaml:99-101,107-109`).
- **Consistencia entre ciclos (clave anti-zigzag)** [V]:
  1. **Warm start**: `control_sequence_` persiste y se **desplaza un paso** cada ciclo (`shiftControlSequence`, `optimizer.cpp:187-189,242-260`);
     esto exige `controller_period == model_dt` (117-135; en yaml 20 Hz y 0.05 s).
  2. El ruido se suma **alrededor de la secuencia previa**, no de cero (`noise_generator.cpp:71-73`).
  3. **Promedio softmax** ponderado por costo (`temperature` 0.3), no un argmin: el resultado cambia suave (`optimizer.cpp:441-446`).
  4. **Filtro Savitzky-Golay** de 9 puntos sobre la secuencia (`optimizer.cpp:182`; `tools/utils.hpp:446-453`).
  5. Críticos de camino (`PathAlign`, `PathFollow`, `PathAngle`) lo mantienen cerca del camino global (`nav2_params.yaml:124-181`).
- **Costos** (`nav2_params.yaml`): Constraint 4.0 (134), Goal 5.0 (138), GoalAngle 3.0 (143), PreferForward 5.0 (148), **Cost 3.81** (153),
  **PathAlign 14.0** (163), PathFollow 5.0 (172), PathAngle 2.0 (178). `CostCritic` lee el costmap inflado: colisión = 1e6, "casi colisión"
  (>=253) suma `critical_cost` 300 (`critics/cost_critic.cpp:28-32,167-200`). Es **costo gradual**, no binario.
- **Sin trayectoria válida**: si **todas** colisionan (`fail_flag`, `cost_critic.cpp:218`) -> `fallback()`: resetea y reintenta hasta
  `retry_attempt_limit` (1) y luego `NoValidControl` (`optimizer.cpp:203-220`).
- Modelo `Omni` existe (holonómico, XY+yaw) (`optimizer.cpp:471-478`); relevante para un dron en XY [V]. `iteration_count: 1` (`nav2_params.yaml:114`).

### 2.3 Regulated Pure Pursuit (RPP)
- **No evita obstáculos**: sigue el camino; si la velocidad comandada colisiona a lo largo del arco hasta la "zanahoria" lanza
  `NoValidControl("...collision ahead!")` (`regulated_pure_pursuit_controller.cpp:276-280`). Chequeo: simula `projection_time = resolución/|v|` hasta
  `max_allowed_time_to_collision_up_to_carrot` (default **1.0 s**) o hasta la zanahoria (`collision_checker.cpp:48-125`; `parameter_handler.cpp:61-63`).
- **Sin zigzag por construcción**: apunta a un punto del camino a `lookahead_dist` (0.6; con escala por velocidad entre 0.3 y 0.9, `lookahead_time` 1.5)
  (`parameter_handler.cpp:41-48`; `regulated_pure_pursuit_controller.cpp:138-145`); el camino se poda (`path_handler.cpp:122`). No hay búsqueda: no hay empates.
- **Reduce velocidad** [V] (`applyConstraints`, 455-484): `min(curvatura, costo)`, piso `regulated_linear_scaling_min_speed` 0.25.
  - Curvatura: si radio < `regulated_linear_scaling_min_radius` 0.9 reduce proporcionalmente (`regulation_functions.hpp:42-51`).
  - Cercanía a obstáculo: del costo en la pose invierte la fórmula de inflación para obtener distancia `d` y escala `v*gain*d/cost_scaling_dist`
    si `d < cost_scaling_dist` 0.6 (`regulation_functions.hpp:61-85`; defaults `parameter_handler.cpp:65-78`).
  - Aproximación al goal: `approach_velocity_scaling_dist` 0.6 (`regulation_functions.hpp:93-134`).

**Qué adoptar**
- **Referencia de camino + estado**: es lo que mata el vaivén. Cualquier variante: puntuar candidatos contra el camino (PathAlign/PathDist) y/o warm start.
- **Anti-inversión explícita** (OscillationCritic): bloquear el lado opuesto hasta mover `d` metros o `t` segundos. Trivial de implementar en `LocalPlanner` [I].
- **Promedio/filtrado** del comando en vez de argmin puro (softmax + SG), o al menos un filtro de primer orden sobre la velocidad publicada [I].
- **Costo gradual** de cercanía a obstáculos y **regulación de velocidad por clearance** (RPP `costConstraint`), en vez de binario inflate/hard_inflate.
- Colisión chequeada hasta un horizonte temporal finito (RPP 1.0 s) en vez de `v_max*horizon` fijo (nuestro `reach = 10 m`, `local_planner.py:153`).

**Qué NO aplica a un dron**
- Todo lo de diff-drive/Ackermann: `rotate_to_heading`, `PreferForward`, `Twirling`, radio mínimo de giro, `min_theta_velocity_threshold`.
- RPP tal cual: el dron puede ir de lado/atrás sin girar; su "curvatura" es limitación de aceleración lateral, no cinemática de ruedas.
- Los costmaps 2D: ellos puntúan celdas en el plano; nosotros tenemos z (altitud) y podemos esquivar por arriba [I].

**Riesgos**
- MPPI cuesta CPU (2000x56 por ciclo, `xtensor`); en Python/numpy hay que bajar `batch_size` y vectorizar [I].
- Oscillation-lock puede **atrapar** al dron en un rincón; necesita reset por distancia/tiempo y salida a recuperación (DWB lo hace con reset 0.05 m/0.2 rad).
- Warm start requiere periodo de control constante (Nav2 lo impone con excepción, `optimizer.cpp:132-134`); con jitter hay que re-muestrear la secuencia por tiempo real [I].

---------------------------------------------------------------------------------------------------------------------

## 3. Ciclo de vida del camino y replanificación (BT)

Árbol por defecto `navigate_to_pose_w_replanning_and_recovery.xml` [V]:
```
RecoveryNode(6) NavigateRecovery                                   :9
  PipelineSequence NavigateWithReplanning                          :10
    RateController hz=1.0 -> RecoveryNode(1){ComputePathToPose}    :13-20
    RecoveryNode(1) FollowPath                                     :22
  ReactiveFallback{ GoalUpdated, RoundRobin[Clear, Spin, Wait, BackUp] }  :35-46
```
- `PipelineSequence`: cuando un hijo devuelve RUNNING y se vuelve a tickear el padre, vuelve a tickear los anteriores y sigue con el siguiente
  (`nav2_behavior_tree/plugins/control/pipeline_sequence.cpp:36-67`). Así el plan se **refresca a 1 Hz mientras FollowPath sigue corriendo**.
- `RateController`: tickea al hijo la primera vez y cuando pasa el periodo; entre medio devuelve su estado previo sin tickear (`decorator/rate_controller.cpp:41-85`).
- **Variantes** del repo [V]: `nav_to_pose_with_consistent_replanning_and_if_path_becomes_invalid.xml:12-27` = `RateController 2 Hz` y dentro
  `Fallback{ ReactiveSequence[ !PathExpiringTimer(10 s), !GlobalUpdatedGoal, IsPathValid ], ComputePathToPose }`: **solo replanifica** si el camino
  expiró (10 s sin cambiar), si cambió el goal o si dejó de ser válido. Otras: `navigate_w_replanning_distance.xml:10` (`DistanceController 1.0` m),
  `navigate_w_replanning_speed.xml:10` (`SpeedController`), `..._only_if_goal_is_updated`, `..._only_if_path_becomes_invalid` (`RateController 1.0`, :9).
- **`IsPathValid`**: servicio del planner; desde el punto del camino **más cercano al robot** comprueba celdas del costmap global; inválido si encuentra
  LETHAL (o INSCRIBED si el robot es circular) (`nav2_planner/src/planner_server.cpp:654-720`; `nav2_behavior_tree/plugins/condition/is_path_valid_condition.cpp:39-61`).
  Empezar en el más cercano evita invalidar por lo ya recorrido (comentario 684-688).
- **`PathExpiringTimer`**: SUCCESS si pasaron N s desde que el path cambió; el timer se reinicia al cambiar el camino (`condition/path_expiring_timer_condition.cpp:45-66`).
- **`GoalUpdated`**: compara goal actual vs último visto (`condition/goal_updated_condition.cpp:41-43`); en recuperación aborta el round-robin si el goal cambió.
- **`TruncatePathLocal`**: recorta el camino a `distance_forward`/`distance_backward` alrededor de la pose más cercana (con `max_robot_pose_search_dist` para
  poda monótona) (`action/truncate_path_local_action.cpp:42-106`). **Existe pero ningún XML del repo lo usa** (búsqueda en `behavior_trees/` sin resultados) [V].
- `PathLongerOnApproach` + `CancelControl` + `Wait`: si el camino nuevo es >2x más largo cerca del goal, pausa 5 s por si el obstáculo se va
  (`navigate_to_pose_w_replanning_goal_patience_and_recovery.xml:20-28`).

**Qué adoptar**
- Replanificar **por eventos**: `IsPathValid` (barato, solo lectura de costos a lo largo del camino) + timer de expiración + cambio de goal; no por tick.
- `RateController` como tope duro de frecuencia de replan (aun si hay eventos).
- Esperar-y-ver antes de dar un rodeo largo (`PathLongerOnApproach`): obstáculos dinámicos desaparecen; evita saltar de lado a lado.
- Mantener el camino en el blackboard de `py_trees` (`bb.path`) y que los nodos de navegación sean "FollowPath" (consumen) y "ComputePath" (producen).

**Qué NO aplica a un dron**
- `ClearEntireCostmap` como recuperación genérica (ver sección 5): borrar memoria de obstáculos en vuelo es arriesgado.
- Frecuencias de 1 Hz asumen robots lentos (0.26-0.5 m/s en yaml); a 5 m/s (nuestro `v_max`) un plan de 1 s son 5 m [I]. Hay que replanificar por evento más rápido.

**Riesgos**
- `IsPathValid` es binario sobre el costmap: con nuestro mapa con decay, un obstáculo parpadeando invalida/valida el camino y reintroduce el vaivén; hace falta histéresis
  (invalidar con N ticks consecutivos o con celdas de confianza alta) [I].
- Un plan nuevo puede cambiar de lado respecto al anterior (Nav2 no lo impide). Añadir costo por "desviación del camino previo" o conservar el lado [I].

---------------------------------------------------------------------------------------------------------------------

## 4. Costmap (`nav2_costmap_2d`)

### 4.1 Marcado, raytracing, limpieza [V]
- **Marcado**: cada punto del cloud dentro de `[min_obstacle_height, max_obstacle_height]` (default 0.0/2.0, `plugins/obstacle_layer.cpp:85-86`)
  y a distancia `[obstacle_min_range, obstacle_max_range]` (defaults 0.0/**2.5**, 154-155) pone `LETHAL_OBSTACLE` (254) (`obstacle_layer.cpp:473-530`).
- **Raytracing**: los observation sources con `clearing: true` (default **false**, 153) trazan rayos desde el sensor hasta cada punto, limitado por
  `raytrace_max_range` (default **3.0**, 156) y ponen `FREE_SPACE` en las celdas atravesadas (`obstacle_layer.cpp:646-727`).
- **La capa es persistente**: la celda marcada sigue LETHAL hasta que un rayo la limpia (no hay decaimiento por tiempo). Solo "olvida" por (a) raytrace,
  (b) salir de la ventana rodante (`updateOrigin`, 425-429), (c) `reset`/`ClearEntireCostmap`, (d) limpieza bajo el footprint (`footprint_clearing_enabled`, 84, 543-569).
- **`observation_persistence`** (default 0.0, `obstacle_layer.cpp:146`): cuánto se guardan las **observaciones crudas** del buffer; con 0 solo queda la última
  (`src/observation_buffer.cpp:187-205`). **`expected_update_rate`** (default 0.0, 147): si el sensor tarda más que eso, la capa queda "no current" (`observation_buffer.cpp:212-232`),
  y el `controller_server` espera/falla por timeout (`controller_server.cpp:527-531`). Es un **watchdog de sensor**, no un olvido.
- **Capa voxel** (`plugins/voxel_layer.cpp`): grid 3D por columna de **máx. 16 voxels** de z (bitmask de 32 bits, `voxel_grid.hpp:50-53`). Defaults `z_voxels` 10,
  `z_resolution` 0.2, `origin_z` 0, `unknown_threshold` 15, `mark_threshold` 0 (69-73); bringup: 16 voxels de 0.05 m (`nav2_params.yaml:210-213`).
  Marca el voxel y, si el nº de voxels marcados de la columna **>= mark_threshold**, pone LETHAL en la celda 2D (`voxel_grid_.markVoxelInMap`, `voxel_layer.cpp:236-243`).
  El **raytracing es 3D** (`clearVoxelLineInMap`, 408-412). **Resultado final = costmap 2D**: la z se colapsa; un obstáculo a cualquier altura de la columna bloquea la celda.
- **Costos** (`include/nav2_costmap_2d/cost_values.hpp:70-74`): FREE 0, hasta 252 = inflado, **253 INSCRIBED** (centro del robot a <= radio inscrito => colisión segura),
  **254 LETHAL**, 255 NO_INFORMATION.
- **Inflación** (`inflation_layer.hpp:150-163`): d=0 -> 254; `d <= r_inscrito` -> 253; si no `252*exp(-k*(d - r_inscrito))` hasta `inflation_radius`.
  Defaults de código `inflation_radius` 0.55, `cost_scaling_factor` 10.0 (`plugins/inflation_layer.cpp:93-94`); bringup 0.70 / **3.0** (`nav2_params.yaml:203-204,260-261`).
  Ejemplo aritmético: con k=3, a 0.5 m del borde inscrito el costo es ~56 (exp(-1.5)·252). k grande = campana estrecha, k chico = campo de repulsión ancho.

### 4.2 Comparación con `LocalMap3D`
| Aspecto | Nav2 | Nuestro mapa |
|---|---|---|
| Olvido | Por **evidencia de espacio libre** (rayo) o salida de ventana | Solo por tiempo (vida media), sin rayos |
| Acumulación | Binaria (LETHAL) | Confianza creciente con detecciones repetidas (más rica) |
| Z | Voxel -> columna -> 2D | Voxel 3D real, filtrado por `band` ±0.6 m en el planner (`local_planner.py:52`) |
| Costo | Gradiente exponencial + regulación | Binario (`inflate`/`hard_inflate`) + score de clearance |
| Salud del sensor | `expected_update_rate` => costmap "no current" | `sensor_timeout`/`map_timeout` (`local_planner_node.py:77,150`) |

**Qué adoptar**
- **Limpieza activa por raytracing** desde el sensor (lidar), manteniendo el decay como respaldo. Un obstáculo que ya no está se borra en el siguiente barrido en vez de
  esperar `memory_time` (8 s, `local_map.py:46`). Esto reduce los obstáculos fantasma que provocan el vaivén.
- Para los **conos**: un cono con lectura `d` implica que el cuerpo del cono hasta `d` está libre; se puede limpiar ahí [I] (hoy solo marcamos un arco, `local_map.py:21-36`).
- **Inflación con gradiente** (exponencial) usada como costo continuo en el score, no solo como umbral.
- `expected_update_rate`: marcar el mapa "no current" y frenar/hover si el sensor se atrasa (fail-safe).
- Nav2 usa **ventana rodante** local pequeña (3x3 m, 0.05 m; `nav2_params.yaml:196-198`); nosotros 20x20x10 m a 0.25 m: es otro régimen (velocidad 10x).

**Qué NO aplica a un dron**
- Colapsar z a 2D: pierde la opción de volar por encima/debajo. Usar la capa 3D, o 2.5D por bandas de altura [I].
- `robot_radius` 0.22 y celdas de 5 cm: nuestro margen es ~1.5-2 m (`bt_nodes.py:25`, `local_planner.py:49`), así que la inflación es del orden de metros.
- `track_unknown_space`/`NO_INFORMATION` como bloqueante: para un dron, "desconocido" frente a su rumbo es riesgoso pero no siempre un muro [I].

**Riesgos**
- Raytracing con lidar escaso o con ruido borra obstáculos reales (rayos que "atraviesan" por huecos entre haces). Nav2 acota con `raytrace_max_range`/`min_range`; hay que
  limitar el borrado a rayos con retorno y a rango efectivo [I].
- Si borramos por rayos y además decae, el comportamiento depende de ambas constantes: validar con rosbag.

---------------------------------------------------------------------------------------------------------------------

## 5. Comportamientos de recuperación (`nav2_behaviors`) y su encadenado

- **Estructura**: acción con loop propio `cycle_frequency` (default 10.0, `include/nav2_behaviors/timed_behavior.hpp:75,236-262`; yaml 10.0 `nav2_params.yaml:304`).
- **BackUp** = `DriveOnHeading<BackUp>` (`include/nav2_behaviors/plugins/back_up.hpp:28`). `onRun` fuerza dirección/velocidad negativas, solo eje x (`plugins/back_up.cpp:22-32`).
  **Sí chequea colisión**: en cada ciclo simula hacia atrás `simulate_ahead_time` (yaml **2.0 s**, `nav2_params.yaml:320`) en el costmap **local** y falla con `COLLISION_AHEAD`
  si hay obstáculo (`drive_on_heading.hpp:141-145,166-195,156`). Termina por distancia (`:124-127`) o `time_allowance` -> `TIMEOUT` (`:99-106`). (El chequeo se hace **durante** la
  maniobra, no hay una verificación previa separada: la primera iteración lo hace antes de publicar velocidad.)
- **Spin**: igual patrón con `isCollisionFree` y `COLLISION_AHEAD` (`plugins/spin.cpp:99-157,162-185`). **Wait**: solo espera `wait_duration` (`plugins/wait.cpp:37-49`), nunca falla.
- **Encadenado en el BT** [V] (`navigate_to_pose_w_replanning_and_recovery.xml`):
  - Recuperaciones de contexto en el propio nodo: `RecoveryNode(1)` que ante fallo del plan/controlador **y** `WouldAPlannerRecoveryHelp/WouldAControllerRecoveryHelp`
    (según el error code) limpia el costmap correspondiente y reintenta una vez (14-28).
  - Recuperación global: `ReactiveFallback{ GoalUpdated, RoundRobin }` (35-46). `RoundRobin` **avanza un hijo por cada fallo** y recuerda el índice
    (`control/round_robin_node.cpp:34-50`): fallo 1 = limpiar costmaps, fallo 2 = `Spin 1.57 rad`, fallo 3 = `Wait 5 s`, fallo 4 = `BackUp 0.30 m @ 0.15 m/s` (38-44).
    Tras **cada** recuperación el `NavigateRecovery` (`RecoveryNode number_of_retries=6`, línea 9) **reintenta toda la navegación (re-plan + FollowPath)**.
  - `GoalUpdated` en el `ReactiveFallback` aborta la recuperación si llega un goal nuevo.

| | Nav2 | Nuestro sistema |
|---|---|---|
| Orden | round robin: clear -> spin -> wait -> backup (una por fallo) | wait 3 s -> backup 2 s dentro de cada ronda (`bt_nodes.py:35-36,263-286`) |
| Reintento | tras **cada** acción, re-plan completo y FollowPath | tras cada ronda, vuelve a evaluar el árbol (NavegacionSegura) |
| Tope | 6 reintentos del `RecoveryNode` (XML:9) | 3 rondas (`recovery_max_attempts`), olvido a los 30 s (`bt_nodes.py:37-38,250-251`) |
| Precondición backup | colisión simulada 2 s adelante en costmap local | `rear_free = back > d_seguridad + hysteresis` (`bt_nodes.py:273`) |
| Aborto | falla la acción de navegación (el cliente decide) | vuelo a casa |

Nuestra secuencia ya es una buena traducción; lo que falta es: **(a)** limpiar/relajar el mapa como primera recuperación (con cuidado, ver abajo), **(b)** recuperaciones
**variadas** (Nav2 mezcla clear/spin/wait/backup; nosotros siempre wait+backup), **(c)** re-plan global tras cada recuperación, **(d)** salida por `GoalUpdated`.

**Qué adoptar**: round-robin con contadores por tipo de error (`WouldAControllerRecoveryHelp`: no todo error se arregla limpiando); reintento completo tras recuperar;
colisión simulada con horizonte `simulate_ahead_time`; abortar la recuperación si el goal cambia.

**Qué NO aplica a un dron**: `Spin` como giro in situ para desatascar; sí sirve **girar el yaw para barrer el sensor cónico** (6 conos fijos al cuerpo) [I]. `BackUp` en un dron es solo velocidad
opuesta al rumbo (sin radio de giro) y depende de que atrás haya sensor: hoy el "atrás" viene del lidar o del cono trasero (`perception_node.py:23-25`). `Wait` cuesta batería y es sensible al viento.

**Riesgos**: `ClearEntireCostmap` en un dron borra la memoria de obstáculos y puede estrellarlo al reintentar; preferir "limpiar solo celdas de baja confianza" o "bajar la confianza" [I].
El round-robin con memoria de índice puede repetir la misma acción inútil; Nav2 tiene el mismo defecto (no mide el éxito de cada recuperación).

---------------------------------------------------------------------------------------------------------------------

## 6. Collision Monitor (`nav2_collision_monitor`)

- **Posición en la cadena** [V]: nodo **aparte** entre el controlador/smoother y la base: lee `cmd_vel_in_topic` (`cmd_vel_smoothed`) y publica `cmd_vel_out_topic` (`cmd_vel`)
  (`params/collision_monitor_params.yaml:5-6`; `nav2_params.yaml` sección `collision_monitor`). Reacciona **en el callback de cada `cmd_vel`** (`src/collision_monitor_node.cpp:195-203`), con
  sus propias fuentes (`scan`, `pointcloud`, `range`) y **no usa los costmaps** (`observation_sources`, `collision_monitor_params.yaml:91-102`).
- **Acciones por polígono** (`include/nav2_collision_monitor/types.hpp:67-71`): `STOP` (v=0), `SLOWDOWN` (v*ratio), `LIMIT` (tope absoluto manteniendo curvatura), `APPROACH`
  (mantener `time_before_collision` simulando la velocidad actual con `simulation_time_step`), `DO_NOTHING`. Cada polígono se activa si hay >= `min_points` puntos dentro
  (`collision_monitor_node.cpp:524-581`); gana la acción **más restrictiva** (`safe_vel < req_vel`, 547,571,601). Existe `velocity_polygon` (zona según el régimen de velocidad)
  (`collision_monitor_params.yaml:55-90`).
- **APPROACH**: `change_ratio = collision_time / time_before_collision`, escala la velocidad (`collision_monitor_node.cpp:583-610`; `src/polygon.cpp:255-290`).
  Bringup: footprint, `time_before_collision` **1.2 s**, `min_points` 6 (`nav2_params.yaml:392-394`).
- **Fail-safe por fuente inválida** [V]: si el dato de un sensor está caducado (`source_timeout` 1.0 s en bringup, 382) o no hay TF, publica **STOP** ("invalid source") (`collision_monitor_node.cpp:437-447`).
- Si la velocidad pedida ya es cero, republica la parada hasta `stop_pub_timeout` (2.0 s) (`collision_monitor_node.cpp:214-232`; `nav2_params.yaml:384`).
- Para pointcloud filtra por altura `min_height`/`max_height` (`src/pointcloud.cpp:129-134`) y luego trabaja en 2D (polígonos planos). [V]. Existe `collision_detector` que solo **avisa** sin tocar `cmd_vel` (`params/collision_detector_params.yaml`; nodo `src/collision_detector_node.cpp`; contenido no leído en detalle).

**Qué adoptar** (es un buen modelo para nuestra "emergencia")
- Capa **independiente** del planificador: nodo que filtra el setpoint de velocidad final antes de PX4; sin depender del mapa con memoria ni del BT (hoy la emergencia vive dentro del BT
  y usa el mapa recordado, `bt_nodes.py:47,129-148`) [I].
- Zonas **escalonadas** en lugar de solo "hover": LIMIT/SLOWDOWN en la zona exterior, STOP en la interior, APPROACH por tiempo-a-colisión (equivale a `d_seguridad` dinámico con la velocidad).
- **Fail-safe por dato caducado** (STOP/hover) y `min_points` para rechazar ruido de un punto.
- Resolver el conflicto "emergencia vs recuperación": el monitor solo **recorta** velocidad; el BT/planner decide después (no hay doble mando).

**Qué NO aplica a un dron**
- "STOP" no frena al instante: la distancia de frenado es `v²/(2·a)`; los polígonos deben depender de la velocidad (como `velocity_polygon`/`APPROACH`), no fijos [I].
- Polígonos 2D en el plano base: nosotros necesitamos zonas 3D (cilindro/elipsoide + arriba/abajo).
- Hover en estado `STOP` no es "seguro" si hay viento o el obstáculo se mueve hacia el dron: nuestra emergencia ya **se aleja** (`ActionHoverEmergencia`, `bt_nodes.py:178-229`), cosa que Nav2 no hace; conservarlo como
  acción de la zona interior.

**Riesgos**: el monitor sin coordinación con el planner provoca "frena-arranca" (el planner sigue pidiendo velocidad); Nav2 lo mitiga con `APPROACH` que modula en vez de cortar. Si el sensor de la emergencia es el
mismo con ruido, genera falsos STOP: usar `min_points` y confirmación temporal [I].

---------------------------------------------------------------------------------------------------------------------

## 7. Valores de referencia (todos [V], de `nav2_bringup/params/nav2_params.yaml` salvo indicación)

| Parámetro | Valor | Ruta:línea |
|---|---|---|
| `controller_frequency` | 20.0 Hz | `nav2_params.yaml:70` |
| `failure_tolerance` | 0.3 s (default código 0.0) | `nav2_params.yaml:75`; `controller_server.cpp:65` |
| Progress checker | 0.5 m en 10 s | `nav2_params.yaml:84-85` |
| `bt_loop_duration` | 10 ms | `nav2_params.yaml:46` |
| Replan BT | `RateController` 1 Hz (default) / 2 Hz (variante consistent) | `navigate_to_pose_w_replanning_and_recovery.xml:13`; `nav_to_pose_with_consistent_...xml:12` |
| `PathExpiringTimer` | 10 s | `nav_to_pose_with_consistent_...xml:17` |
| `expected_planner_frequency` (solo warning) | 20.0 | `nav2_params.yaml:280` |
| Planner | `NavfnPlanner`, `tolerance` 0.5, `use_astar` false, `allow_unknown` true | `nav2_params.yaml:284-287` |
| Costmap local | 5 Hz, publica 2 Hz, 3x3 m, 0.05 m, `robot_radius` 0.22 | `nav2_params.yaml:191-199` |
| Costmap global | 1 Hz, publica 1 Hz, `track_unknown_space` true | `nav2_params.yaml:233-239` |
| Inflación (bringup) | radius 0.70, `cost_scaling_factor` 3.0 (default código 0.55 / 10.0) | `nav2_params.yaml:203-204,260-261`; `inflation_layer.cpp:93-94` |
| Fuente sensor | `obstacle_max_range` 2.5, `raytrace_max_range` 3.0, `clearing`+`marking` true, `max_obstacle_height` 2.0 | `nav2_params.yaml:215-223,244-253` |
| Voxel | `z_voxels` 16, `z_resolution` 0.05, `mark_threshold` 0 | `nav2_params.yaml:210-213` |
| MPPI horizonte | `time_steps` 56 x `model_dt` 0.05 = 2.8 s, `batch_size` 2000 | `nav2_params.yaml:99-101` |
| MPPI dinámica | `vx_max` 0.5, `vx_min` -0.35, `wz_max` 1.9, `ax_max` ±3.0, `temperature` 0.3, `gamma` 0.015 | `nav2_params.yaml:102-118` |
| MPPI ruido | `vx_std` 0.2, `vy_std` 0.2, `wz_std` 0.4 | `nav2_params.yaml:107-109` |
| MPPI críticos (peso) | Constraint 4.0, Goal 5.0, GoalAngle 3.0, PreferForward 5.0, Cost 3.81, PathAlign 14.0, PathFollow 5.0, PathAngle 2.0 | `nav2_params.yaml:134,138,143,148,153,163,172,178` |
| MPPI `CostCritic` | `near_collision_cost` 253, `critical_cost` 300, `collision_cost` 1e6 | `nav2_params.yaml:153-157` |
| MPPI poda del camino | `prune_distance` 1.7 | `nav2_params.yaml:115` |
| DWB (multirobot) | `sim_time` 1.7, vx/vy/vtheta samples 20/5/20, PathDist 32, GoalDist 24, BaseObstacle 0.02 | `nav2_multirobot_params_1.yaml:108-124` |
| DWB poda / oscilación | prune 2.0/2.0; reset 0.05 m, 0.2 rad, tiempo -1 | `dwb_local_planner.cpp:88-95`; `oscillation.cpp:101-111` |
| RPP (defaults código) | lookahead 0.6 (0.3-0.9), `lookahead_time` 1.5, `desired_linear_vel` 0.5, `min_radius` 0.9, `min_speed` 0.25, `cost_scaling_dist` 0.6, `max_allowed_time_to_collision` 1.0 | `nav2_regulated_pure_pursuit_controller/src/parameter_handler.cpp:39-78` |
| Behaviors | `cycle_frequency` 10, `simulate_ahead_time` 2.0, backup 0.30 m @ 0.15 m/s, spin 1.57, wait 5 s | `nav2_params.yaml:304,320`; `...replanning_and_recovery.xml:42-44` |
| Recovery tope | `NavigateRecovery` 6 reintentos | `...replanning_and_recovery.xml:9` |
| Velocity smoother | 20 Hz, accel [2.5, 0, 3.2] | `nav2_params.yaml:361,367` |
| Collision monitor | `time_before_collision` 1.2 s, `min_points` 6, `source_timeout` 1.0, `stop_pub_timeout` 2.0 | `nav2_params.yaml:382-394` |

Escala: estos valores son para robots a 0.26-0.5 m/s. No son transferibles tal cual a 5 m/s; sirven como **proporciones** (horizonte ~ 2-3 s, margen ≈ varios radios, planner 5-20x más lento que el controlador).

---------------------------------------------------------------------------------------------------------------------

## Recomendación para nuestro sistema (plan priorizado, máx. 8)

1. **Medir el vaivén antes de tocar** [I]: contar inversiones de signo de la velocidad lateral/omega por vuelo (ya hay `flown_path`, `local_planner_node.py:76,115`) para tener
   una línea base y validar cada paso. Nav2 mide en el mismo espíritu con el progress checker.
2. **Anti-inversión estilo `OscillationCritic`** (rápido, bajo riesgo): al elegir un lado de esquiva, prohibir arcos del signo contrario hasta recorrer `d` m o pasar `t` s
   (`oscillation.cpp:63-90,176-199,222-230`). Aplica a dron (es lógica pura en `LocalPlanner`). Sustituye `_prev_omega=None` al pasar a FREE por un "lado bloqueado" con reset.
3. **Camino de referencia persistente + planificador global lento** (el cambio de fondo): A*/Theta* sobre una proyección 2.5D inflada de `LocalMap3D`, producido a 1-2 Hz o por evento,
   guardado en el blackboard; el local planner lo **consume** (puntúa contra él con críticos tipo PathAlign/PathDist) en vez de la recta al goal. Imita `ComputePathToPose`/`FollowPath` y
   `PipelineSequence`. Aplica con adaptación 3D; Nav2 no trae el planificador 3D [M], hay que escribirlo.
4. **Replanificación por eventos con histéresis**: `IsPathValid` desde el punto más cercano (planner_server.cpp:654-720) + expiración (10 s) + cambio de goal, tope con `RateController`.
   Exigir N ciclos consecutivos de invalidez y conservar el lado del plan anterior (costo de desviación). Evita que el mapa parpadeante cambie el plan.
5. **Suavizar la salida**: pasar de argmin a promedio ponderado (softmax, `optimizer.cpp:441-446`) de los arcos válidos y/o filtro (SG/exponencial) + warm start del mejor omega con
   corrimiento temporal (`optimizer.cpp:242-260`). Costo gradual de clearance y velocidad regulada por proximidad (RPP `regulation_functions.hpp:61-85`) en lugar de `inflate`/`hard_inflate` binarios.
6. **Mapa**: añadir limpieza por raytracing (lidar, y "espacio libre" dentro del cono medido) conservando el decay como respaldo; `expected_update_rate` como watchdog del sensor
   (`observation_buffer.cpp:212-232`). Con límites de rango para no borrar obstáculos reales. Mantener la z 3D (no colapsar como la capa voxel).
7. **Recuperación tipo `RoundRobin` + reintento completo**: variar acciones (bajar confianza de celdas viejas -> esperar -> yaw de barrido -> retroceder), re-planificar tras cada una, `failure_tolerance`
   ~0.3-1 s antes de escalar, salida por `GoalUpdated`. Ya tenemos precondición de colisión en el retroceso (`bt_nodes.py:273`, análoga a `drive_on_heading.hpp:141-195`). No imitar `ClearEntireCostmap` literal.
8. **Emergencia como "collision monitor" separado**: nodo que filtra el setpoint final con zonas escalonadas dependientes de la velocidad (SLOWDOWN/LIMIT/STOP/APPROACH), sensores directos (no mapa con memoria),
   STOP/hover ante dato caducado y `min_points` + confirmación temporal. Conservar la maniobra de alejarse, que Nav2 no tiene.

No imitar en un dron: diff-drive/Ackermann (rotate-to-heading, PreferForward, Twirling), costmap 2D plano, Spin in situ salvo para barrer el sensor, frecuencias de 1 Hz con velocidades de 5 m/s.

Límites de esta revisión: no leí `nav2_smac_planner`, `navfn`, `theta_star` (afirmación sobre la ausencia de planificador 3D es [M]); no ejecuté nada; los valores de `nav2_params.yaml` son
de bringup (tuning del TurtleBot3) y no un "default universal".
