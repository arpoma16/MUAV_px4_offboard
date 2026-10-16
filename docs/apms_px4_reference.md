# AutoAPMS + PX4 como referencia para integrar el árbol de comportamiento con PX4

Fuentes (clones locales, solo lectura): `auto-apms-px4/` (rama `release/1.17`) y `auto-apms/` (rama `master`, v1.6.0),
más `px4-ros2-interface-lib/` (librería `px4_ros2` en la que se apoyan). Todas las rutas son relativas a `work/` salvo las de
nuestro sistema (`MUAV_px4_offboard/muav_px4_offboard/...`, abreviadas `muav/...`).
Abreviaturas de rutas: `apx4/` = `auto-apms-px4/auto_apms_px4/`, `apms/` = `auto-apms/`, `px4ros2/` = `px4-ros2-interface-lib/px4_ros2_cpp/`.

Convención de marcas (igual que `nav2_reference.md`):
- **[V]** verificado leyendo código/yaml (con ruta:línea).
- **[M]** de memoria, NO verificado en estos clones.
- **[I]** inferencia / propuesta mía para el dron, no es algo que AutoAPMS haga.

Aviso de alcance (importante, leelo antes de seguir):
1. **No se compiló ni ejecutó nada.** `auto-apms/`, `auto-apms-px4/` y `px4-ros2-interface-lib/` tienen `COLCON_IGNORE` (los dos primeros
   no están en `install/`), y `behaviortree_cpp` no está en `/opt/ros/jazzy/share`. Todo es lectura de código [V].
2. **AutoAPMS-PX4 NO hace evitamiento de obstáculos.** Grep de `obstacle|avoid|collision|costmap|nav2` sin resultados en el código de
   `auto-apms-px4` ni en ningún `.md` de ambos repos (en `auto-apms` solo hay coincidencias de "collision" de nombres/plugins, no de navegación).
   No es una alternativa a lo que vimos en Nav2: es la **capa de integración BT <-> PX4**. Lo que aporta es otra cosa (sección 7).
3. Versiones: `auto-apms-px4` fija `px4_msgs` y `px4-ros2-interface-lib` en `release/1.17` (`auto-apms-px4/dependencies.repos`).
   Nuestro `px4_msgs` está en `main` y trae `VEHICLE_CMD_SET_NAV_STATE`, `COMPONENT_MODE_EXECUTOR_START` y el topic `vehicle_command_mode_executor`
   (`px4_msgs/msg/VehicleCommand.msg:130,252,254`) [V]. Que el resto de mensajes coincida con lo que esperan no lo comprobé.

---------------------------------------------------------------------------------------------------------------------

## 0. Diagnóstico de nuestro sistema (lo que vamos a comparar)

| Hecho nuestro [V] | Dónde |
|---|---|
| BT en `py_trees` armado por código (sin XML), tick a 10 Hz con un timer del nodo | `muav/bt/bt_tree.py:33-82`; `muav/bt/offboard_mission_bt.py:56,127-128` |
| El control de vuelo es **modo OFFBOARD**: un bridge a 20 Hz publica `OffboardControlMode` + un setpoint (Goto *o* Trajectory-velocidad) leído del blackboard | `muav/bt/px4_offboard_bridge.py:40,65-92` |
| Si el BT deja de tickear > 1 s el bridge mantiene posición (watchdog propio) | `px4_offboard_bridge.py:41,70-77` |
| Comandos a PX4 **sin esperar respuesta**: `arm`/`engage_offboard`/`land` publican y listo; el ack solo se loguea y se reenvía al GCS | `px4_offboard_bridge.py:147-161`; `offboard_mission_bt.py:200-206` |
| Secuencia de despegue por **conteo de ticks** (`engage_tick=10`, `arm_tick=11`), no por confirmación de estado | `bt_nodes.py:56-57,467-471` |
| Pérdida de OFFBOARD en vuelo = emergencia latcheada; la rama sigue publicando un setpoint "a casa" aunque PX4 ya no esté en OFFBOARD | `bt_nodes.py:188-198,632-639` |
| Dos nodos ROS (BT y bridge) en un `MultiThreadedExecutor` de 4 hilos para que un tick lento no frene el heartbeat | `offboard_mission_bt.py:290-291` |
| No registramos modos propios en PX4; solo usamos OFFBOARD y `NAV_LAND` | `px4_offboard_bridge.py:155-161` |

Observación [I]: nuestro BT es **dueño del vehículo** mientras haya OFFBOARD (el piloto/GCS solo lo ve como "cambio de nav_state" -> emergencia).
AutoAPMS plantea dos arquitecturas distintas, ambas más "nativas" de PX4 (secciones 2 y 5).

---------------------------------------------------------------------------------------------------------------------

## 1. Arquitectura por capas

```
 auto_apms_interfaces / _util          acciones StartTreeExecutor, SetBehavior, ActionWrapper/ActionContext
 auto_apms_behavior_tree_core          nodos ROS para BT.CPP (RosAction/Subscriber/Publisher/Service), manifest, TreeDocument
 auto_apms_behavior_tree               TreeExecutorBase/Node (ticks), build handlers, nodos estándar, Groot2
 auto_apms_mission                     orquestador bringup/mission/contingency/emergency/shutdown
 ------------------------------------------------------------------------------------------- (repo auto-apms)
 auto_apms_px4_interfaces              acciones (GoTo, Takeoff, Land, RTL, ...) + msg RegisteredMode
 auto_apms_px4                         modos custom, skills (modo+action server), nodos BT de PX4, BehaviorModeExecutor
 px4_ros2_cpp (Auterion)               ModeBase/ModeExecutorBase, registro con el FMU, setpoint types
 PX4 (uORB <-> px4_msgs)
```
(Basado en `apms/CLAUDE.md` "Package Layout" y en los `#include`/`package.xml` de `apx4/` [V]; `apx4/package.xml:14-23` depende de `px4_ros2_cpp`.)

Hay **dos sentidos de integración** [V]:
1. **BT -> PX4** (secciones 2-4): un `TreeExecutor` ejecuta el árbol; sus hojas mandan `VehicleCommand`, cambian de modo o llaman acciones que activan modos.
2. **PX4 -> BT** (sección 5): el FMU (RC, GCS, failsafe) pone al `BehaviorModeExecutor` "a cargo" y éste ejecuta un árbol dentro del mismo proceso.

### 1.1 Modularidad y uso de `px4_ros2` [V] `apx4/CMakeLists.txt`, `#include "px4_ros2/..."` en `apx4/`

**Cuatro targets independientes** (no se compiló nada; leído del CMake):

| Target | Contenido | Se carga como | `px4_ros2` |
|---|---|---|---|
| `auto_apms_px4` (core, `:47-51`) | `VehicleCommandClient`, `ModeRegistrationHandler`, `SendVehicleCommand` | librería enlazable | `px4_ros2_cpp` (`:59`) |
| `_skills` (`:78-87`) | un componente por skill (arm, hold, goto global/local, land, takeoff, rtl, mission, actuators) | `rclcpp_components` en un container (`launch/skills_launch.py`) | vía core |
| `_behavior_mode_executor` (`:130-155`) | `BehaviorModeExecutorNode` | componente + ejecutable | enlaza `px4_ros2_cpp` directo (`:143`) |
| `_behavior_tree_nodes` (`:166-203`) | ~19 nodos BT (acciones, `Send*`, `Get*`, `Check*`) | plugin pluginlib | solo `px4_ros2_cpp` + `px4_msgs`; **no** enlaza el core (comentario `:178-181`, evita ciclo con el generador del model header) |

Los nodos BT **no importan los skills**: hablan con ellos por acción ROS (`RosActionNode`), y los skills hablan con PX4 por `px4_ros2`. Se puede desplegar solo el plugin, solo los skills o solo el executor (aunque el executor "requiere los skills activos", `:110-111`).

**Qué toma de `px4_ros2`** (por `#include`):
- `components/mode.hpp`, `mode_executor.hpp`: `ModeBase`/`ModeExecutorBase`, envueltos (`ActionDrivenMode`, `BehaviorOwnedMode`), no reimplementados.
- `components/wait_for_fmu.hpp` (`mode_registration.cpp:20,68`).
- Setpoint types: solo `MulticopterGotoSetpointType` (skill goto) y `DirectActuatorsSetpointType` (skill actuators + placeholder del executor). **No usa velocidad/Trajectory ni `HealthAndArmingChecks` custom.**
- `odometry/{local,global}_position`, `attitude`, `vehicle_state/land_detected`, `utils/geodesic`, `utils/geometry`.
- `utils/message_version.hpp`: sufijo de versión del topic resuelto en runtime (`getMessageNameVersion<T>()`, p.ej. `check_mode_completed.cpp:53`). Mitiga, no elimina, el acoplamiento de versiones.

**Puntos de extensión** (sin tocar fuentes de AutoAPMS): `ModeRegistrationFactory<ModeT>` / `ModeProxyActionFactory<ActionT, ModeT>` para modos propios; `ModeRegistrationHandler` por composición (`mode_registration.hpp:34-35`); nodos BT nuevos vía `node_manifest.yaml` + `auto_apms_behavior_tree_register_nodes` (`:205-227`).

**Lo que NO es modular:**
- Claves del blackboard global (`@_px4_source_component`, `@_px4_mode_executor_active`) inyectadas por `target_compile_definitions` en 3 targets: si divergen, falla en runtime.
- `send_vehicle_command.cpp` se compila en dos targets (core y plugin) por el ciclo de CMake.
- `dependencies.repos` ata `px4_msgs` y `px4-ros2-interface-lib` a `release/1.17`; nuestro `px4_msgs` está en `main`.
- Todo C++: `px4_ros2_py` solo bindea `ModeBase`, `ModeExecutor`, `Goto` y `LocalPosition`. Un skill de evitamiento por velocidad no es posible en Python hoy; habría que hacerlo en C++ o seguir con OFFBOARD.

**Qué adoptar:** la separación en capas (un proceso por skill, BT que solo habla por acción, PX4 detrás de `px4_ros2`). Nuestro bridge OFFBOARD + BT ya es una versión chica de eso.

---------------------------------------------------------------------------------------------------------------------

## 2. Modos custom y "skills" (en vez de OFFBOARD)

### 2.1 Qué es un skill [V]
- `ModeRegistrationHandler::registerMode` espera al FMU (5 intentos x 3 s), llama `mode.doRegister()` y, **después**, publica el
  `nav_state` que PX4 le asignó dinámicamente en `registered_modes` (`QoS(1).transient_local`, re-publicado cada 1 s como heartbeat)
  (`apx4/src/mode_registration.cpp:34-47,64-90`). Los modos custom no tienen `nav_state` fijo: lo decide PX4 al registrar
  (comentario `mode_registration.hpp:38-40`).
- `ActionDrivenMode<ActionT>` = `px4_ros2::ModeBase` + un `ActionContext`: `onActivate` toma el goal, `updateSetpoint(dt)` llama
  `updateSetpointWithGoal(dt, goal, feedback, result)` (o `...OnCancel` si el goal se está cancelando; por defecto cancelar = `completed(Interrupted)`)
  (`apx4/include/auto_apms_px4/mode.hpp:57-125`). El mode **debe** llamar `completed(...)` para salir.
- `ModeProxyAction<ActionT>` es el servidor de acción que **activa** ese modo: máquina de estados
  `REQUEST_ACTIVATION -> WAIT_FOR_ACTIVATION -> WAIT_FOR_COMPLETION_SIGNAL -> COMPLETE` (`mode_proxy_action.hpp:100-106,374-446`):
  1. manda el comando de cambio de modo; 2. espera que `vehicle_status.nav_state == mode_id` con timeout `min(loop_rate*15, 1.5 s)` (`:314,395-398`);
  3. espera `mode_completed` (o lo que decida `isCompleted`) y vigila que nadie le saque el modo (`:424-427` -> FAILURE "deactivated externally");
  4. al terminar **vuelve a un modo de desactivación** (por defecto `Hold`) y verifica que quedó activo (`:120,433-439`); opcionalmente desarma.
  La cancelación sigue la misma lógica (`:327-362`).
- `ModeProxyActionFactory` registra el modo **antes** de crear el servidor de acción, porque el `mode_id` solo existe tras registrar
  (`mode_proxy_action.hpp:497-506`).
- Skills incluidos (`apx4/launch/skills_launch.py:21-31`): arm/disarm, hold, goto global y local, land, takeoff, rtl, set_actuators
  (mission está comentado). Se lanzan como componentes en un `component_container`.

### 2.2 El skill `GoTo` [V]
- El modo usa el *setpoint type* `MulticopterGotoSetpointType` (`apx4/src/skill/goto.cpp:117,152-154`); `px4_ros2` lo actualiza a **30 Hz**
  (`px4ros2/include/px4_ros2/control/setpoint_types/multicopter/goto.hpp:49`) con un timer que mide `dt` real (`px4ros2/src/components/mode.cpp:153-172`)
  y toma la frecuencia de los setpoint types (`:396-398,404-413`).
- Llegada: `isLocalPositionReached(pos 0.5 m, vel 0.3 m/s)` **y** heading dentro de 7° -> `completed(Success)` (`goto.cpp:170-177`, `mode.hpp:174-183`).
- Es **exactamente el mismo setpoint PX4** (goto) que usa nuestro bridge en modo `POSICION` (`px4_offboard_bridge.py:108-120`). La diferencia no es el control, es
  quién es el "dueño" del modo y cómo se confirma.

### 2.3 OFFBOARD vs modo registrado [V/I]
| | Nuestro OFFBOARD | Modo `px4_ros2` registrado |
|---|---|---|
| Quién mantiene vivo el control | Nuestro heartbeat `OffboardControlMode` (`px4_offboard_bridge.py:83`) | `px4_ros2` publica la config de setpoint y el timer de `updateSetpoint` mientras el modo está activo (`mode.cpp:153-172`) |
| Activación | `DO_SET_MODE param2=6` sin confirmar (`px4_offboard_bridge.py:156`) | Comando de cambio de modo + espera de `nav_state` con timeout (`mode_proxy_action.hpp:378-399`) |
| Pre-checks de armado | Los de OFFBOARD de PX4 | El modo se registra con `register_arming_check` (`px4ros2/src/components/registration.cpp:88-92`); `ModeBase` puede reportar salud/arming checks [V: `mode.cpp:25,79,99`; qué hace PX4 con eso: **[M]**] |
| Failsafe | Lo manejamos nosotros mirando `offboard_active` | `ModeBase` expone `onFailsafeDeferred` y `deferFailsafes` (`px4ros2/include/px4_ros2/components/mode.hpp:148-152`); integración con el failsafe de PX4 **[M]** |
| Selección por piloto/GCS | Solo OFFBOARD genérico | Aparece como modo con nombre seleccionable (`Settings{name}`) **[M]** |
| Lenguaje | Python | C++; existe `px4_ros2_py` con bindings de `ModeBase`/`ModeExecutor`/`Goto`/`LocalPosition`, pero **solo el setpoint Goto** (`px4_ros2_py/src/px4_ros2/control/setpoint_types/multicopter/goto.*`; no vi binding de Trajectory/velocidad) [V por listado de archivos; completitud no revisada] |

**Qué adoptar** [I]: la idea de **confirmar** la activación (esperar `nav_state`) y la de **volver a un modo seguro conocido** (Hold) al terminar o cancelar. El skill
de evitamiento, si algún día se quiere "nativo", sería un `ActionDrivenMode` con `updateSetpointWithGoal` — pero hoy necesita setpoint de **velocidad** en evasión
(`px4_offboard_bridge.py:122-131`) y el binding Python no lo expone.

**Qué NO aplica**: reescribir nuestro BT en C++/BT.CPP solo por esto; el beneficio (modo nativo) no justifica perder `py_trees` + viewer mientras el avoidance siga en Python.

**Riesgos**: `GoToLocalMode` calcula el *feedback* con `vectorToGlobalPosition(posición global, target NED)` (`goto.cpp:157-158`), mezclando un par lat/lon/alt con un vector NED
(la sobrecarga 3D espera dos posiciones globales, `px4ros2/include/px4_ros2/utils/geodesic.hpp:202-206`). Afecta a `remaining_dist`/`remaining_time_s`, no a la condición de llegada [V el uso; consecuencia **[I]**]. No copiar ese cálculo.

---------------------------------------------------------------------------------------------------------------------

## 3. Nodos BT que hablan con PX4

### 3.1 `SendVehicleCommand` (la pieza más reutilizable) [V] `apx4/src/node/action/send_vehicle_command.cpp`
- Nodo **asíncrono con ack**: primer tick (status IDLE) arma el mensaje, limpia `last_ack_`, pone `waiting_for_ack_`, publica y devuelve RUNNING (`:193-207`).
  Siguientes ticks: si llegó un ack **del mismo `command`**, SUCCESS para `ACCEPTED` **o `IN_PROGRESS`**, FAILURE para cualquier otro (`:211-225`);
  si pasan `request_timeout` (3.0 s, `config/node_manifest.yaml.in:24`) -> FAILURE (`:227-233`).
- La correlación ack<->envío se hace sin timestamps: el listener solo guarda acks mientras `waiting_for_ack_` (`:91-93`).
  Una sola suscripción a `vehicle_command_ack` y un solo publisher se **comparten** entre todos los nodos (`getSharedEntity`, `:78-90`) y cada nodo registra/quita su listener (`:47-63,104-108`).
- `halt()` deja de esperar, descarta el ack y vuelve a IDLE para que el próximo tick reenvíe (`:238-244`).
- **Propiedad del mando**: el topic es `fmu/in/vehicle_command` o `fmu/in/vehicle_command_mode_executor` según una *flag* del blackboard global (`:118-126`),
  y `source_component` sale del blackboard (`:176-183`); así PX4 atribuye el comando al executor cuando éste está a cargo.
- Topics con sufijo de versión resuelto en runtime (`px4_ros2::getMessageNameVersion`) en vez de fijarlo en el manifest (`:87-88,126`).
- `SendCmdSetNavState` hereda de él y fija `VEHICLE_CMD_SET_NAV_STATE` con `param1 = nav_state` (`src/node/action/send_cmd_set_nav_state.cpp:51-71`). Ojo: reinicia el mensaje
  y **no** pone `from_external`, `target_*` ni `source_system` (a diferencia de `SendVehicleCommand`, `:166-171`); si PX4 lo necesita no lo verifiqué [V el hecho, **[M]** la consecuencia].
  Nosotros usamos `DO_SET_MODE` (`px4_offboard_bridge.py:156`).

### 3.2 Convención `Set*` vs `Do*` (`apx4/behavior/vehicle_command.xml:6-9`) [V]
- `Set*`: pide el estado y espera que se **refleje** (`SetArm`: `SendVehicleCommand 400` + `RetryUntilSuccessful(-1){CheckArmingState 2}`, `:77-85`).
- `Do*`: ejecuta la maniobra y espera **fin real** vía `mode_completed` (`DoTakeoff` = `SetModeTakeoff` + `RetryUntilSuccessful(-1){CheckModeCompleted 17}`, `:132-139`).
- `SwitchModeAndWait` = `SendCmdSetNavState` + espera `CheckNavState` (`:19-26`); `SwitchToNamedModeAndWait` primero resuelve el nombre con `GetModeNavState` (`:33-42`).
- `GetModeNavState` mezcla una tabla fija de modos builtin con los anunciados en `registered_modes` (QoS transient-local) (`src/node/sub/get_mode_nav_state.cpp:51-76,94-115`).
- `CheckModeCompleted` solo sirve con el patrón "retry infinito": `mode_completed` se publica **una vez**, la suscripción lo guarda y el siguiente tick lo ve; un resultado no-success cuenta como FAILURE y el retry sigue esperando (`src/node/sub/check_mode_completed.cpp:27-41,63-88`).

**Riesgo grande** [V -> I]: todos esos `RetryUntilSuccessful num_attempts="-1"` **no tienen timeout**. Si PX4 rechaza el modo o el vehículo nunca llega a `nav_state`, el árbol se queda ahí para siempre
(mientras que el `SendVehicleCommand` previo sí falla a los 3 s). No copiar el `-1`; usar un tope (`num_attempts` o un `Timeout` decorator).

### 3.3 Acciones ROS dentro del árbol (`RosActionNode`) [V] `apms/auto_apms_behavior_tree_core/include/.../node/ros_action_node.hpp`
- Primer tick: comprueba `action_server_is_ready` (si no -> `onFailure(SERVER_UNREACHABLE)`), `setGoal`, envía y devuelve RUNNING (`:508-561`).
  Luego: timeout de respuesta del goal (`request_timeout`), rechazo, `onFeedback` puede **cortar** (cancela y devuelve su estado), resultado (`:564-594`).
- **`halt()` cancela el goal y bloquea hasta que se confirme la cancelación y llegue el resultado**, esperando con `spin_until_future_complete(..., request_timeout)` (`:451-459`, `cancelGoal` `:328-448`; doc `:63-64`).
  Es un halt *síncrono* en el hilo del tick.
- `GoToAction` (nodo BT) solo traduce puertos a goal (frame, vector o x/y/z, yaw, velocidades máximas, umbrales); si no hay yaw, `head_towards_destination=true`
  (`apx4/src/node/action/goto.cpp:64-203`). Ejemplo completo: `behavior/relative_goto.xml` (lee posición, suma offsets, `GoTo frame="local"`).

**Qué adoptar** [I]
- Patrón *comando + ack + timeout + halt limpio* para `arm`, cambio a OFFBOARD y `land` como **nodos py_trees** (hoy son llamadas sueltas del bridge).
- Reemplazar `engage_tick`/`arm_tick` por confirmación de estado: ya tenemos `offboard_active` y `armed` en el blackboard desde `vehicle_status` (`offboard_mission_bt.py:188-195`).
- Distinguir `Set` (estado alcanzado) de `Do` (maniobra terminada) en nuestros nombres de nodos de despegue/aterrizaje.

**Qué NO aplica**
- Los XML con `Retry(-1)` tal cual (sin timeout).
- `halt()` bloqueante: en un árbol reactivo a 10 Hz con emergencia de mayor prioridad, un halt que espera hasta `request_timeout` congela el tick. Nuestros nodos ya son síncronos en memoria (blackboard); si migramos a acciones, el halt debe ser asíncrono [I].

**Riesgos**: el listener de acks y la `SensorDataQoS` de las suscripciones de estado pueden perder mensajes; por eso la correlación solo vale mientras se espera. Con varios vehículos en el mismo dominio hay que mantener namespaces (nuestro `ns`, `px4_offboard_bridge.py:36-37`) [I].

---------------------------------------------------------------------------------------------------------------------

## 4. Ejecución del árbol: `TreeExecutorBase`

Comparación directa con nuestro `OffboardMissionBT.tick` [V] `apms/auto_apms_behavior_tree/src/executor/executor_base.cpp`:

| Aspecto | AutoAPMS | Nuestro sistema |
|---|---|---|
| Disparo | `create_wall_timer(tick_rate)`; `tick_rate` default **0.1 s** (`config/executor_params.yaml.in:39-45`; `executor_base.cpp:127-135`) | `create_timer(1/10 Hz)` (`offboard_mission_bt.py:127-128`) |
| E/S entre ticks | `tree_node_waitables_executor_ptr_->spin_all(period)` **antes** de cada tick: las suscripciones de los nodos viven en un executor propio (grupo mutuamente excluyente) (`:25-46,131`) | Callbacks de rclpy escriben en el blackboard con lock; MultiThreadedExecutor (`offboard_mission_bt.py:291`) |
| Un tick | `tickExactlyOnce()` (comentario: evita que nodos que "loopean" bloqueen) (`:215-217`) | `self.tree.tick()` (`offboard_mission_bt.py:165`) |
| Excepción en tick | `haltTree()` y termina con `ERROR` (`:218-227`) | Sin manejo explícito (propaga al timer) [I] |
| Comandos de control | `RUN/PAUSE/HALT/TERMINATE` (`executor_base.hpp:58-64`; `:149-207`) | `start_requested` en el blackboard + servicios (`offboard_mission_bt.py:247-260`) |
| Resultado | `TREE_SUCCEEDED/FAILED/TERMINATED_PREMATURELY/ERROR` + `onTermination` (se llama **antes** de cancelar el timer) (`:78-84,119-123`) | Estados por nodo; no hay "resultado final" explícito |
| Al terminar el árbol | `onTreeExit(success)` decide `TERMINATE` o `RESTART` (`:244-253`) | `ActionFinMision` según `finish_action` (`bt_nodes.py:513`) |
| Observabilidad | `BT::Groot2Publisher` (puerto), `TreeStateObserver`, logger de cambios (`:85-99`; `executor_params.yaml.in:46-56`) | `py_trees_ros` snapshots + `bt/tree` y `bt/blackboard` (`offboard_mission_bt.py:116-126`) |

**Qué adoptar** [I]
- Un **resultado final tipado** del árbol (éxito/fallo/terminado/error) + callback de terminación; hoy la "razón de fin" se deduce del estado de nodos y del blackboard.
- Capturar excepciones del tick, hacer `halt` del árbol y dejar al bridge en hold (el bridge ya tiene el watchdog de 1 s, `px4_offboard_bridge.py:70-77`).
- `PAUSE`/`HALT` como comandos explícitos en vez de overloadear `start_requested`.

**Qué NO aplica**: Groot2 (es BT.CPP); ya tenemos `py_trees_ros_viewer`. Los puertos/blackboard con `@` global y scripting de BT.CPP no tienen equivalente directo en py_trees.

**Riesgos**: el modelo de AutoAPMS es mono-hilo para los nodos del árbol (SingleThreadedExecutor interno, `executor_base.cpp:30`); si algún nodo bloquea (p. ej. el `halt` de 3.3), bloquea los ticks. Nosotros evitamos esto separando el bridge en otro nodo (`offboard_mission_bt.py:290-291`); mantener esa separación.

---------------------------------------------------------------------------------------------------------------------

## 5. `BehaviorModeExecutor`: PX4 pone al BT "a cargo"

Resumen [V] (`apx4/include/auto_apms_px4/behavior_mode_executor.hpp`, `apx4/src/behavior_mode_executor.cpp`):

- Es un `px4_ros2::ModeExecutorBase` que **posee un modo placeholder** (`BehaviorOwnedMode`): declara un `DirectActuatorsSetpointType` solo porque `px4_ros2` exige al menos un
  setpoint type, y `updateSetpoint` es un no-op (`:33-44`). No vuela nada por sí mismo.
- Política de activación (read-only, se fija al registrar): `armed | always | immediately` (`config/behavior_mode_executor_params.yaml:2-8`; `behavior_mode_executor.cpp:278-285`).
  Se activa por RC, GCS, `immediately` o por la acción `~/start`.
- **Árbol pre-construido** (`prepareTree`, `:185-190`) *antes* de registrar el modo; si no construye, el modo nunca se registra (`:338-344`). Se reconstruye tras cada ejecución para que
  la próxima activación sea barata (`:79-86`). `onActivate` solo entrega el árbol ya hecho al executor (`:133-142`).
- `onActivate` (`:101-143`): relee `Config` (parámetros dinámicos), opcionalmente **difiere failsafes** (`deferFailsafesSync(true)`, `:117-123`), publica `source_component = COMPONENT_MODE_EXECUTOR_START + id()`
  en el blackboard global (`:130-131`) y arranca el árbol.
- `onDeactivate` (pierde el mando por piloto/failsafe): **termina** el árbol (`TERMINATE`) y revierte la deferral; "es limpieza, no seguridad" (comentario `:150`) (`:145-159`).
- Reacción al terminar (`on_completion`/`on_failure`: `hold|rtl|land|disarm|complete|none`) **solo si sigue a cargo** (`:65-77,219-265`). Si ya perdió el mando no pelea con el FMU.
- Cambio de comportamiento en caliente: servicio `~/set_behavior` y acción `~/start`; ambos **construyen el árbol candidato primero** y solo lo "latchean" si construye; rechazados si hay un árbol corriendo o está a cargo
  (`:359-421,423-449`). Acción `attached` devuelve el resultado del árbol; `detached` termina al confirmar activación (`:458-489,491-530`).
- La acción `~/start` activa el modo con `syncActivateFlightModeAndWait`: manda el comando y espera `vehicle_status.nav_state` con timeout 5 s (`:213-217`; `vehicle_command_client.cpp:164-197`).
- No se anuncia en `registered_modes`: otro BT no puede activarlo por nombre; está pensado para disparar automatización **desde PX4** (`mode_registration.hpp:73-85`; README).

Discrepancias leídas en el propio código [V]:
- El comentario de clase dice que, mientras está a cargo, mantiene agendado Loiter (`behavior_mode_executor.hpp:58-62`), pero `scheduleLoiter()` solo se llama en la reacción `HOLD` al terminar (`behavior_mode_executor.cpp:241-243,267-272`) y `onActivate` no lo agenda. Qué modo hay "mientras corre el árbol" lo decide el árbol (sus `SetMode*`).
- `Config::on_failure` tiene default `RTL` en C++ (`behavior_mode_executor.hpp:121`) pero el parámetro default es `hold` (`behavior_mode_executor_params.yaml:25-28`); manda el parámetro porque `config_provider` lee `get_params()` (`behavior_mode_executor.cpp:315-322`).

**Qué adoptar** [I]
- **Reacciones configurables al terminar/fallar** (`hold/rtl/land/disarm`), sólo si seguimos a cargo: es lo que hoy cubre `ActionFinMision`/`finish_action` y `ActionRetornoEmergencia`. La regla "si perdí el mando, no pelear" encaja con nuestra emergencia por pérdida de OFFBOARD.
- **Construir y validar el árbol antes de aceptar la misión** (y mantener la anterior si falla). Hoy `handle_load_mission` valida la misión pero el árbol se arma una vez en `__init__` (`offboard_mission_bt.py:123-125`), así que esto ya está cubierto en lo esencial.
- Hacer explícito el hecho de que, al perder el mando, el BT **se detiene y limpia** en vez de seguir publicando setpoints (ver abajo).

**Qué NO aplica**
- Adoptar el `ModeExecutor` tal cual: requiere C++ + `px4_ros2` + BT.CPP, y es un cambio de modelo (el piloto puede quitar el mando en cualquier momento por diseño). Para el flujo "misión autónoma desde GCS por MQTT" que tenemos no aporta nada que justifique el costo.
- `defer_failsafes`: **no** activar a la ligera; pospone failsafes de PX4 mientras el BT corre (`behavior_mode_executor.cpp:117-123`). Con evitamiento todavía en desarrollo es dar más autoridad a un software inmaduro [I].

**Riesgos**: nuestro `ActionRetornoEmergencia` sigue publicando el setpoint "a casa" (`bt_nodes.py:632-639`) cuando PX4 **ya salió de OFFBOARD**; esos setpoints no vuelan nada [I] (PX4 los ignora fuera de OFFBOARD) y la rama se queda en RUNNING indefinidamente. El patrón AutoAPMS (terminar el árbol y dejar actuar al FMU) es más honesto.

---------------------------------------------------------------------------------------------------------------------

## 6. Manifest, recursos y orquestación de misión

### 6.1 Nodos y árboles como recursos [V]
- `config/node_manifest.yaml.in` declara cada nodo BT con `class_name`, `description`, `topic` (admite `go_to_(input:frame)`: el topic de la acción depende de un puerto) y `port_default` (`GoToLocal`/`GoToGlobal` son el mismo
  nodo con `frame` fijado) (`:1-18`). Los árboles XML se registran con `auto_apms_behavior_tree_register_trees` (`apx4/CMakeLists.txt:236`) y se incluyen por identidad:
  `<include autoapms="auto_apms_px4::vehicle_command::DoTakeoff"/>` trae ese árbol y sus `SubTree` dependientes, sin conocer rutas de instalación (`behavior/example.xml:16-17`; README).
- `build_handler` es un plugin intercambiable (`TreeFromResourceBuildHandler`, desde string, o el de misión): el mismo executor construye árboles de distintas fuentes (`executor_params.yaml.in:34-37`; `apms/CLAUDE.md`).

### 6.2 `auto_apms_mission`: bringup / mission / contingency / emergency / shutdown [V]
`auto_apms_mission/config/orchestrator_base.xml` es un árbol esqueleto (`MissionOrchestrator`) con subárboles a rellenar: `__BringUp__`, `__RunMission__`, `__MonitorEvents__`, `__IsEmergency__`, `__IsContingency__`,
`__HandleEmergency__`, `__HandleContingency__`, `__ShutDown__` (`:4-149`):
- `SequenceWithMemory`: init de variables -> bringup -> `Parallel` -> shutdown (`:5-110`).
- Dentro del `Parallel`: un bucle `KeepRunningUntilFailure` que cada tick llama a `__MonitorEvents__` y detecta **cambios** de evento (`prev_event_id != event_id`); clasifica el evento como emergencia (latchea
  `is_emergency=true`), contingencia (`contingency_inactive=false`) o desconocido (`Error`) (`:13-64`).
- El otro brazo es un `RetryUntilSuccessful(-1){ReactiveFallback}`: corre la misión mientras no haya evento ni emergencia (`_while`), maneja la emergencia (`_skipIf is_emergency==false`) o maneja la contingencia y luego
  fuerza FAILURE para **reiniciar la misión** (`:65-103`). Antes de arrancar misión/emergencia espera a que el manejador de contingencia esté **detenido** (`WaitForContingencyHandlerHalted`, `:68-72`).
- Configuración por YAML (`MissionConfig`: `bringup`, `mission`, `contingency` (evento -> árbol), `emergency` (evento -> árbol), `shutdown`) (`mission_config.hpp:60-91`).

**Qué adoptar** [I] (conceptualmente, sin tocar sus archivos)
- Separar en nuestro árbol **tres tipos de evento** con semánticas distintas, en vez de dos ramas: *emergencia* (latcheada, aborta misión), *contingencia* (se maneja y la misión **se reanuda/reinicia**) y *normal*.
  Hoy `NavegacionSegura` mezcla Emergencia/SinCamino/EsquivaLocal en un `Selector` (`bt_tree.py:39-55`); `SinCamino` es de hecho una contingencia con reintentos (`recovery_max_attempts`, `bt_nodes.py:40`).
- El patrón "esperar a que el manejador de contingencia termine de **halt**earse antes de reanudar la misión" evita dos ramas escribiendo el mismo setpoint; nuestro `Selector memory=False` ya hace halt de la rama que pierde prioridad, pero no hay una espera explícita.
- Detección de **cambio** de evento (no solo nivel) para loguear/transicionar una vez.

**Qué NO aplica**: la capa `mission` completa (multi-nodo, `MissionExecutor`, `MultiNodeMissionBuildHandler`): no leí esos `.cpp` en detalle y es infraestructura para flotas heterogéneas; nuestra orquestación multi-UAV vive en el GCS (`MUAV_GCS_*`) [no revisado].

---------------------------------------------------------------------------------------------------------------------

## 7. Lo que AutoAPMS-PX4 NO tiene (y por qué importa)

[V] por búsqueda en `auto_apms_px4` y `auto_apms_px4_interfaces`:
- Sin percepción de obstáculos, mapa local, planificador (global o local), detección de atasco ni monitor de colisión. Las hojas "de movimiento" delegan en PX4: `GoTo` = setpoint Goto del controlador de PX4 (sección 2.2);
  `Mission`, `RTL`, `Land`, `Takeoff` = modos nativos.
- Sus únicas condiciones de "falla de maniobra" vienen de PX4: `mode_completed` != success, modo desactivado externamente, timeout de activación (`mode_proxy_action.hpp:395-398,424-427,456-471`).
- La única protección de seguridad propia es opcional: `defer_failsafes` y el timeout de ack (`behavior_mode_executor.cpp:117-123`; `send_vehicle_command.cpp:227-233`).

Consecuencia [I]: **todo lo de `nav2_reference.md` (camino de referencia, anti-oscilación, raytracing, collision monitor, recuperaciones) sigue siendo trabajo nuestro.** AutoAPMS sirve como modelo de *fontanería* (comandos confirmados,
modos, resultados, orquestación de eventos), no de *navegación*.

Dónde encajaría un avoidance en esta arquitectura, si algún día queremos "nativo" [I]:
- Como `ActionDrivenMode` + acción propia (`AvoidGoTo`): `updateSetpointWithGoal` a 30 Hz recibe el goal, publica el setpoint, rellena `feedback` (distancia restante, clearance) y llama `completed()` al llegar. El BT lo usaría como hoja
  `RosActionNode`, y una cancelación/halt cae en `updateSetpointOnCancel` (`mode.hpp:91-97,117-124`).
- Requisito duro: setpoint de **velocidad** para la evasión; en Python hay solo Goto (sección 2.3) y en C++ habría que usar `TrajectorySetpointType`.

---------------------------------------------------------------------------------------------------------------------

## 8. Tabla comparativa final

| Tema | AutoAPMS-PX4 | Nuestro sistema |
|---|---|---|
| Lenguaje / BT | C++ / BehaviorTree.CPP v4 + XML + recursos ament | Python / py_trees, árbol por código |
| Cómo vuela | Modos PX4 nativos y modos custom registrados (`px4_ros2`) | OFFBOARD + setpoints propios a 20 Hz |
| Confirmación de comandos | Ack por comando + timeout 3 s; `Set*` espera estado, `Do*` espera `mode_completed` | Publica y sigue; despegue por conteo de ticks |
| Quién "manda" | Opcional: PX4 pone al BT a cargo (`ModeExecutor`) o el BT activa modos | El BT siempre manda mientras haya OFFBOARD |
| Pérdida de mando | `onDeactivate` -> termina el árbol, sin reacción; failsafe de PX4 actúa | Emergencia latcheada que sigue publicando setpoints |
| Fin de misión | `on_completion` / `on_failure` (hold, rtl, land, disarm, complete, none) | `finish_action` (hold, casa, land, aterrizaje visual, ...) |
| Eventos | Orquestador emergencia / contingencia / normal con `Parallel` | `Selector` plano con Emergencia > SinCamino > Esquiva |
| Hot-swap de comportamiento | `set_behavior` / `start`, valida construyendo el árbol | Carga de misión por servicio (`mission_load`) |
| Evitamiento / mapa / planner | **No tiene** | Local planner + `LocalMap3D` propios |
| Watchdog del BT | No tiene (si el executor muere, depende de PX4) [I] | Bridge mantiene posición si el BT calla 1 s |
| Observabilidad | Groot2 + state observer | py_trees_ros_viewer |

(El renglón "Watchdog del BT" de AutoAPMS es **[I]**: no encontré ningún mecanismo de este tipo en el código leído; lo que pase en PX4 si desaparece un modo registrado es **[M]**.)

---------------------------------------------------------------------------------------------------------------------

## 9. Valores de referencia (todos [V])

| Parámetro | Valor | Ruta:línea |
|---|---|---|
| `tick_rate` del executor | 0.1 s (10 Hz) | `apms/auto_apms_behavior_tree/config/executor_params.yaml.in:39-45` |
| Timeout de ack de `SendVehicleCommand` | 3.0 s | `apx4/config/node_manifest.yaml.in:24` |
| Timeout de activación de modo (proxy) | `min(loop_rate*15, 1.5)` s | `apx4/include/auto_apms_px4/mode_proxy_action.hpp:314` |
| Timeout de `requestAndVerifyActivation` | 5000 ms | `apx4/include/auto_apms_px4/behavior_mode_executor.hpp:126` |
| Modo de desactivación por defecto | `Hold` | `mode_proxy_action.hpp:120,181` |
| Espera del FMU al registrar | 5 intentos x 3 s | `apx4/src/mode_registration.cpp:66-74` |
| Heartbeat de `registered_modes` | 1 s, transient-local | `mode_registration.cpp:83-89` |
| Update del setpoint Goto | 30 Hz | `px4ros2/include/px4_ros2/control/setpoint_types/multicopter/goto.hpp:49` |
| GoTo: defaults | v_hor 10, v_ver 5 m/s, heading 30 °/s; llegada: 0.5 m, 0.3 m/s, 7° | `auto_apms_px4_interfaces/action/GoTo.action:5-10`; `apx4/src/node/action/goto.cpp:52-61` |
| Reacciones por defecto del executor | `on_completion=hold`, `on_failure=hold`, `defer_failsafes=false`, `activation=armed` | `apx4/config/behavior_mode_executor_params.yaml:2-36` |

Escala: son valores de infraestructura (tiempos de handshake y de actualización), **no** de navegación; no hay números de distancia de seguridad, velocidad de evasión ni holguras que importar.

---------------------------------------------------------------------------------------------------------------------

## Recomendación para nuestro sistema (plan priorizado, máx. 6)

1. **Comandos confirmados como nodos del BT** [I]: `arm`, cambio a OFFBOARD y `land` como nodos py_trees que publican, esperan el `VehicleCommandAck` del mismo `command` (aceptar `ACCEPTED`/`IN_PROGRESS`) y fallan a los 3 s; `halt()` limpia estado.
   Patrón de `send_vehicle_command.cpp:193-244`. Hoy el ack llega a `on_command_ack` pero el BT no lo mira (`offboard_mission_bt.py:200-206`). Bajo riesgo, alto valor.
2. **Despegue por estado, no por ticks** [I]: reemplazar `engage_tick`/`arm_tick` (`bt_nodes.py:467-471`) por `Secuencia{ engage -> esperar offboard_active (con tope) -> arm -> esperar armed (con tope) -> ascenso }`,
   usando `Set*`/`Do*` como convención de nombres. Con topes (no el `-1` de AutoAPMS, sección 3.2).
3. **Pérdida de mando = terminar y limpiar** [I]: si `offboard_active` cae en vuelo, que el BT detenga la publicación de setpoints (`setpoint_enabled=False`), loguee la razón y deje actuar al failsafe de PX4,
   en vez de quedarse en `ActionRetornoEmergencia` RUNNING (`bt_nodes.py:632-639`). Decidir antes si queremos reintentar volver a OFFBOARD.
4. **Resultado final tipado y manejo de excepción del tick** [I]: envolver `self.tree.tick()` (`offboard_mission_bt.py:165`) para capturar excepciones, hacer halt del árbol y marcar `ERROR`; publicar un resultado `SUCCEEDED/FAILED/TERMINATED/ERROR` (como `ExecutionResult`, `executor_base.hpp:78-84`).
5. **Modelar contingencia vs emergencia** [I]: sacar `SinCamino` (con sus rondas de recuperación) del mismo `Selector` que la emergencia y tratarla como contingencia que se maneja y reanuda la misión, con espera explícita de "manejador detenido"
   (patrón `orchestrator_base.xml:65-103`). Es refactor de estructura, sin cambiar el comportamiento de vuelo; hacerlo junto con las recuperaciones tipo `RoundRobin` del plan de Nav2 (`nav2_reference.md` §5).
6. **Evaluar (no implementar todavía) un skill de avoidance como `ActionDrivenMode`** [I]: solo si hace falta que el piloto/GCS vea el avoidance como modo nativo, o integrarse con los arming checks/failsafe de PX4 **[M]**.
   Antes habría que confirmar si `px4_ros2_py` expone setpoint de velocidad (hoy solo Goto) y cuánto del failsafe de PX4 realmente cambia con un modo registrado.

No imitar: `RetryUntilSuccessful -1` sin tope, `halt()` bloqueante, `defer_failsafes`, reescritura a C++/BT.CPP/XML por sí misma, y copiar el feedback de `GoToLocalMode` (sección 2.3).

Límites de esta revisión: no compilé ni ejecuté nada (todo `COLCON_IGNORE`); no leí en detalle `auto_apms_mission/src/*`, `executor_node.cpp`/`generic_executor_node.cpp` (30 kB), `lifecycle_nodes.cpp`, `composition_nodes.cpp`, los skills `takeoff/land/rtl/arm_disarm/mission/direct_actuators` ni los tests; las afirmaciones
sobre el comportamiento **interno de PX4** frente a modos externos (failsafe, arming checks, selección desde QGC) están marcadas **[M]**; los `release/1.17` de dependencias no se contrastaron contra nuestro `px4_msgs` (`main`) más allá de las constantes citadas en el aviso 3.
