# MUAV_px4_offboard

## Versiones de mensajes de PX4

Desde PX4 1.16 cada mensaje versiona por su cuenta y el topic lleva la versión
(`<topic>_v<N>`, v0 = sin sufijo). Este paquete **no traduce mensajes**:

- Se compila siempre contra `px4_msgs` **main** (PX4 1.18). `core/px4_topics.py::fmu_out_topic()`
  arma el nombre del topic (p. ej. `/uav_1/fmu/out/vehicle_status_v4`) con el `MESSAGE_VERSION`
  de ese `px4_msgs`, y el bridge MQTT publica el JSON en `muav/<device>/pub/<slot>`, sin versión.
- Si el firmware del dron es otro (p. ej. 1.15), el que adapta es el
  [translation node de PX4](https://docs.px4.io/main/en/ros2/px4_ros2_msg_translation_node.html),
  uno por dron, con el namespace del dron y junto al Agent XRCE-DDS:

  ```bash
  cd <ws> && $PX4_DIR/Tools/copy_to_ros_ws.sh . && colcon build && source install/setup.bash
  ros2 run translation_node translation_node_bin --ros-args -r __ns:=/<device>
  ```

  Se compila desde un PX4 igual o más nuevo que el más nuevo de los dos lados.
- **No** compilar este paquete contra un `px4_msgs` viejo: el bridge pediría y mandaría al GCS la
  estructura vieja, y el GCS espera la de main. La versión que cuenta es la del `px4_msgs` del
  paquete, no la del firmware.
- `config/topics.yaml` lleva los sufijos fijos (`_v4`, `_v1`): actualizarlos si cambia la versión
  de algún mensaje.
- Límites (docs de PX4): experimental; no traduce servicios en ROS Humble; sin probar todavía en SITL.

# References
- https://github.com/Jaeyoung-Lim/px4-offboard/blob/master/launch/visualize.launch.py