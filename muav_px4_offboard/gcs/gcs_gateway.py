import os
import subprocess

import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

REQUIRED_FIELDS = ('source', 'target', 'hz')


class HMIGateway(Node):
    def __init__(self):
        # ROS 2 no admite listas de diccionarios como parámetro, así que cada filtro
        # es un bloque anidado bajo 'filters' (filters.<nombre>.source/target/hz).
        # Se declaran automáticamente desde el archivo de parámetros / overrides.
        super().__init__(
            'hmi_gateway_manager',
            automatically_declare_parameters_from_overrides=True)

        self.processes = []

        filters = self._read_filters()
        if not filters:
            self.get_logger().warn("No se definieron filtros ('filters.<nombre>.*') en los parámetros.")
            return

        namespace = self.get_namespace()
        throttle_bin = os.path.join(
            get_package_prefix('topic_tools'), 'lib', 'topic_tools', 'throttle')
        for name, cfg in filters.items():
            source, target, hz = cfg['source'], cfg['target'], str(float(cfg['hz']))

            # Comando: throttle messages <source> <hz> <target>
            # Se ejecuta el binario directo y no 'ros2 run': ese wrapper lanza al throttle
            # como proceso hijo, y terminate() mataría al wrapper dejando huérfano al throttle.
            # Cada throttle es un proceso aparte y NO hereda el namespace de este nodo:
            # se lo pasamos con __ns para que los 'target' relativos cuelguen de él, y
            # un __node único para que no haya nodos con el mismo nombre.
            cmd = [
                throttle_bin, 'messages', source, hz, target,
                '--ros-args', '-r', f'__ns:={namespace}', '-r', f'__node:=throttle_{name}',
            ]

            proc = subprocess.Popen(cmd)
            self.processes.append(proc)
            self.get_logger().info(
                f"Filtrando [{namespace}] ({name}): {source} -> {target} @ {hz} Hz")

    def _read_filters(self):
        """Agrupa 'filters.<nombre>.<campo>' en {nombre: {campo: valor}} y valida cada grupo."""
        groups = {}
        for key, param in self.get_parameters_by_prefix('filters').items():
            name, _, field = key.partition('.')
            groups.setdefault(name, {})[field] = param.value

        valid = {}
        for name, cfg in groups.items():
            missing = [f for f in REQUIRED_FIELDS if f not in cfg]
            if not name.isidentifier():
                self.get_logger().error(
                    f"Filtro '{name}' ignorado: el nombre debe ser un identificador válido "
                    "(letras, números y '_'), porque se usa como nombre de nodo.")
            elif missing:
                self.get_logger().error(f"Filtro '{name}' ignorado: faltan campos {missing}.")
            else:
                valid[name] = cfg
        return valid

    def on_shutdown(self):
        for proc in self.processes:
            proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    rclpy.init()
    node = HMIGateway()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.on_shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
