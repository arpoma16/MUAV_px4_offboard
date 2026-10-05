import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
import subprocess


class HMIGateway(Node):
    def __init__(self):
        super().__init__('hmi_gateway_manager')

        # ROS 2 no admite listas de diccionarios como parámetro, así que cada
        # filtro se describe con tres arrays paralelos (mismo índice = mismo filtro).
        self.declare_parameter('sources', Parameter.Type.STRING_ARRAY)
        self.declare_parameter('targets', Parameter.Type.STRING_ARRAY)
        self.declare_parameter('rates_hz', Parameter.Type.DOUBLE_ARRAY)
        sources = self.get_parameter('sources').value or []
        targets = self.get_parameter('targets').value or []
        rates = self.get_parameter('rates_hz').value or []

        self.processes = []

        if not sources:
            self.get_logger().warn("No se definieron tópicos para filtrar en los parámetros.")
            return

        if not (len(sources) == len(targets) == len(rates)):
            self.get_logger().error(
                f"sources ({len(sources)}), targets ({len(targets)}) y rates_hz ({len(rates)}) "
                "deben tener la misma longitud.")
            return

        namespace = self.get_namespace()
        for i, (source, target, rate) in enumerate(zip(sources, targets, rates)):
            hz = str(float(rate))

            # Comando: ros2 run topic_tools throttle messages <source> <hz> <target>
            # Cada throttle es un proceso aparte y NO hereda el namespace de este nodo:
            # se lo pasamos con __ns para que los 'target' relativos cuelguen de él, y
            # un __node único para que no haya nodos con el mismo nombre.
            cmd = [
                'ros2', 'run', 'topic_tools', 'throttle', 'messages', source, hz, target,
                '--ros-args', '-r', f'__ns:={namespace}', '-r', f'__node:=throttle_{i}',
            ]

            proc = subprocess.Popen(cmd)
            self.processes.append(proc)
            self.get_logger().info(f"Filtrando [{namespace}]: {source} -> {target} @ {hz} Hz")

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
    except KeyboardInterrupt:
        pass
    finally:
        node.on_shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
