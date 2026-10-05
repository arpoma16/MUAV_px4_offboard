import rclpy
from rclpy.node import Node
import subprocess

class HMIGateway(Node):
    def __init__(self):
        super().__init__('hmi_gateway_manager')
        
        # Declaramos que esperamos una lista de diccionarios (vía parámetros)
        self.declare_parameter('topics_to_filter', rclpy.Parameter.Type.PARAMETER_DICT_ARRAY)
        topics = self.get_parameter('topics_to_filter').value
        
        self.processes = []
        
        if not topics:
            self.get_logger().warn("No se definieron tópicos para filtrar en los parámetros.")
            return

        for item in topics:
            # Al usar namespaces en el launch, los 'target' se vuelven relativos automáticamente
            source = item['source']
            target = item['target']
            hz = str(float(item['hz']))
            
            # Comando: ros2 run topic_tools throttle messages <source> <hz> <target>
            cmd = ['ros2', 'run', 'topic_tools', 'throttle', 'messages', source, hz, target]
            
            proc = subprocess.Popen(cmd)
            self.processes.append(proc)
            self.get_logger().info(f"Filtrando [{self.get_namespace()}]: {source} -> {target} @ {hz} Hz")

    def on_shutdown(self):
        for proc in self.processes:
            proc.terminate()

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
        rclpy.shutdown()