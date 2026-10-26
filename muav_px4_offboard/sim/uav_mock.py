#!/usr/bin/env python3
# Mock de un UAV PX4: recibe una mision (LoadMission) y la comanda (start_stop),
# simula el movimiento por los waypoints en NED y publica la telemetria en los
# mismos topics /fmu/out/... que produciria PX4/SITL, para probar el GCS sin
# firmware ni Gazebo. Equivalente en px4_msgs del simulador ROS1 de referencia.
# Tambien simula la descarga de archivos (DownloadFilesByDateRange) copiando
# un set de archivos dummy a una carpeta "mission_<fecha>", igual que hacia
# el nodo equivalente en ROS1.

import math
import os
import shutil
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import (
    VehicleLocalPosition,
    VehicleGlobalPosition,
    VehicleStatus,
    VehicleGnss,
    SensorGnss,
    BatteryStatus,
)
from std_srvs.srv import SetBool
from muav_gcs_interfaces.srv import LoadMission, GCSCommand
from muav_gcs_interfaces.msg import GCSCommandAck
from muav_gcs_interfaces.action import DownloadFilesByDateRange
from enum import Enum
from datetime import datetime, timezone
from geographiclib.geodesic import Geodesic
from muav_px4_offboard.core.coordinate_transform import gps_to_ned
from muav_px4_offboard.core.px4_topics import fmu_out_topic

# Archivos dummy creados en <media_path>/source si la carpeta esta vacia,
# para tener algo que "descargar" sin depender de un filesystem externo.
DUMMY_SOURCE_FILES = [
    'DJI_0001.jpg', 'DJI_0002.jpg', 'DJI_0003.jpg',
    'DJI_0001.mp4', 'DJI_0002.mp4',
]

FILE_TYPE_EXTENSIONS = {
    'image': ('.jpg', '.jpeg', '.png'),
    'video': ('.mp4', '.mov', '.avi'),
    'all': None,
}


class UAVState(Enum):
    """Estados del UAV simulado."""
    IDLE = 0
    TAKEOFF = 1
    FLYING = 2
    LANDING = 3


def ned_to_gps(north, east, lat_ref, lon_ref):
    """Convierte un desplazamiento NED (metros) a lat/lon absolutas.

    Inversa de gps_to_ned: dado el origen (lat_ref, lon_ref) y el offset
    Norte/Este en metros, devuelve la posicion geografica del vehiculo.
    """
    geod = Geodesic.WGS84
    dist = math.hypot(north, east)
    if dist == 0.0:
        return lat_ref, lon_ref
    azimuth = math.degrees(math.atan2(east, north))  # 0=N, 90=E
    g = geod.Direct(lat_ref, lon_ref, azimuth, dist)
    return g['lat2'], g['lon2']


class UAVMock(Node):
    """Nodo que simula un UAV PX4 para pruebas del GCS."""

    def __init__(self) -> None:
        super().__init__('uav_mock')

        # Parametros (igual patron que offboard_mission)
        self.declare_parameter('namespace', '')
        self.namespace = self.get_parameter('namespace').value
        self.ns = f'/{self.namespace}' if self.namespace else ''

        self.declare_parameter('MAV_SYS_ID', 1)
        self.drone_id = int(self.get_parameter('MAV_SYS_ID').value)

        # Home point (lat, lon, alt AMSL). El GCS suele arrancar aca.
        self.declare_parameter('home_lat', 37.193646)
        self.declare_parameter('home_lon', -6.702930)
        self.declare_parameter('home_alt', 0.0)
        self.home_lat = float(self.get_parameter('home_lat').value)
        self.home_lon = float(self.get_parameter('home_lon').value)
        self.home_alt = float(self.get_parameter('home_alt').value)

        # Velocidades de la simulacion
        self.declare_parameter('vel_idle', 5.0)   # m/s crucero
        self.declare_parameter('vel_z', 2.0)      # m/s vertical
        self.vel_idle = float(self.get_parameter('vel_idle').value)
        self.vel_z = float(self.get_parameter('vel_z').value)

        # Descarga de bateria simulada (voltaje nominal LiPo 6S: 25.2V -> 19.8V)
        self.declare_parameter('battery_voltage_full', 25.2)
        self.declare_parameter('battery_voltage_empty', 19.8)
        self.declare_parameter('battery_discharge_rate', 0.0005)  # /s en estado FLYING
        self.battery_voltage_full = float(self.get_parameter('battery_voltage_full').value)
        self.battery_voltage_empty = float(self.get_parameter('battery_voltage_empty').value)
        self.battery_discharge_rate = float(self.get_parameter('battery_discharge_rate').value)

        # Carpeta simulada de medios del UAV (equivalente a UAV_MEDIA_PATH).
        # 'mission' (origen) es compartida entre todos los UAV mock; el
        # destino de cada descarga se separa por namespace/sys_id mas abajo.
        self.declare_parameter('media_path', '/root/ros2_ws/src/external/uav_media')
        self.media_path = self.get_parameter('media_path').value
        self.media_source_path = os.path.join(self.media_path, 'mission')
        self.ensure_dummy_source_files()

        self.get_logger().info(
            f"UAV mock {self.ns} sys_id {self.drone_id} "
            f"home ({self.home_lat}, {self.home_lon}, {self.home_alt})"
        )

        # QoS identico al de offboard_mission (BEST_EFFORT / TRANSIENT_LOCAL)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers de telemetria (los /fmu/out que escucha offboard/GCS)
        self.local_pos_pub = self.create_publisher(
            VehicleLocalPosition, fmu_out_topic(self.ns, 'vehicle_local_position', VehicleLocalPosition), qos_profile)
        self.global_pos_pub = self.create_publisher(
            VehicleGlobalPosition, f'{self.ns}/fmu/out/vehicle_global_position', qos_profile)
        self.status_pub = self.create_publisher(
            VehicleStatus, fmu_out_topic(self.ns, 'vehicle_status', VehicleStatus), qos_profile)
        self.gps_pub = self.create_publisher(
            VehicleGnss, f'{self.ns}/fmu/out/vehicle_gnss', qos_profile)
        self.battery_pub = self.create_publisher(
            BatteryStatus, fmu_out_topic(self.ns, 'battery_status', BatteryStatus), qos_profile)

        # Servicios: mismos nombres/tipos que offboard_mission
        self.srv_load = self.create_service(
            LoadMission, f'{self.ns}/offboard/mission_load', self.handle_load_mission)
        self.srv_start_stop = self.create_service(
            SetBool, f'{self.ns}/offboard/mission/start_stop', self.handle_start_stop)

        # Cliente para notificar al GCS el fin de mision (landing completo)
        self.gcs_command_client = self.create_client(GCSCommand, '/GCS/GCSCommand')

        # Accion de descarga de archivos: corre en su propio callback group
        # reentrante para no bloquear el timer de telemetria (20 Hz) mientras
        # "copia" archivos con sleeps que simulan latencia de transferencia.
        self.download_action_server = ActionServer(
            self,
            DownloadFilesByDateRange,
            f'{self.ns}/offboard/download_files_by_date_range',
            execute_callback=self.execute_download_files,
            callback_group=ReentrantCallbackGroup(),
        )

        # Estado de la simulacion (posicion en NED relativa al home)
        self.state = UAVState.IDLE
        self.pos = [0.0, 0.0, 0.0]     # NED [north, east, down] (m)
        self.vel = [0.0, 0.0, 0.0]     # NED [vn, ve, vd] (m/s)
        self.heading = 0.0             # rad, -pi..pi rel a Norte
        self.takeoff_height = -10.0    # down negativo = arriba (m)

        self.wp = []                   # lista de waypoints NED [n, e, d]
        self.wp_index = 0
        self.armed = False
        self.mission_loaded = False
        self.start = False

        self.battery_remaining = 1.0   # 1.0 (llena) .. 0.0 (vacia)

        self.dt = 0.05  # 20 Hz
        self.timer = self.create_timer(self.dt, self.step)
        self.get_logger().info('UAV mock listo (20 Hz).')

    # ---- Servicios -------------------------------------------------------

    def handle_load_mission(self, request, response):
        """Carga la mision: convierte waypoints GPS a NED rel al home."""
        self.wp = []
        for wp in request.request.waypoint:
            ned = gps_to_ned(
                wp.latitude, wp.longitude, wp.altitude,
                self.home_lat, self.home_lon, self.home_alt,
            )
            self.wp.append(list(ned))

        self.wp_index = 0
        self.mission_loaded = len(self.wp) > 0
        response.success = self.mission_loaded
        self.get_logger().info(
            f"Mision cargada con {len(self.wp)} waypoints." if self.mission_loaded
            else "Mision vacia, no se cargo nada."
        )
        return response

    def handle_start_stop(self, request, response):
        """Arranca o detiene la ejecucion de la mision."""
        self.start = request.data
        if self.start:
            if not self.mission_loaded:
                self.get_logger().warn("Start recibido sin mision cargada.")
                response.success = False
                return response
            self.state = UAVState.TAKEOFF
            self.armed = True
            self.get_logger().info("Mision iniciada: despegando.")
        else:
            self.state = UAVState.LANDING
            self.get_logger().info("Mision detenida: aterrizando.")
        response.success = True
        return response

    def notify_mission_finished(self):
        """Notifica al GCS que la mision termino (llamada tras el landing)."""
        if not self.gcs_command_client.service_is_ready():
            self.get_logger().warn(
                "Servicio /GCS/GCSCommand no disponible, no se notifica fin de mision."
            )
            return

        request = GCSCommand.Request()
        request.request.timestamp = self.now_us()
        request.request.sender_ns = self.namespace
        request.request.command = request.request.GCS_CMD_FINISHED_MISSION
        future = self.gcs_command_client.call_async(request)
        future.add_done_callback(self.handle_mission_finished_response)

    def handle_mission_finished_response(self, future):
        try:
            response = future.result()
        except Exception as e:
            self.get_logger().error(f"Fallo al notificar fin de mision: {e}")
            return
        if response.reply.result == GCSCommandAck.GCS_CMD_RESULT_ACCEPTED:
            self.get_logger().info("GCS confirmo fin de mision.")
        else:
            self.get_logger().warn(
                f"GCS respondio fin de mision con result={response.reply.result}"
            )

    # ---- Descarga de archivos (accion) ------------------------------------

    def ensure_dummy_source_files(self):
        """Crea <media_path>/source con archivos dummy si no existen."""
        os.makedirs(self.media_source_path, exist_ok=True)
        if os.listdir(self.media_source_path):
            return
        for name in DUMMY_SOURCE_FILES:
            with open(os.path.join(self.media_source_path, name), 'wb') as f:
                f.write(os.urandom(1024))

    @staticmethod
    def parse_iso_datetime(value):
        """Parsea ISO 8601 tolerando el sufijo 'Z' (UTC).

        datetime.fromisoformat() no acepta la 'Z' hasta Python 3.11 y el
        container corre 3.10, asi que la normalizamos a '+00:00'. Si el
        string no trae tzinfo, asumimos UTC.
        """
        if value.endswith('Z'):
            value = value[:-1] + '+00:00'
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def execute_download_files(self, goal_handle):
        """Simula la descarga: copia archivos de source/ a mission_<fecha>/."""
        goal = goal_handle.request
        self.get_logger().info(
            f"Descarga solicitada: {goal.init_date} -> {goal.finish_date} "
            f"(file_type={goal.file_type})"
        )

        result = DownloadFilesByDateRange.Result()

        # Parse date range
        try:
            init_dt = self.parse_iso_datetime(goal.init_date)
            finish_dt = self.parse_iso_datetime(goal.finish_date)
        except ValueError as e:
            self.get_logger().error(f'Invalid date format: {e}')
            result.success = False
            goal_handle.abort()
            return result

        extensions = FILE_TYPE_EXTENSIONS.get(goal.file_type)
        source_files = sorted(os.listdir(self.media_source_path))
        if extensions is not None:
            source_files = [f for f in source_files if f.lower().endswith(extensions)]

        folder_name = f"{self.namespace}/{init_dt.strftime('mission_%Y_%m_%d_%H_%M')}"
        mission_folder = os.path.join(self.media_path, folder_name)
        os.makedirs(mission_folder, exist_ok=True)

        feedback = DownloadFilesByDateRange.Feedback()
        total_files = len(source_files)
        files_downloaded = 0
        files_failed = 0

        for index, file_name in enumerate(source_files):
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.success = False
                result.files_downloaded = files_downloaded
                result.files_failed = files_failed
                result.mission_folder = mission_folder
                return result

            time.sleep(0.2)  # simula latencia de transferencia por archivo
            try:
                shutil.copy2(
                    os.path.join(self.media_source_path, file_name),
                    os.path.join(mission_folder, file_name),
                )
                files_downloaded += 1
            except OSError as e:
                self.get_logger().error(f"Fallo copiando {file_name}: {e}")
                files_failed += 1

            feedback.current_file_index = index + 1
            feedback.total_files = total_files
            feedback.current_file_name = file_name
            feedback.progress_percent = (
                100.0 * (index + 1) / total_files if total_files else 100.0
            )
            goal_handle.publish_feedback(feedback)

        if goal.delete_after_download:
            # La carpeta de origen es compartida entre todos los UAV mock:
            # borrarla rompe la descarga de los demas nodos. En un UAV real
            # cada uno tiene su propia SD card, aca no hay tal aislamiento.
            self.get_logger().warn(
                "delete_after_download ignorado: la carpeta de origen es "
                "compartida entre todos los UAV mock."
            )

        goal_handle.succeed()
        result.success = files_failed == 0
        result.files_downloaded = files_downloaded
        result.files_failed = files_failed
        result.mission_folder = mission_folder
        self.get_logger().info(
            f"Descarga completa: {files_downloaded} ok, {files_failed} fallidos, "
            f"carpeta {mission_folder}"
        )
        return result

    # ---- Simulacion ------------------------------------------------------

    def move_towards(self, target, speed_xy, speed_z):
        """Avanza self.pos hacia target un paso dt. Devuelve True si llego."""
        dn = target[0] - self.pos[0]
        de = target[1] - self.pos[1]
        dd = target[2] - self.pos[2]

        dist_xy = math.hypot(dn, de)
        dist_3d = math.sqrt(dist_xy ** 2 + dd ** 2)

        if dist_3d < 0.3:
            self.pos = [target[0], target[1], target[2]]
            self.vel = [0.0, 0.0, 0.0]
            return True

        # Reparto de velocidad en las componentes
        vd = (speed_z * dd / dist_3d) if dist_3d > 0 else 0.0
        v_xy = (speed_xy * dist_xy / dist_3d) if dist_3d > 0 else 0.0
        vn = (v_xy * dn / dist_xy) if dist_xy > 0 else 0.0
        ve = (v_xy * de / dist_xy) if dist_xy > 0 else 0.0

        self.vel = [vn, ve, vd]
        self.pos[0] += vn * self.dt
        self.pos[1] += ve * self.dt
        self.pos[2] += vd * self.dt

        # Heading apuntando a la direccion de movimiento (FACE_PATH)
        if dist_xy > 0.1:
            self.heading = math.atan2(de, dn)
        return False

    def step(self):
        """Loop principal: avanza la maquina de estados y publica telemetria."""
        if self.state == UAVState.TAKEOFF:
            if self.move_towards([0.0, 0.0, self.takeoff_height], self.vel_z, self.vel_z):
                self.get_logger().info("Despegue completo, iniciando ruta.")
                self.state = UAVState.FLYING
                self.wp_index = 0

        elif self.state == UAVState.FLYING:
            if self.wp_index < len(self.wp):
                target = self.wp[self.wp_index]
                if self.move_towards(target, self.vel_idle, self.vel_z):
                    self.get_logger().info(f"Waypoint {self.wp_index + 1} alcanzado.")
                    self.wp_index += 1
            else:
                self.get_logger().info("Ruta terminada, aterrizando.")
                self.state = UAVState.LANDING

        elif self.state == UAVState.LANDING:
            if self.move_towards([self.pos[0], self.pos[1], 0.0], self.vel_z, self.vel_z):
                self.get_logger().info("Aterrizaje completo.")
                self.state = UAVState.IDLE
                self.armed = False
                self.start = False
                self.notify_mission_finished()

        if self.armed:
            self.battery_remaining = max(
                0.0, self.battery_remaining - self.battery_discharge_rate * self.dt
            )

        self.publish_telemetry()

    # ---- Publicacion de telemetria --------------------------------------

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def publish_telemetry(self):
        ts = self.now_us()
        lat, lon = ned_to_gps(self.pos[0], self.pos[1], self.home_lat, self.home_lon)
        alt_amsl = self.home_alt - self.pos[2]  # down negativo => altitud sube

        # --- VehicleLocalPosition (NED) ---
        lp = VehicleLocalPosition()
        lp.timestamp = ts
        lp.timestamp_sample = ts
        lp.xy_valid = True
        lp.z_valid = True
        lp.v_xy_valid = True
        lp.v_z_valid = True
        lp.x = float(self.pos[0])
        lp.y = float(self.pos[1])
        lp.z = float(self.pos[2])
        lp.vx = float(self.vel[0])
        lp.vy = float(self.vel[1])
        lp.vz = float(self.vel[2])
        lp.heading = float(self.heading)
        lp.xy_global = True
        lp.z_global = True
        lp.ref_lat = self.home_lat
        lp.ref_lon = self.home_lon
        lp.ref_alt = float(self.home_alt)
        self.local_pos_pub.publish(lp)

        # --- VehicleGlobalPosition (WGS84) ---
        gp = VehicleGlobalPosition()
        gp.timestamp = ts
        gp.timestamp_sample = ts
        gp.lat = lat
        gp.lon = lon
        gp.alt = float(alt_amsl)
        gp.alt_ellipsoid = float(alt_amsl)
        self.global_pos_pub.publish(gp)

        # --- VehicleGnss (fix 3D valido) ---
        # Como PX4: el receptor seleccionado va anidado en .receiver. El heading ya no
        # forma parte de SensorGnss (vive en vehicle_gnss_heading) y no se simula.
        gnss = VehicleGnss()
        gnss.timestamp = ts
        gnss.timestamp_sample = ts
        gnss.usable = True
        rx = gnss.receiver
        rx.timestamp = ts
        rx.timestamp_sample = ts
        rx.latitude = lat
        rx.longitude = lon
        rx.altitude_msl = float(alt_amsl)
        rx.altitude_ellipsoid = float(alt_amsl)
        rx.fix_type = SensorGnss.FIX_TYPE_3D
        rx.satellites_used = 12
        rx.eph = 0.5
        rx.epv = 0.8
        rx.ground_speed = float(math.hypot(self.vel[0], self.vel[1]))
        rx.vel_north = float(self.vel[0])
        rx.vel_east = float(self.vel[1])
        rx.vel_down = float(self.vel[2])
        rx.vel_ned_valid = True
        self.gps_pub.publish(gnss)

        # --- BatteryStatus ---
        voltage = self.battery_voltage_empty + self.battery_remaining * (
            self.battery_voltage_full - self.battery_voltage_empty
        )
        bat = BatteryStatus()
        bat.timestamp = ts
        bat.connected = True
        bat.voltage_v = float(voltage)
        bat.current_a = 15.0 if self.armed else 0.0
        bat.discharged_mah = float((1.0 - self.battery_remaining) * 10000.0)
        bat.remaining = float(self.battery_remaining)
        bat.scale = 1.0
        bat.time_remaining_s = float(
            self.battery_remaining / self.battery_discharge_rate
        ) if self.battery_discharge_rate > 0 else float('nan')
        bat.temperature = 25.0
        bat.cell_count = 6
        bat.warning = (
            BatteryStatus.WARNING_CRITICAL if self.battery_remaining < 0.1
            else BatteryStatus.WARNING_LOW if self.battery_remaining < 0.2
            else BatteryStatus.WARNING_NONE
        )
        self.battery_pub.publish(bat)

        # --- VehicleStatus ---
        st = VehicleStatus()
        st.timestamp = ts
        st.arming_state = (
            VehicleStatus.ARMING_STATE_ARMED if self.armed
            else VehicleStatus.ARMING_STATE_DISARMED
        )
        st.nav_state = (
            VehicleStatus.NAVIGATION_STATE_OFFBOARD if self.armed
            else VehicleStatus.NAVIGATION_STATE_MANUAL
        )
        st.system_id = self.drone_id
        st.pre_flight_checks_pass = True
        self.status_pub.publish(st)


def main(args=None) -> None:
    print('Starting UAV mock node...')
    rclpy.init(args=args)
    node = UAVMock()
    # MultiThreadedExecutor: la accion de descarga usa time.sleep bloqueante
    # y no debe congelar el timer de telemetria de 20 Hz del mismo nodo.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
