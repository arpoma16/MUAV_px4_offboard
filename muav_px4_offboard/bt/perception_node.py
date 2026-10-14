#!/usr/bin/env python3
"""Perception node: frontal obstacle distance and dynamic activation distance for the mission tree.

Sources (parameter ``source``):
  * 'lidar' : 3D point cloud (x500_gimbal_collision_lidar, enable_lidar). The cloud is moved to the body
              and odom frames with tf2, points under ground + margin are dropped and only a vertical
              corridor around the drone altitude is kept.
  * 'cones' : the six distance cones of ObstacleInfo; the ground is removed geometrically from the
              height and pitch of the vehicle (a cone only reports its minimum, so no per-point filter).
  * 'auto'  : lidar while its cloud is fresh and TF is available, otherwise the cones.

Publishes ``<ns>/bt/obstacle_metrics`` (std_msgs/Float32MultiArray, sensor QoS):
  [d_obstaculo_frontal, d_umbral_activa, d_lateral_izq, d_lateral_der, speed, source]
  source: 0 none, 1 cones, 2 lidar. A distance of 999 means "nothing seen".
"""

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
import tf2_ros

from muav_gcs_interfaces.msg import ObstacleInfo
from muav_px4_offboard.core import perception as P
from muav_px4_offboard.core.px4_topics import fmu_out_topic

SOURCE_NONE, SOURCE_CONES, SOURCE_LIDAR = 0, 1, 2


class PerceptionNode(Node):

    def __init__(self) -> None:
        super().__init__('perception')

        self.declare_parameter('namespace', '')
        namespace = self.get_parameter('namespace').value
        self.ns = f'/{namespace}' if namespace else ''
        prefix = f'{namespace}/' if namespace else ''

        self.declare_parameter('source', 'auto')
        self.declare_parameter('t_reaccion', 0.3)
        self.declare_parameter('a_max', 2.0)
        self.declare_parameter('d_seguridad', 1.5)
        self.declare_parameter('ground_margin', 0.35)
        self.declare_parameter('corridor_band', 0.5)
        self.declare_parameter('corridor_half_width', 1.0)
        self.declare_parameter('z_ground', 0.0)
        self.declare_parameter('cone_half_vfov', 0.1221)
        self.declare_parameter('sensor_timeout', 0.5)
        self.declare_parameter('publish_rate_hz', 20.0)
        self.declare_parameter('lidar_topic', f'{self.ns}/lidar/points')
        self.declare_parameter('lidar_frame', f'{prefix}lidar_link')
        self.declare_parameter('odom_frame', f'{prefix}odom')
        self.declare_parameter('base_frame', f'{prefix}base_link')
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.source = g('source')
        self.t_reaccion, self.a_max, self.d_seguridad = g('t_reaccion'), g('a_max'), g('d_seguridad')
        self.ground_margin, self.band, self.half_width = g('ground_margin'), g('corridor_band'), g('corridor_half_width')
        self.z_ground, self.half_vfov, self.sensor_timeout = g('z_ground'), g('cone_half_vfov'), g('sensor_timeout')
        self.lidar_frame, self.odom_frame, self.base_frame = g('lidar_frame'), g('odom_frame'), g('base_frame')

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Latest data
        self.speed = 0.0
        self.height_agl = 0.0
        self.pitch = 0.0
        self.cones = None            # (d_front, d_left, d_right, rx_time)
        self.cloud = None            # (d_front, d_left, d_right, rx_time)

        px4_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(VehicleLocalPosition,
                                 fmu_out_topic(self.ns, 'vehicle_local_position', VehicleLocalPosition),
                                 self.on_local_position, px4_qos)
        self.create_subscription(VehicleAttitude, fmu_out_topic(self.ns, 'vehicle_attitude', VehicleAttitude),
                                 self.on_attitude, px4_qos)
        self.create_subscription(ObstacleInfo, f'{self.ns}/obstacle_info', self.on_obstacle_info,
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, g('lidar_topic'), self.on_cloud, qos_profile_sensor_data)

        self.publisher = self.create_publisher(
            Float32MultiArray, f'{self.ns}/bt/obstacle_metrics', qos_profile_sensor_data)
        self.timer = self.create_timer(1.0 / float(g('publish_rate_hz')), self.publish_metrics)
        self.get_logger().info(f'Perception source={self.source}, publishing {self.ns}/bt/obstacle_metrics')

    # --- inputs ---------------------------------------------------------------------------------
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def on_local_position(self, msg) -> None:
        self.speed = math.sqrt(msg.vx ** 2 + msg.vy ** 2 + msg.vz ** 2)
        self.height_agl = -msg.z

    def on_attitude(self, msg) -> None:
        w, x, y, z = msg.q
        self.pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))

    def on_obstacle_info(self, msg) -> None:
        def cone(side):
            c = getattr(msg, side)
            d = c.distance if c.detected else math.inf
            return P.cone_without_ground(d, self.height_agl, self.pitch, self.half_vfov, self.ground_margin)
        self.cones = (cone('front'), cone('left'), cone('right'), self._now())

    def on_cloud(self, msg) -> None:
        if self.source == 'cones':
            return
        try:
            to_body = self.tf_buffer.lookup_transform(self.base_frame, self.lidar_frame, Time(),
                                                      timeout=Duration(seconds=0.05))
            to_odom = self.tf_buffer.lookup_transform(self.odom_frame, self.lidar_frame, Time(),
                                                      timeout=Duration(seconds=0.05))
            drone = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time(),
                                                    timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException as err:
            self.get_logger().warn(f'TF not available for the point cloud: {err}', throttle_duration_sec=5.0)
            return

        raw = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if len(raw) == 0:
            self.cloud = (P.NO_OBSTACLE, P.NO_OBSTACLE, P.NO_OBSTACLE, self._now())
            return
        pts = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(float)

        def tf_parts(t):
            tr, q = t.transform.translation, t.transform.rotation
            return (tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w)

        body = P.transform_points(pts, *tf_parts(to_body))
        z_world = P.transform_points(pts, *tf_parts(to_odom))[:, 2]
        z_drone = drone.transform.translation.z
        kept = P.filter_points(body, z_world, self.z_ground, z_drone, self.ground_margin, self.band)
        left, right = P.lateral_distances(kept)
        self.cloud = (P.frontal_distance(kept, self.half_width), left, right, self._now())

    # --- output ---------------------------------------------------------------------------------
    def _fresh(self, data) -> bool:
        return data is not None and (self._now() - data[3]) <= self.sensor_timeout

    def publish_metrics(self) -> None:
        use_lidar = self.source in ('lidar', 'auto') and self._fresh(self.cloud)
        use_cones = (not use_lidar) and self.source in ('cones', 'auto') and self._fresh(self.cones)
        if use_lidar:
            d_front, d_left, d_right, _ = self.cloud
            source = SOURCE_LIDAR
        elif use_cones:
            d_front, d_left, d_right, _ = self.cones
            source = SOURCE_CONES
        else:
            d_front = d_left = d_right = P.NO_OBSTACLE
            source = SOURCE_NONE

        d_activa = P.activation_distance(self.speed, self.t_reaccion, self.a_max, self.d_seguridad)
        msg = Float32MultiArray()
        msg.data = [float(min(d_front, P.NO_OBSTACLE)), float(d_activa),
                    float(min(d_left, P.NO_OBSTACLE)), float(min(d_right, P.NO_OBSTACLE)),
                    float(self.speed), float(source)]
        self.publisher.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
