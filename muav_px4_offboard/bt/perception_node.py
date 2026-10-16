#!/usr/bin/env python3
"""Perception node: frontal obstacle distance and dynamic activation distance for the mission tree.

Sources (parameter ``source``):
  * 'lidar' : 3D point cloud (x500_gimbal_collision_lidar, enable_lidar). The cloud is moved to the body
              and odom frames with tf2, points under ground + margin are dropped and only a vertical
              corridor around the drone altitude is kept.
  * 'cones' : the six distance cones of ObstacleInfo; the ground is removed geometrically from the
              height and pitch of the vehicle (a cone only reports its minimum, so no per-point filter).
  * 'auto'  : lidar while its cloud is fresh and TF is available, otherwise the cones.

Visualization (only while somebody subscribes, see rviz/local_map.rviz):
  ``<ns>/bt/local_map``          PointCloud2 (odom frame): the occupied cells of the 3D memory, x y z intensity=confidence
  ``<ns>/bt/local_map_grid``     nav_msgs/OccupancyGrid: top-down slice of the 3D map as the planner has it (the window,
                                 confidence 0-100 of max_confidence, window border = 3); see ``map_debug``
  ``<ns>/bt/clear_map``          std_srvs/Trigger: forget every remembered obstacle
  ``<ns>/bt/local_map_markers``  MarkerArray: d_seguridad sphere and one line per direction up to the closest obstacle

Publishes ``<ns>/bt/obstacle_metrics`` (std_msgs/Float32MultiArray, sensor QoS):
  [d_obstaculo_frontal, d_umbral_activa, d_lateral_izq, d_lateral_der, speed, source,
   d_trasero, d_arriba, d_abajo,
   d_mapa_frontal, d_mapa_trasero, d_mapa_izq, d_mapa_der, d_mapa_arriba, d_mapa_abajo]
  source: 0 none, 1 cones, 2 lidar. A distance of 999 means "nothing seen".
  The d_mapa_* values come from the local 3D obstacle memory (core/local_map.py), fed with the whole lidar
  cloud (ground removed) and the cones: four 90-degree sectors with no gaps plus up/down, remembered for
  ``map_memory_time`` seconds after the obstacle leaves the field of view.
  Rear comes from the lidar (or the back cone); up/down always come from the up/down cones of ObstacleInfo
  (down with the ground removed from the height and pitch of the vehicle).
"""

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Float32MultiArray
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray
from px4_msgs.msg import VehicleAttitude, VehicleLocalPosition
import tf2_ros

from muav_gcs_interfaces.msg import ObstacleInfo
from muav_px4_offboard.core import perception as P
from muav_px4_offboard.core.local_map import LocalMap3D, cone_arc_points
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
        self.declare_parameter('map_enable', True)
        self.declare_parameter('map_resolution', 0.25)         # [m] cell size
        self.declare_parameter('map_size_xy', 20.0)            # [m] side of the map (centered on the vehicle)
        self.declare_parameter('map_size_z', 10.0)             # [m] height of the map
        self.declare_parameter('map_memory_time', 8.0)         # [s] an unseen obstacle is forgotten after this
        self.declare_parameter('map_self_radius', 0.5)         # [m] points/cells this close are the vehicle itself
        self.declare_parameter('map_vertical_band', 0.6)       # [m] horizontal sectors use cells within +-band
        self.declare_parameter('map_footprint_radius', 0.6)    # [m] radius of the up/down column
        self.declare_parameter('map_max_range', 10.0)          # [m]
        self.declare_parameter('map_publish_hz', 5.0)          # [Hz] RViz topics (only while subscribed)
        self.declare_parameter('map_max_confidence', 3.0)      # cap of the accumulated confidence (memory grows with it)
        self.declare_parameter('lidar_hit_gain', 0.05)         # confidence added per lidar scan that sees a cell again
        self.declare_parameter('cone_hit_gain', 0.1)           # same, per cone message
        self.declare_parameter('cone_arc_enable', True)        # mark an arc across each horizontal cone, not a point
        self.declare_parameter('cone_half_hfov', 0.2618)       # [rad] horizontal half angle of a cone (sim: +-15 deg)
        self.declare_parameter('cone_arc_shape', 'arc')        # 'arc' (circle, conservative) | 'flat' (segment, wall-like)
        self.declare_parameter('cone_arc_extent', 2.0)         # how far the arc goes, in half angles of the cone
        self.declare_parameter('cone_sigma_fraction', 0.75)    # Gaussian sigma as a fraction of the half angle
        self.declare_parameter('map_debug', True)              # log, every map_debug_period, how the map moves and is re-seen
        self.declare_parameter('map_debug_period', 1.0)        # [s]
        self.declare_parameter('cone_confidence', 0.6)         # cone hits are weaker than lidar hits (they fade sooner)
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

        self.map = None
        if g('map_enable'):
            self.map = LocalMap3D(g('map_resolution'), (g('map_size_xy'), g('map_size_xy'), g('map_size_z')),
                                  g('map_memory_time'), max_confidence=g('map_max_confidence'))
        self.lidar_gain, self.cone_gain = g('lidar_hit_gain'), g('cone_hit_gain')
        self.map_self_radius, self.map_band = g('map_self_radius'), g('map_vertical_band')
        self.map_footprint, self.map_range = g('map_footprint_radius'), g('map_max_range')
        self.cone_confidence = g('cone_confidence')
        self.cone_arc, self.cone_half_hfov = g('cone_arc_enable'), g('cone_half_hfov')
        self.cone_sigma_fraction, self.map_res = g('cone_sigma_fraction'), g('map_resolution')
        self.cone_arc_extent, self.cone_arc_shape = g('cone_arc_extent'), g('cone_arc_shape')
        self._shift_acc = np.zeros(3, dtype=int)         # cells the window moved since the last debug line
        self._dropped_acc = 0                            # occupied cells that left the window since then
        self._stats_acc = {'cones': [0, 0, 0], 'lidar': [0, 0, 0]}   # touched, confirmed, weak since then
        self._last_pos = None
        self._last_decay = None
        self._viz = None             # (position, yaw, six map distances) of the last metrics tick

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Latest data
        self.speed = 0.0
        self.height_agl = 0.0
        self.pitch = 0.0
        self.cones = None            # (d_front, d_left, d_right, d_back, d_up, d_down, rx_time)
        self.cloud = None            # (d_front, d_left, d_right, d_rear, rx_time)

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
        if self.map is not None:
            self.map_cloud_publisher = self.create_publisher(PointCloud2, f'{self.ns}/bt/local_map', 1)
            self.map_marker_publisher = self.create_publisher(MarkerArray, f'{self.ns}/bt/local_map_markers', 1)
            self.create_timer(1.0 / float(g('map_publish_hz')), self.publish_map_viz)
            self.create_service(Trigger, f'{self.ns}/bt/clear_map', self.handle_clear_map)
            self.map_grid_publisher = self.create_publisher(OccupancyGrid, f'{self.ns}/bt/local_map_grid', 1)
            if g('map_debug'):
                self.create_timer(float(g('map_debug_period')), self.log_map_debug)
        self.get_logger().info(f'Perception source={self.source}, publishing {self.ns}/bt/obstacle_metrics')

    # --- inputs ---------------------------------------------------------------------------------
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _drone_pose(self):
        """(position in odom, yaw in odom) of the vehicle from TF, or None."""
        try:
            t = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException:
            return None
        tr, q = t.transform.translation, t.transform.rotation
        return np.array([tr.x, tr.y, tr.z]), P.yaw_from_quat(q.x, q.y, q.z, q.w)

    def _recenter(self, center) -> None:
        """Follow the vehicle with the window and keep count of how far it moved (for the debug line)."""
        self._shift_acc += self.map.recenter(center)
        self._dropped_acc += self.map.last_dropped
        self._last_pos = np.asarray(center, dtype=float)

    def _count(self, source, stats) -> None:
        acc = self._stats_acc[source]
        acc[0] += stats.touched
        acc[1] += stats.confirmed
        acc[2] += stats.weak

    def _mark_cones(self) -> None:
        """Put the cone readings in the map, weaker than the lidar. A horizontal cone does not say where in its
        field of view the obstacle is: it marks an arc across it, with a Gaussian confidence (strongest on the
        axis). The weak edges become occupied only if the obstacle keeps being seen (evidence accumulates)."""
        pose = self._drone_pose()
        if self.map is None or pose is None:
            return
        pos, yaw = pose
        self._recenter(pos)
        front, lft, rgt, back, d_up, d_down = self.cones[:6]
        points, values, gains = [], [], []
        for base, d in ((yaw, front), (yaw + math.pi, back), (yaw + math.pi / 2.0, lft), (yaw - math.pi / 2.0, rgt)):
            if d >= P.NO_OBSTACLE:
                continue
            if self.cone_arc:
                pts, w = cone_arc_points(pos, base, d, self.cone_half_hfov, self.map_res, self.cone_sigma_fraction,
                                         extent=self.cone_arc_extent, shape=self.cone_arc_shape)
            else:
                pts, w = pos + d * np.array([[math.cos(base), math.sin(base), 0.0]]), np.ones(1)
            points.append(pts)
            values.append(self.cone_confidence * w)
            gains.append(self.cone_gain * w)
        for vec, d in ((np.array([0.0, 0.0, 1.0]), d_up), (np.array([0.0, 0.0, -1.0]), d_down)):
            if d < P.NO_OBSTACLE:
                points.append((pos + vec * d).reshape(1, 3))
                values.append(np.array([self.cone_confidence]))
                gains.append(np.array([self.cone_gain]))
        if points:
            self._count('cones', self.map.integrate(np.vstack(points), np.concatenate(values),
                                                    gain=np.concatenate(gains)))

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
        up = msg.up.distance if msg.up.detected else math.inf
        down = msg.down.distance if msg.down.detected else math.inf
        self.cones = (cone('front'), cone('left'), cone('right'), cone('back'),
                      up if math.isfinite(up) else P.NO_OBSTACLE,
                      P.down_without_ground(down, self.height_agl, self.pitch, self.ground_margin),
                      self._now())
        self._mark_cones()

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
            self.cloud = (P.NO_OBSTACLE,) * 4 + (self._now(),)
            return
        pts = np.column_stack([raw['x'], raw['y'], raw['z']]).astype(float)

        def tf_parts(t):
            tr, q = t.transform.translation, t.transform.rotation
            return (tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w)

        body = P.transform_points(pts, *tf_parts(to_body))
        odom_pts = P.transform_points(pts, *tf_parts(to_odom))
        z_world = odom_pts[:, 2]
        z_drone = drone.transform.translation.z
        if self.map is not None:
            drone_pos = np.array(tf_parts(drone)[0])
            self._recenter(drone_pos)
            # Whole cloud, only the ground removed (the map is 3D); the vehicle's own points are skipped
            self._count('lidar', self.map.integrate(
                odom_pts[z_world >= self.z_ground + self.ground_margin], 1.0,
                exclude_center=drone_pos, exclude_radius=self.map_self_radius, gain=self.lidar_gain))
        kept = P.filter_points(body, z_world, self.z_ground, z_drone, self.ground_margin, self.band)
        left, right = P.lateral_distances(kept)
        self.cloud = (P.frontal_distance(kept, self.half_width), left, right, P.rear_distance(kept), self._now())

    # --- output ---------------------------------------------------------------------------------
    def _fresh_at(self, data, index) -> bool:
        return data is not None and (self._now() - data[index]) <= self.sensor_timeout

    def _fresh(self, data) -> bool:
        return self._fresh_at(data, -1)

    def publish_metrics(self) -> None:
        use_lidar = self.source in ('lidar', 'auto') and self._fresh(self.cloud)
        use_cones = (not use_lidar) and self.source in ('cones', 'auto') and self._fresh(self.cones)
        if use_lidar:
            d_front, d_left, d_right, d_back, _ = self.cloud
            source = SOURCE_LIDAR
        elif use_cones:
            d_front, d_left, d_right, d_back = self.cones[:4]
            source = SOURCE_CONES
        else:
            d_front = d_left = d_right = d_back = P.NO_OBSTACLE
            source = SOURCE_NONE
        # Vertical cones are independent of the horizontal source
        d_up = d_down = P.NO_OBSTACLE
        if self.source in ('cones', 'auto') and self._fresh_at(self.cones, -1):
            d_up, d_down = self.cones[4], self.cones[5]

        map_d = (P.NO_OBSTACLE,) * 6
        if self.map is not None:
            now = self._now()
            if self._last_decay is not None:
                self.map.decay(now - self._last_decay)
            self._last_decay = now
            pose = self._drone_pose()
            if pose is not None:
                map_d = self.map.directional_distances(pose[0], pose[1], self.map_band, self.map_footprint,
                                                       self.map_self_radius, self.map_range)
                self._viz = (pose[0], pose[1], map_d)

        d_activa = P.activation_distance(self.speed, self.t_reaccion, self.a_max, self.d_seguridad)
        msg = Float32MultiArray()
        msg.data = [float(min(d_front, P.NO_OBSTACLE)), float(d_activa),
                    float(min(d_left, P.NO_OBSTACLE)), float(min(d_right, P.NO_OBSTACLE)),
                    float(self.speed), float(source),
                    float(min(d_back, P.NO_OBSTACLE)), float(min(d_up, P.NO_OBSTACLE)),
                    float(min(d_down, P.NO_OBSTACLE))] + [float(min(d, P.NO_OBSTACLE)) for d in map_d]
        self.publisher.publish(msg)


    def handle_clear_map(self, request, response):
        """Forget every remembered obstacle (like Nav2's clear costmap): ghosts, a wrong self radius, ..."""
        self.map.grid[:] = 0.0
        self.get_logger().warn('Local map cleared')
        response.success, response.message = True, 'local map cleared'
        return response

    # --- visualization --------------------------------------------------------------------------
    def log_map_debug(self) -> None:
        """One line per period: how the window followed the vehicle and whether the sensors re-see what the map knows.
        ``re-seen`` close to 100 % while moving means the vehicle is travelling ALONG an obstacle (the new readings land
        on cells that are already occupied); a low value means new obstacles or the map is not being matched."""
        if self.map is None or self._last_pos is None:
            return
        offset = (self._last_pos - self.map.window_center()) / self.map_res          # vehicle vs. window center, in cells
        parts = []
        for name, (touched, confirmed, weak) in self._stats_acc.items():
            occupied = touched - weak
            if occupied > 0:
                parts.append(f"{name}: {occupied} occupied hits, re-seen {100.0 * confirmed / occupied:.0f}% "
                             f"(new {occupied - confirmed}), {weak} weak")
        self.get_logger().info(
            f"map window origin=({self.map.origin[0]:.2f}, {self.map.origin[1]:.2f}, {self.map.origin[2]:.2f}) "
            f"shifted {tuple(int(v) for v in self._shift_acc)} cells (dropped {self._dropped_acc} occupied) "
            f"vehicle-from-center=({offset[0]:+.1f}, {offset[1]:+.1f}, {offset[2]:+.1f}) cells "
            f"occupied={int((self.map.grid >= self.map.threshold).sum())} | " + ('; '.join(parts) or 'no hits'))
        self._shift_acc[:] = 0
        self._dropped_acc = 0
        self._stats_acc = {'cones': [0, 0, 0], 'lidar': [0, 0, 0]}

    def publish_map_grid(self, stamp) -> None:
        """Top-down slice at the vehicle height as an OccupancyGrid, in the window the planner really uses."""
        pose = self._drone_pose()
        if pose is None:
            return
        z = float(pose[0][2])
        layer = self.map.slice_xy(z, self.map_band)                                   # [nx, ny]
        data = np.clip(layer / self.map.max_confidence, 0.0, 1.0) * 100.0
        data[np.logical_and(data > 0.0, data < 1.0)] = 1.0                              # weak marks stay visible
        data = np.ceil(data).astype(np.int8)
        for edge in (data[0, :], data[-1, :], data[:, 0], data[:, -1]):                 # the window border
            edge[edge == 0] = 3
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, self.odom_frame
        msg.info.resolution = float(self.map.res)
        msg.info.width, msg.info.height = int(data.shape[0]), int(data.shape[1])
        msg.info.origin.position.x, msg.info.origin.position.y = float(self.map.origin[0]), float(self.map.origin[1])
        msg.info.origin.position.z = z
        msg.info.origin.orientation.w = 1.0
        msg.data = data.T.flatten().tolist()                                            # row-major, x fastest
        self.map_grid_publisher.publish(msg)

    def publish_map_viz(self) -> None:
        stamp = self.get_clock().now().to_msg()
        if self.map_grid_publisher.get_subscription_count() > 0:
            self.publish_map_grid(stamp)
        if self.map_cloud_publisher.get_subscription_count() > 0:
            pts = self.map.occupied_points()
            cloud = PointCloud2()
            cloud.header.stamp, cloud.header.frame_id = stamp, self.odom_frame
            cloud.height, cloud.width = 1, len(pts)
            cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                            for i, n in enumerate(('x', 'y', 'z', 'intensity'))]
            cloud.is_bigendian, cloud.point_step = False, 16
            cloud.row_step, cloud.is_dense = 16 * len(pts), True
            cloud.data = pts.tobytes()
            self.map_cloud_publisher.publish(cloud)

        if self.map_marker_publisher.get_subscription_count() > 0 and self._viz is not None:
            pos, yaw, dists = self._viz
            fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            up = np.array([0.0, 0.0, 1.0])
            directions = (fwd, -fwd, left, -left, up, -up)    # front, back, left, right, up, down

            def marker(mid, kind):
                m = Marker()
                m.header.stamp, m.header.frame_id = stamp, self.odom_frame
                m.ns, m.id, m.type, m.action = 'local_map', mid, kind, Marker.ADD
                m.pose.orientation.w = 1.0
                m.lifetime = Duration(seconds=1.0).to_msg()    # a stalled node must not leave stale markers behind
                return m

            sphere = marker(0, Marker.SPHERE)     # safety distance around the vehicle
            sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = (float(v) for v in pos)
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 2.0 * self.d_seguridad
            sphere.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.15)

            lines = marker(1, Marker.LINE_LIST)   # vehicle -> closest obstacle per direction
            lines.scale.x = 0.05
            for vec, d in zip(directions, dists):
                if d >= P.NO_OBSTACLE:
                    continue
                color = ColorRGBA(r=1.0, g=0.1, b=0.1, a=1.0) if d <= self.d_seguridad \
                    else ColorRGBA(r=0.1, g=0.9, b=0.2, a=1.0)
                for point in (pos, pos + vec * d):
                    lines.points.append(self._point(point))
                    lines.colors.append(color)
            self.map_marker_publisher.publish(MarkerArray(markers=[sphere, lines]))

    @staticmethod
    def _point(v):
        from geometry_msgs.msg import Point
        return Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
