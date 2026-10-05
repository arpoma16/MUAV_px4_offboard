#!/usr/bin/env python3
"""
@Description: Detects a single ArUco landing marker in a nadir camera stream and
    publishes its pose (solvePnP, via cv2.aruco.estimatePoseSingleMarkers) as
    measured directly in the camera's own frame (msg.header.frame_id) — no
    camera->body transform is applied here. Whatever consumes this pose is
    responsible for that: a fixed nadir/centered offset when there is no
    gimbal, or the live gimbal joint angles when there is one.
    When the marker is not visible, no pose is published (no stale/interpolated
    data) and marker_detected=false is published instead.
@Input Topics: <ns>/camera/image (sensor_msgs/Image), <ns>/camera/camera_info (sensor_msgs/CameraInfo)
@Output Topics: aruco/pose (geometry_msgs/PoseStamped, in the camera frame),
    aruco/detected (std_msgs/Bool), aruco/debug_image (sensor_msgs/Image, optional)
"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from cv_bridge import CvBridge, CvBridgeError


class ArucoDetector(Node):
    """Detects a single ArUco landing marker and publishes its pose relative to the drone."""

    def __init__(self):
        super().__init__('aruco_detector')

        # Declare parameters
        self.declare_parameter('image_topic', 'camera/image')
        self.declare_parameter('camera_info_topic', 'camera/camera_info')
        self.declare_parameter('pose_topic', 'aruco/pose')
        self.declare_parameter('detected_topic', 'aruco/detected')
        self.declare_parameter('debug_image_topic', 'aruco/debug_image')
        self.declare_parameter('aruco_dictionary', 'DICT_5X5_50')
        self.declare_parameter('marker_id', 0)
        self.declare_parameter('marker_size', 0.2)
        self.declare_parameter('publish_debug_image', True)

        # Get parameter values
        self.marker_id = int(self.get_parameter('marker_id').value)
        self.marker_size = float(self.get_parameter('marker_size').value)
        self.publish_debug_image = bool(self.get_parameter('publish_debug_image').value)

        dictionary_name = self.get_parameter('aruco_dictionary').value
        if not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f'Unknown ArUco dictionary: {dictionary_name}')
        self.aruco_dictionary = cv2.aruco.Dictionary_get(getattr(cv2.aruco, dictionary_name))
        self.aruco_parameters = cv2.aruco.DetectorParameters_create()

        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None

        # Publishers
        self.pose_pub = self.create_publisher(
            PoseStamped, self.get_parameter('pose_topic').value, 10)
        self.detected_pub = self.create_publisher(
            Bool, self.get_parameter('detected_topic').value, 10)
        self.debug_image_pub = None
        if self.publish_debug_image:
            self.debug_image_pub = self.create_publisher(
                Image, self.get_parameter('debug_image_topic').value, 10)

        # Subscribers
        self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value,
            self.camera_info_callback, 10)
        self.create_subscription(
            Image, self.get_parameter('image_topic').value,
            self.image_callback, 10)

        # Log configuration
        self.get_logger().info('=' * 60)
        self.get_logger().info('Aruco Detector Node Started')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'Dictionary: {dictionary_name}, target ID: {self.marker_id}')
        self.get_logger().info(f'Marker size: {self.marker_size} m')
        self.get_logger().info('=' * 60)

    def camera_info_callback(self, msg):
        """Cache the latest camera intrinsics, required for solvePnP."""
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64)

    def image_callback(self, msg):
        """Detect the target marker and publish its pose at the camera's frame rate."""
        if self.camera_matrix is None:
            self.get_logger().warn(
                'Waiting for CameraInfo before detecting markers.', throttle_duration_sec=5.0)
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge error: {e}')
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, self.aruco_dictionary, parameters=self.aruco_parameters)

        marker_corners = None
        if ids is not None:
            for i, detected_id in enumerate(ids.flatten()):
                if detected_id == self.marker_id:
                    marker_corners = corners[i]
                    break

        if marker_corners is None:
            self.detected_pub.publish(Bool(data=False))
            if self.publish_debug_image:
                self._publish_debug_image(frame, msg.header, corners, ids)
            return

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [marker_corners], self.marker_size, self.camera_matrix, self.dist_coeffs)
        rvec, tvec = rvecs[0][0], tvecs[0][0]

        pose_camera = PoseStamped()
        pose_camera.header = msg.header
        pose_camera.pose.position.x = float(tvec[0])
        pose_camera.pose.position.y = float(tvec[1])
        pose_camera.pose.position.z = float(tvec[2])
        qx, qy, qz, qw = self._rvec_to_quaternion(rvec)
        pose_camera.pose.orientation.x = qx
        pose_camera.pose.orientation.y = qy
        pose_camera.pose.orientation.z = qz
        pose_camera.pose.orientation.w = qw

        self.pose_pub.publish(pose_camera)
        self.detected_pub.publish(Bool(data=True))
        o = pose_camera.pose.orientation
        roll, pitch, yaw = self._quaternion_to_euler(o.x, o.y, o.z, o.w)
        self.get_logger().info(
            f'Marker {self.marker_id} detected in {pose_camera.header.frame_id}: '
            f'x={pose_camera.pose.position.x:.3f} y={pose_camera.pose.position.y:.3f} '
            f'z={pose_camera.pose.position.z:.3f} '
            f'roll={np.degrees(roll):.1f} pitch={np.degrees(pitch):.1f} yaw={np.degrees(yaw):.1f} deg',
            throttle_duration_sec=1.0
        )

        if self.publish_debug_image:
            self._publish_debug_image(frame, msg.header, corners, ids, rvec, tvec)

    @staticmethod
    def _quaternion_to_euler(qx, qy, qz, qw):
        """Convert a (x, y, z, w) quaternion to (roll, pitch, yaw) in radians."""
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (qw * qy - qz * qx)
        sinp = np.clip(sinp, -1.0, 1.0)
        pitch = np.arcsin(sinp)

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def _rvec_to_quaternion(self, rvec):
        """Convert an OpenCV rotation vector to a (x, y, z, w) quaternion."""
        m, _ = cv2.Rodrigues(rvec)
        trace = m[0, 0] + m[1, 1] + m[2, 2]
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            qw = 0.25 / s
            qx = (m[2, 1] - m[1, 2]) * s
            qy = (m[0, 2] - m[2, 0]) * s
            qz = (m[1, 0] - m[0, 1]) * s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
        return qx, qy, qz, qw

    def _publish_debug_image(self, frame, header, corners, ids, rvec=None, tvec=None):
        """Publish the camera frame annotated with detected markers, for rviz/sim debugging."""
        debug_frame = frame.copy()
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(debug_frame, corners, ids)
        if rvec is not None and tvec is not None:
            cv2.drawFrameAxes(
                debug_frame, self.camera_matrix, self.dist_coeffs,
                rvec, tvec, self.marker_size * 0.5)
        try:
            debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, encoding='bgr8')
            debug_msg.header = header
            self.debug_image_pub.publish(debug_msg)
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge error publishing debug image: {e}')


def main(args=None):
    """Main function to initialize and run the node."""
    rclpy.init(args=args)

    try:
        aruco_detector_node = ArucoDetector()
        rclpy.spin(aruco_detector_node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        if 'aruco_detector_node' in locals():
            aruco_detector_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
