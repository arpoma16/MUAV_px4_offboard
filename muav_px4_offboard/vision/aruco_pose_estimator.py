#!/usr/bin/env python3
"""
@Description: Estimates a stable pose for the ArUco landing marker from aruco_detector's
    raw, noisy per-frame detections: a constant-velocity Kalman filter tracks position
    (x, y, z, vx, vy, vz) and a low-pass (slerp-based) filter smooths orientation. While
    the marker is briefly not detected, the estimator keeps predicting from the last
    known state (dead reckoning) instead of dropping straight to "not detected", which
    absorbs short occlusions/blur without stale-looking jumps. If the marker stays lost
    for longer than lost_timeout_sec, prediction stops and marker_detected=false is
    published, mirroring aruco_detector's "no stale data" contract.
@Input Topics: <ns>/aruco/pose (geometry_msgs/PoseStamped), <ns>/aruco/detected (std_msgs/Bool)
@Output Topics: aruco_estimated/pose (geometry_msgs/PoseStamped), aruco_estimated/detected (std_msgs/Bool),
    aruco_estimated/velocity (geometry_msgs/Vector3Stamped): velocity of the marker RELATIVE to the camera, in the
    camera optical frame [m/s] (the Kalman velocity states). It is the marker's own motion minus the vehicle's.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from std_msgs.msg import Bool


class ArucoPoseEstimator(Node):
    """Estimates a stable, dead-reckoned pose from aruco_detector's raw pose."""

    def __init__(self):
        super().__init__('aruco_pose_estimator')

        # Declare parameters
        self.declare_parameter('pose_topic', 'aruco/pose')
        self.declare_parameter('detected_topic', 'aruco/detected')
        self.declare_parameter('estimated_pose_topic', 'aruco_estimated/pose')
        self.declare_parameter('estimated_detected_topic', 'aruco_estimated/detected')
        self.declare_parameter('estimated_velocity_topic', 'aruco_estimated/velocity')
        self.declare_parameter('lost_timeout_sec', 1.0)
        self.declare_parameter('process_noise_pos', 0.05)
        self.declare_parameter('process_noise_vel', 0.5)
        self.declare_parameter('measurement_noise_pos', 0.02)
        self.declare_parameter('orientation_alpha', 0.3)

        self.lost_timeout_sec = float(self.get_parameter('lost_timeout_sec').value)
        self.orientation_alpha = float(self.get_parameter('orientation_alpha').value)
        self.q_pos = float(self.get_parameter('process_noise_pos').value)
        self.q_vel = float(self.get_parameter('process_noise_vel').value)
        self.r_pos = float(self.get_parameter('measurement_noise_pos').value)

        # Kalman state: [x, y, z, vx, vy, vz]
        self.state = np.zeros(6)
        self.covariance = np.eye(6) * 1e6
        self.filtered_orientation = None  # (x, y, z, w), None until first measurement
        self.last_predict_time = None
        self.last_detection_time = None
        self.initialized = False

        # Publishers
        self.estimated_pose_pub = self.create_publisher(
            PoseStamped, self.get_parameter('estimated_pose_topic').value, 10)
        self.estimated_detected_pub = self.create_publisher(
            Bool, self.get_parameter('estimated_detected_topic').value, 10)
        self.estimated_velocity_pub = self.create_publisher(
            Vector3Stamped, self.get_parameter('estimated_velocity_topic').value, 10)

        # Subscribers
        self.create_subscription(
            PoseStamped, self.get_parameter('pose_topic').value,
            self.pose_callback, 10)
        self.create_subscription(
            Bool, self.get_parameter('detected_topic').value,
            self.detected_callback, 10)

        # Fixed-rate prediction/publish loop, independent of detection rate
        self.timer_period = 1.0 / 30.0
        self.create_timer(self.timer_period, self.timer_callback)

        self.get_logger().info('=' * 60)
        self.get_logger().info('Aruco Pose Estimator Node Started')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'Lost timeout: {self.lost_timeout_sec} s')
        self.get_logger().info('=' * 60)

    def detected_callback(self, msg):
        """Track whether aruco_detector currently sees the marker (for the lost timeout)."""
        if msg.data:
            self.last_detection_time = self.get_clock().now()

    def pose_callback(self, msg):
        """Correct the Kalman filter and orientation estimate with a new raw measurement."""
        now = self.get_clock().now()
        self.last_detection_time = now
        self.last_header = msg.header

        position = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        orientation = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w])

        if not self.initialized:
            self.state[:3] = position
            self.state[3:] = 0.0
            self.covariance = np.eye(6) * 1e-2
            self.filtered_orientation = orientation
            self.last_predict_time = now
            self.initialized = True
            return

        self._predict(now)
        self._correct(position)
        self.filtered_orientation = self._slerp(
            self.filtered_orientation, orientation, self.orientation_alpha)

    def timer_callback(self):
        """Predict forward at a fixed rate and publish the current filtered pose."""
        if not self.initialized:
            return

        now = self.get_clock().now()
        lost_for = (now - self.last_detection_time).nanoseconds / 1e9
        if lost_for > self.lost_timeout_sec:
            self.estimated_detected_pub.publish(Bool(data=False))
            self.initialized = False
            return

        self._predict(now)

        pose_msg = PoseStamped()
        pose_msg.header = self.last_header
        pose_msg.header.stamp = now.to_msg()
        pose_msg.pose.position.x = float(self.state[0])
        pose_msg.pose.position.y = float(self.state[1])
        pose_msg.pose.position.z = float(self.state[2])
        pose_msg.pose.orientation.x = float(self.filtered_orientation[0])
        pose_msg.pose.orientation.y = float(self.filtered_orientation[1])
        pose_msg.pose.orientation.z = float(self.filtered_orientation[2])
        pose_msg.pose.orientation.w = float(self.filtered_orientation[3])

        self.estimated_pose_pub.publish(pose_msg)
        self.estimated_detected_pub.publish(Bool(data=True))

        velocity_msg = Vector3Stamped()
        velocity_msg.header = pose_msg.header
        velocity_msg.vector.x = float(self.state[3])
        velocity_msg.vector.y = float(self.state[4])
        velocity_msg.vector.z = float(self.state[5])
        self.estimated_velocity_pub.publish(velocity_msg)

    def _predict(self, now):
        """Advance the constant-velocity Kalman model to `now`."""
        dt = (now - self.last_predict_time).nanoseconds / 1e9
        self.last_predict_time = now
        if dt <= 0.0:
            return

        f = np.eye(6)
        f[0, 3] = dt
        f[1, 4] = dt
        f[2, 5] = dt

        q = np.diag([
            self.q_pos, self.q_pos, self.q_pos,
            self.q_vel, self.q_vel, self.q_vel]) * dt

        self.state = f @ self.state
        self.covariance = f @ self.covariance @ f.T + q

    def _correct(self, measured_position):
        """Correct the predicted state with a new position measurement."""
        h = np.zeros((3, 6))
        h[0, 0] = h[1, 1] = h[2, 2] = 1.0
        r = np.eye(3) * self.r_pos

        innovation = measured_position - h @ self.state
        s = h @ self.covariance @ h.T + r
        k = self.covariance @ h.T @ np.linalg.inv(s)

        self.state = self.state + k @ innovation
        self.covariance = (np.eye(6) - k @ h) @ self.covariance

    @staticmethod
    def _slerp(q_from, q_to, alpha):
        """Spherically interpolate a fraction `alpha` of the way from q_from to q_to."""
        dot = np.dot(q_from, q_to)
        if dot < 0.0:
            q_to = -q_to
            dot = -dot

        if dot > 0.9995:
            result = q_from + alpha * (q_to - q_from)
            return result / np.linalg.norm(result)

        theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
        theta = theta_0 * alpha
        sin_theta_0 = np.sin(theta_0)
        s_from = np.sin(theta_0 - theta) / sin_theta_0
        s_to = np.sin(theta) / sin_theta_0
        return s_from * q_from + s_to * q_to


def main(args=None):
    """Main function to initialize and run the node."""
    rclpy.init(args=args)

    try:
        aruco_pose_estimator_node = ArucoPoseEstimator()
        rclpy.spin(aruco_pose_estimator_node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error: {e}')
    finally:
        if 'aruco_pose_estimator_node' in locals():
            aruco_pose_estimator_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
