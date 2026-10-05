#!/usr/bin/env python3
"""
Launch file for aruco_pose_estimator node.
Estimates a stable, dead-reckoned pose from aruco_detector's raw pose.
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Generate launch description for the aruco pose estimator node."""

    namespace = LaunchConfiguration('namespace', default='px4_3')

    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='px4_3',
        description='Namespace of the vehicle (prefixes all relative topics)'
    )

    lost_timeout_sec_arg = DeclareLaunchArgument(
        'lost_timeout_sec',
        default_value='1.0',
        description='Seconds without a detection before marker_detected is published as false'
    )

    process_noise_pos_arg = DeclareLaunchArgument(
        'process_noise_pos',
        default_value='0.05',
        description='Kalman process noise for position states'
    )

    process_noise_vel_arg = DeclareLaunchArgument(
        'process_noise_vel',
        default_value='0.5',
        description='Kalman process noise for velocity states'
    )

    measurement_noise_pos_arg = DeclareLaunchArgument(
        'measurement_noise_pos',
        default_value='0.02',
        description='Kalman measurement noise for the raw position measurement'
    )

    orientation_alpha_arg = DeclareLaunchArgument(
        'orientation_alpha',
        default_value='0.3',
        description='Slerp step fraction toward each new raw orientation measurement'
    )

    aruco_pose_estimator_node = Node(
        package='muav_px4_offboard',
        executable='aruco_pose_estimator',
        namespace=namespace,
        name='aruco_pose_estimator',
        output='screen',
        parameters=[{
            'lost_timeout_sec': LaunchConfiguration('lost_timeout_sec'),
            'process_noise_pos': LaunchConfiguration('process_noise_pos'),
            'process_noise_vel': LaunchConfiguration('process_noise_vel'),
            'measurement_noise_pos': LaunchConfiguration('measurement_noise_pos'),
            'orientation_alpha': LaunchConfiguration('orientation_alpha'),
        }]
    )

    return LaunchDescription([
        namespace_arg,
        lost_timeout_sec_arg,
        process_noise_pos_arg,
        process_noise_vel_arg,
        measurement_noise_pos_arg,
        orientation_alpha_arg,
        aruco_pose_estimator_node
    ])
