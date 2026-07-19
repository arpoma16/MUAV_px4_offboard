#!/usr/bin/env python3
"""
Launch file for aruco_detector node.
Detects a single ArUco landing marker and publishes its pose relative to the drone.
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Generate launch description for the aruco detector node."""
    
    namespace = LaunchConfiguration('namespace', default='px4_3')

    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='px4_3',
        description='Namespace of the vehicle (prefixes all relative topics)'
    )

    image_topic_arg = DeclareLaunchArgument(
        'image_topic',
        default_value='camera/image',
        description='Raw or rectified nadir camera image topic'
    )

    camera_info_topic_arg = DeclareLaunchArgument(
        'camera_info_topic',
        default_value='camera/camera_info',
        description='CameraInfo topic with the camera intrinsics'
    )

    aruco_dictionary_arg = DeclareLaunchArgument(
        'aruco_dictionary',
        default_value='DICT_4X4_50',
        description='OpenCV ArUco dictionary name (e.g. DICT_4X4_50, DICT_5X5_50)'
    )

    marker_id_arg = DeclareLaunchArgument(
        'marker_id',
        default_value='0',
        description='Expected ID of the landing marker'
    )

    marker_size_arg = DeclareLaunchArgument(
        'marker_size',
        default_value='0.8',
        description='Physical side length of the marker, in meters'
    )

    publish_debug_image_arg = DeclareLaunchArgument(
        'publish_debug_image',
        default_value='true',
        description='Publish an annotated debug image on aruco/debug_image'
    )

    aruco_detector_node = Node(
        package='muav_gcs_offboard',
        executable='aruco_detector',
        namespace=namespace,
        name='aruco_detector',
        output='screen',
        parameters=[{
            'image_topic': LaunchConfiguration('image_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
            'aruco_dictionary': LaunchConfiguration('aruco_dictionary'),
            'marker_id': LaunchConfiguration('marker_id'),
            'marker_size': LaunchConfiguration('marker_size'),
            'publish_debug_image': LaunchConfiguration('publish_debug_image'),
        }]
    )

    return LaunchDescription([
        namespace_arg,
        image_topic_arg,
        camera_info_topic_arg,
        aruco_dictionary_arg,
        marker_id_arg,
        marker_size_arg,
        publish_debug_image_arg,
        aruco_detector_node
    ])
