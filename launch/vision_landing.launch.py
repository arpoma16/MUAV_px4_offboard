#!/usr/bin/env python3
"""
Launch file for autonomous ArUco vision-based landing.
Brings up the full perception -> control chain: aruco_detector (marker pose in the
camera frame), aruco_pose_estimator (Kalman-filtered/dead-reckoned pose), and
vision_landing (takeoff + velocity-controlled descent centered on the marker).
"""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """Generate launch description for the vision landing stack."""

    namespace = LaunchConfiguration('namespace', default='uav_1')

    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='uav_1',
        description='Namespace of the vehicle (prefixes all relative topics)'
    )

    mav_sys_id_arg = DeclareLaunchArgument(
        'MAV_SYS_ID',
        default_value='1',
        description='MAVLink system ID of the target vehicle, used as VehicleCommand.target_system'
    )

    # --- aruco_detector parameters ---
    image_topic_arg = DeclareLaunchArgument(
        'image_topic', default_value='camera/image',
        description='Raw or rectified nadir camera image topic')
    camera_info_topic_arg = DeclareLaunchArgument(
        'camera_info_topic', default_value='camera/camera_info',
        description='CameraInfo topic with the camera intrinsics')
    aruco_dictionary_arg = DeclareLaunchArgument(
        'aruco_dictionary', default_value='DICT_4X4_50',
        description='OpenCV ArUco dictionary name (e.g. DICT_4X4_50, DICT_5X5_50)')
    marker_id_arg = DeclareLaunchArgument(
        'marker_id', default_value='0',
        description='Expected ID of the landing marker')
    marker_size_arg = DeclareLaunchArgument(
        'marker_size', default_value='0.8',
        description='Physical side length of the marker, in meters')
    publish_debug_image_arg = DeclareLaunchArgument(
        'publish_debug_image', default_value='true',
        description='Publish an annotated debug image on aruco/debug_image')

    # --- aruco_pose_estimator parameters ---
    lost_timeout_sec_arg = DeclareLaunchArgument(
        'lost_timeout_sec', default_value='1.0',
        description='Seconds without a detection before marker_detected is published as false')
    process_noise_pos_arg = DeclareLaunchArgument(
        'process_noise_pos', default_value='0.05',
        description='Kalman process noise for position states')
    process_noise_vel_arg = DeclareLaunchArgument(
        'process_noise_vel', default_value='0.5',
        description='Kalman process noise for velocity states')
    measurement_noise_pos_arg = DeclareLaunchArgument(
        'measurement_noise_pos', default_value='0.02',
        description='Kalman measurement noise for the raw position measurement')
    orientation_alpha_arg = DeclareLaunchArgument(
        'orientation_alpha', default_value='0.3',
        description='Slerp step fraction toward each new raw orientation measurement')

    # --- vision_landing parameters ---
    takeoff_height_arg = DeclareLaunchArgument(
        'takeoff_height', default_value='5.0',
        description='Altitude in meters to climb to before starting the vision-guided descent')
    takeoff_offset_x_arg = DeclareLaunchArgument(
        'takeoff_offset_x', default_value='1.0',
        description='NED north offset (m) from the arm point applied to the takeoff target, to test off-center descents')
    takeoff_offset_y_arg = DeclareLaunchArgument(
        'takeoff_offset_y', default_value='1.0',
        description='NED east offset (m) from the arm point applied to the takeoff target, to test off-center descents')
    takeoff_yaw_arg = DeclareLaunchArgument(
        'takeoff_yaw', default_value='0.5',
        description='Yaw (rad) held during takeoff and descent')
    yaw_kp_arg = DeclareLaunchArgument(
        'yaw_kp', default_value='1.0',
        description='Proportional gain from yaw error (rad) to yaw rate command (rad/s) during DESCENDING')
    max_yaw_rate_arg = DeclareLaunchArgument(
        'max_yaw_rate', default_value='0.5',
        description='Clamp in rad/s for the yaw rate command during DESCENDING')
    descent_speed_arg = DeclareLaunchArgument(
        'descent_speed', default_value='0.1',
        description='Constant downward speed in m/s while centering on the marker')
    max_horizontal_speed_arg = DeclareLaunchArgument(
        'max_horizontal_speed', default_value='0.5',
        description='Clamp in m/s for the horizontal centering velocity command')
    xy_kp_arg = DeclareLaunchArgument(
        'xy_kp', default_value='0.4',
        description='Proportional gain from marker horizontal error (m) to velocity (m/s)')
    centered_xy_tolerance_arg = DeclareLaunchArgument(
        'centered_xy_tolerance', default_value='0.15',
        description='Horizontal error in meters considered "centered" over the marker')
    land_height_arg = DeclareLaunchArgument(
        'land_height', default_value='0.6',
        description='Height above the launch point in meters below which NAV_LAND is triggered')
    marker_lost_timeout_sec_arg = DeclareLaunchArgument(
        'marker_lost_timeout_sec', default_value='3.0',
        description='Seconds the marker can be lost before the vehicle hovers and waits')
    camera_roll_offset_arg = DeclareLaunchArgument(
        'camera_roll_offset', default_value='-1.5707963267948966',
        description='Fixed camera-optical to body(FRD) rotation offset (radians), for a nadir-mounted camera')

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

    aruco_pose_estimator_node = Node(
        package='muav_gcs_offboard',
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

    vision_landing_node = Node(
        package='muav_gcs_offboard',
        executable='vision_landing',
        namespace=namespace,
        name='vision_landing',
        output='screen',
        parameters=[{
            'namespace': namespace,
            'MAV_SYS_ID': LaunchConfiguration('MAV_SYS_ID'),
            'takeoff_height': LaunchConfiguration('takeoff_height'),
            'takeoff_offset_x': LaunchConfiguration('takeoff_offset_x'),
            'takeoff_offset_y': LaunchConfiguration('takeoff_offset_y'),
            'takeoff_yaw': LaunchConfiguration('takeoff_yaw'),
            'yaw_kp': LaunchConfiguration('yaw_kp'),
            'max_yaw_rate': LaunchConfiguration('max_yaw_rate'),
            'descent_speed': LaunchConfiguration('descent_speed'),
            'max_horizontal_speed': LaunchConfiguration('max_horizontal_speed'),
            'xy_kp': LaunchConfiguration('xy_kp'),
            'centered_xy_tolerance': LaunchConfiguration('centered_xy_tolerance'),
            'land_height': LaunchConfiguration('land_height'),
            'marker_lost_timeout_sec': LaunchConfiguration('marker_lost_timeout_sec'),
            'camera_roll_offset': LaunchConfiguration('camera_roll_offset'),
        }]
    )

    return LaunchDescription([
        namespace_arg,
        mav_sys_id_arg,
        image_topic_arg,
        camera_info_topic_arg,
        aruco_dictionary_arg,
        marker_id_arg,
        marker_size_arg,
        publish_debug_image_arg,
        lost_timeout_sec_arg,
        process_noise_pos_arg,
        process_noise_vel_arg,
        measurement_noise_pos_arg,
        orientation_alpha_arg,
        takeoff_height_arg,
        takeoff_offset_x_arg,
        takeoff_offset_y_arg,
        takeoff_yaw_arg,
        yaw_kp_arg,
        max_yaw_rate_arg,
        descent_speed_arg,
        max_horizontal_speed_arg,
        xy_kp_arg,
        centered_xy_tolerance_arg,
        land_height_arg,
        marker_lost_timeout_sec_arg,
        camera_roll_offset_arg,
        aruco_detector_node,
        aruco_pose_estimator_node,
        vision_landing_node,
    ])
