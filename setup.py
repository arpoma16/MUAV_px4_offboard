import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'muav_px4_offboard'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Alvaro Poma',
    maintainer_email='arpoma167@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'offboard_mission = muav_px4_offboard.offboard_mission:main',
            'uav_mock = muav_px4_offboard.uav_mock:main',
            'video_stream_compress = muav_px4_offboard.video_stream_compress:main',
            'image_republish_compress = muav_px4_offboard.image_republish_compress:main',
            'aruco_detector = muav_px4_offboard.aruco_detector:main',
            'aruco_pose_estimator = muav_px4_offboard.aruco_pose_estimator:main',
            'vision_landing = muav_px4_offboard.vision_landing:main',
            'gcs_gateway = muav_px4_offboard.gcs_gateway:main',
        ],
    },
    scripts=[]
)