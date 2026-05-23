#!/usr/bin/env python3
# coding: utf-8

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    rs_launch = PathJoinSubstitution([
        FindPackageShare("realsense2_camera"),
        "launch",
        "rs_launch.py",
    ])

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(rs_launch),
            launch_arguments={
                # 关键：保证 topic 是 /gripper/camera/color/image_raw
                "camera_namespace": "gripper",
                "camera_name": "camera",

                # 只开 RGB
                "enable_color": "true",
                "enable_depth": "false",
                "enable_infra1": "false",
                "enable_infra2": "false",
                "enable_gyro": "false",
                "enable_accel": "false",

                # 关闭深度相关
                "align_depth.enable": "false",
                "pointcloud.enable": "false",
                "enable_sync": "false",

                # RGB 分辨率和帧率，和训练数据一致
                "rgb_camera.color_profile": "640x480x30",

                # QoS
                "color_qos": "SENSOR_DATA",
                "color_info_qos": "SENSOR_DATA",
            }.items(),
        )
    ])
