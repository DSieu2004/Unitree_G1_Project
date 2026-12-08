"""Xem G1 trong RViz và kéo thanh trượt đổi tư thế (không chạy mô phỏng)."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('g1_description'))
    urdf = (share / 'urdf/g1_29dof.urdf').read_text()
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': urdf}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui'),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', str(share / 'rviz/g1.rviz'), '-f', 'pelvis']),
    ])
