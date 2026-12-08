from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    description = Path(get_package_share_directory('g1_description'))
    package = Path(get_package_share_directory('g1_mujoco'))
    config = package / 'config'
    urdf = (description / 'urdf/g1_29dof.urdf').read_text()
    slam = ["'", LaunchConfiguration('slam'), "'.lower() == 'true'"]
    nav = ["'", LaunchConfiguration('nav'), "'.lower() == 'true'"]

    def nav2_node(package, executable, name, *parameters):
        return Node(package=package, executable=executable, name=name, output='screen',
                    parameters=[str(config / 'nav2.yaml'), *parameters])

    def lifecycle(name, nodes):
        return Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name=name,
                    output='screen', parameters=[{'autostart': True, 'node_names': nodes}])

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false',
                              description='true: không mở cửa sổ MuJoCo'),
        DeclareLaunchArgument('rviz', default_value='false', description='true: mở thêm RViz'),
        DeclareLaunchArgument('slam', default_value='false', description='true: vẽ bản đồ bằng slam_toolbox'),
        DeclareLaunchArgument('nav', default_value='false',
                              description='true: tự đi tới đích bằng Nav2 (bản đồ có sẵn, hoặc đang vẽ nếu slam:=true)'),
        DeclareLaunchArgument('map', default_value=str(package / 'maps/nha.yaml'),
                              description='bản đồ cho Nav2 khi không chạy SLAM'),
        Node(
            package='g1_mujoco',
            executable='sim_node',
            name='g1_sim',
            output='screen',
            emulate_tty=True,
            parameters=[
                str(config / 'sim.yaml'),
                {'headless': ParameterValue(LaunchConfiguration('headless'), value_type=bool)},
            ],
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': urdf, 'publish_frequency': 100.0}],  # đủ cho 50 Hz
        ),
        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            output='screen',
            parameters=[str(config / 'slam.yaml')],
            condition=IfCondition(LaunchConfiguration('slam')),
        ),
        # Định vị trên bản đồ có sẵn
        GroupAction([
            nav2_node('nav2_map_server', 'map_server', 'map_server', {'yaml_filename': LaunchConfiguration('map')}),
            nav2_node('nav2_amcl', 'amcl', 'amcl'),
            lifecycle('lifecycle_manager_localization', ['map_server', 'amcl']),
        ], condition=IfCondition(PythonExpression([*nav, ' and not ', *slam]))),
        # Tìm đường và đi theo
        GroupAction([
            nav2_node('nav2_planner', 'planner_server', 'planner_server'),
            nav2_node('nav2_controller', 'controller_server', 'controller_server'),
            nav2_node('nav2_behaviors', 'behavior_server', 'behavior_server'),
            nav2_node('nav2_bt_navigator', 'bt_navigator', 'bt_navigator',
                      {'default_nav_to_pose_bt_xml': str(config / 'navigate.xml')}),
            lifecycle('lifecycle_manager_navigation',
                      ['planner_server', 'controller_server', 'behavior_server', 'bt_navigator']),
        ], condition=IfCondition(LaunchConfiguration('nav'))),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', [str(description / 'rviz'), '/', PythonExpression(
                ["'nav.rviz' if ", *slam, ' or ', *nav, " else 'g1.rviz'"])]],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
