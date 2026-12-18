"""Display the full hand tree, computing passive joint positions from motor sliders."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    pkg=Path(get_package_share_directory('amazing_piper_description'))
    full=(pkg/'urdf/AmazingPiper_adapter90.urdf').read_text()
    control=(pkg/'urdf/AmazingPiper_adapter90_control.urdf').read_text()
    return LaunchDescription([
        DeclareLaunchArgument('use_gui',default_value='true'),
        DeclareLaunchArgument('use_rviz',default_value='true'),
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'robot_description':ParameterValue(full,value_type=str)}],output='screen'),
        Node(package='joint_state_publisher_gui',executable='joint_state_publisher_gui',condition=IfCondition(LaunchConfiguration('use_gui')),parameters=[{'robot_description':ParameterValue(control,value_type=str)}],remappings=[('joint_states','/amazing_piper/command_joint_states')]),
        Node(package='amazing_piper_description',executable='closed_loop_joint_state_publisher.py',parameters=[{'kinematics_file':str(pkg/'config/hand_kinematics.json')}],output='screen'),
        Node(package='rviz2',executable='rviz2',condition=IfCondition(LaunchConfiguration('use_rviz')),arguments=['-d',str(pkg/'rviz/model.rviz')])
    ])
