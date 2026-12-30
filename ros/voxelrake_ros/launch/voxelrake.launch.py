"""ros2 launch voxelrake_ros voxelrake.launch.py points:=/your/points make_map:=true"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGUMENTS = {"base_frame": "", "make_map": "false", "detect_objects": "true", "use_gpu": "true"}


def generate_launch_description():
    parameters = {
        name: ParameterValue(
            LaunchConfiguration(name), value_type=str if name == "base_frame" else bool
        )
        for name in ARGUMENTS
    }
    return LaunchDescription(
        [DeclareLaunchArgument("points", default_value="/points")]
        + [DeclareLaunchArgument(name, default_value=value) for name, value in ARGUMENTS.items()]
        + [
            Node(
                package="voxelrake_ros",
                executable="voxelrake",
                remappings=[("points", LaunchConfiguration("points"))],
                parameters=[parameters],
                output="screen",
            )
        ]
    )
