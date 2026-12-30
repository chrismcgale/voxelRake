"""ros2 launch voxelrake_ros voxelrake.launch.py points:=/your/points make_map:=true"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGUMENTS = {
    "base_frame": "",
    "make_map": "false",
    "detect_objects": "true",
    "use_gpu": "true",
    # "reliable" loses no scan, but the publisher must also be reliable.
    "reliability": "best_effort",
}
TEXT = ("base_frame", "reliability")


def generate_launch_description():
    parameters = {
        name: ParameterValue(LaunchConfiguration(name), value_type=str if name in TEXT else bool)
        for name in ARGUMENTS
    }
    reliability = parameters.pop("reliability")
    return LaunchDescription(
        [DeclareLaunchArgument("points", default_value="/points")]
        + [DeclareLaunchArgument(name, default_value=value) for name, value in ARGUMENTS.items()]
        + [
            Node(
                package="voxelrake_ros",
                executable="node",
                remappings=[("points", LaunchConfiguration("points"))],
                parameters=[
                    parameters,
                    {
                        (
                            "qos_overrides.",
                            LaunchConfiguration("points"),
                            ".subscription.reliability",
                        ): reliability
                    },
                ],
                output="screen",
            )
        ]
    )
