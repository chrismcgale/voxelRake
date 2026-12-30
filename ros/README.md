# ROS 2 node

`voxelrake_ros` puts the odometry, the detector and the mapper of voxelrake into one ROS 2 node. I tested it with ROS 2 Jazzy on
Ubuntu 24.04, in a container.

## Build

In a workspace with ROS 2, put this repository into `src` and run `colcon build --packages-select voxelrake_ros`. The package takes
the installed library if there is one. If not, it compiles the library of this repository. Without a CUDA compiler, the node uses only
the CPU.

On a computer without ROS, the script uses a container. It needs Podman, and it gets the image `ros:jazzy-ros-base` one time (306 MB):

```bash
ros/container.sh build
SCANS=~/scans ros/container.sh run bash
```

## Run

```bash
ros2 launch voxelrake_ros voxelrake.launch.py points:=/velodyne_points base_frame:=base_link make_map:=true
```

| Topic | Type | Content |
|---|---|---|
| `points` (input) | `sensor_msgs/PointCloud2` | The scans, with float32 `x`, `y` and `z` |
| `~/odometry` | `nav_msgs/Odometry` | Pose in `odom` and the mean velocity since the last scan. The covariance stays 0, which means unknown |
| `~/objects` | `visualization_msgs/MarkerArray` | One box for each object |
| `~/path` | `nav_msgs/Path` | All keyframes in `map`, after the loops |
| `~/map` | `sensor_msgs/PointCloud2` | The map, after each 10 keyframes |

The node also sends the transforms `odom` to `base_frame` and, with `make_map`, `map` to `odom`.

| Parameter | Default | Function |
|---|---|---|
| `base_frame` | empty | The frame of the vehicle. The node gets the sensor position from `/tf_static`. If it is empty, the node uses the sensor frame |
| `use_gpu` | `true` | `false`: the CPU reference on one thread |
| `make_map` | `false` | Finds loops and makes the map |
| `detect_objects` | `true` | Runs the detector |
| `publish_tf` | `true` | Sends the transforms |
| `min_range`, `max_range` | 2.5, 120 | Limits of the odometry in metres |
| `scan_leaf`, `odometry_leaf` | 0.5, 1.0 | Voxel sizes of the odometry in metres |
| `map_leaf`, `map_every` | 0.5, 10 | Voxel size of `~/map`, and the number of keyframes between two maps |

**Time of each point.** The odometry corrects the motion during a scan if the cloud has a time field: `t` or `offset_time` (uint32,
nanoseconds), `time` (float32, seconds) or `timestamp` (float64). Without this field, the node gives a warning and continues.

**Lost scans.** A scan can have 5 MB. In my test, the standard transport of Fast DDS lost most of these messages. These two settings
corrected it: `export FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA`, and `reliability:=reliable` with a reliable publisher.

## Limits

- The mapper runs in the callback of the scan. A keyframe with a loop thus delays the next scan. I did not measure the delay.
- The mapper keeps all keyframes in memory, and nothing limits this.
- The node does not use an inertial sensor.
- I tested with synthetic clouds and with 300 Boreas scans, and not with a real sensor.

## Tests

`test_node.cpp` sends a synthetic street to the node. It compares the odometry with the known path, and the CPU with the GPU. The
reader of the clouds does not use ROS, and `tests/host/test_cloud_reader.cpp` tests it with bad messages.

`play_boreas.py` publishes Boreas scans. On 300 scans, all scans got a pose, and the positions agree with the program `odometry` within
1 mm. They do not have the same bits. I did not find the cause: the container has another compiler and another math library.
