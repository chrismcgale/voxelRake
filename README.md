# voxelrake

A CUDA and C++20 library that finds the objects in each LiDAR scan, follows the motion of the sensor, and builds a map. A scan of
approximately 220,000 points becomes a list of object boxes in 1.6 ms† on a laptop GPU. All kernels are in this repository, from the
prefix scan to the registration. A CPU reference gives the same bits for each stage.

† *Preliminary time from a busy machine. It will be measured again on a quiet machine.*

![A street of cubes turns pale, the cars, people and poles get colours, and a black box appears around each one](docs/images/objects.webp)

*One scan of a street in Toronto from the [Boreas](https://registry.opendata.aws/boreas/) dataset, as voxels of 0.4 m. Ground is grey.
Each coloured group is one cluster, and the black lines are its box. Only clusters that stand near the ground and are not larger
than 7 m by 3 m have a colour, because walls and hedges are also clusters. The detector does not know the type of an object.*

### A map from the scans alone

![A map of cubes grows along a street while an orange line shows the path of the car. New cubes are yellow and then turn blue](docs/images/map.webp)

*The odometry follows 70 consecutive Boreas scans (sequence boreas-2021-09-02-11-42) for 94 m, without GNSS or an inertial sensor.
New cubes are yellow. A script makes the cubes of 0.5 m from the filtered points and the poses. It shows a cube after two scans
have a point in it. The map in the library holds one Gaussian distribution for each voxel of 1 m.*

### One map from sun, snow and rain

![A street with an orange, a blue and a pink path on it. Trees, poles, a bridge over the road and high buildings are dark blue](docs/images/map_view.webp)

*Three Boreas drives on the same road, in sun (orange), snow (blue) and rain (pink). The mapper gets no start position. It finds that
the drives share places and puts them into one map. The black lines are the loops. A point appears if at least four keyframes saw
it, and the colour shows its height above the path. The picture is a view of the HTML file that `tools/view_map.py` makes.*

### From points to voxels

![A LiDAR scan of a street changes from thin lines of points to solid blue cubes, and back](docs/images/scan_to_voxels.webp)

*One Boreas scan. The points and the voxels
are the output of the demo program. The picture shows the part of the scene within 42 m of the sensor. Each cube is one occupied voxel. The colour shows the height, from light (low) to dark (high).*

### A drive, scan by scan

![A car drives down a street with trees. Each LiDAR scan shows as blue cubes that move toward and past the camera](docs/images/drive.webp)

*70 consecutive Boreas scans (sequence boreas-2021-09-02-11-42), at the 10 Hz of the sensor, voxels of
0.4 m. The demo program filters each scan alone and builds no map. The
camera keeps its position relative to the sensor, so the street moves past. The voxel grid also moves with
the sensor, so the cubes change from scan to scan. The first and last frames show the points, and the last
0.4 s fades into the first frame.*

### The same place in a snowfall

![Two views of one street. In summer the road is open. In the snowfall, many cubes from the air fill the view](docs/images/seasons.webp)

*One scan from summer (boreas-2021-09-02-11-42) and one from a snowfall (boreas-2021-01-26-11-22), with
the same camera. I selected the two scans with the poses of the dataset: the sensor positions differ by
0.75 m. In the winter sequence, the camera of the car shows snow that falls. Many returns in the right view
come from the air near the car, and the voxel filter keeps them. It decreases the number of points and does
not remove noise.*

![Block diagram: after the upload, one branch goes from deskew to the pose, and one branch goes from the voxel filter to the object boxes](docs/images/pipeline.svg)

*The two branches are the classes `Odometry` and `ObjectDetector`. You can use each one alone. The detector does not deskew the scan.*

## What the detector does

1. **Voxel filter.** One centroid for each occupied voxel of 0.1 m.
2. **Ground.** 512 random planes get a score: the points near the plane minus the points below it. Real surfaces are seldom
   below the road, so this score rejects a plane through a hedge or a roof. Least squares then improves the best plane.
   A road is not a plane, so each of 112 patches (7 rings, 16 sectors) then gets its own small plane.
3. **Clusters.** A hash grid gives the neighbours within 0.5 m. A graph holds each pair, and connected components join the points.
4. **Boxes.** Each cluster gets an upright box. The box tries 32 directions and takes the one with the most points near its border.

All four stages have these properties:

- **The same bits on each run, on the CPU and on the GPU.** The sums are integers and the random numbers depend only on their
  index. I compared both backends on 192 real scans: all planes, labels and boxes are identical.
- **No allocation in the frame loop, and no silent loss.** If a frame needs more memory than the limits, `run` returns `kCapacity`
  with the necessary number and no output.
- **Bad points are rejected and counted.** This applies to NaN, to infinity and to points out of the range.

## What the odometry does

1. **Deskew.** The sensor moves while it turns. Each point goes to the reference time of its scan, with the motion between the last two scans.
2. **Normals.** Each filtered point gets a normal from its neighbours within 1 m.
3. **Registration.** Voxelized GICP moves the scan to the map. Each voxel of the map is a Gaussian distribution, and points with a
   large error get a small weight. A point in an empty voxel looks in up to three adjacent voxels, the nearest border first.
4. **Map.** The scan goes into the map, and voxels farther than 150 m from the sensor go away.
5. **Recovery.** If the scan does not fit the map, a second search uses 4 m voxels and the last good scan. The first motion of a
   drive always gets this search, and the pose with the lower error wins.

The odometry has the same three properties as the detector. I compared the CPU and the GPU on the 70 scans, and each pose is identical.

## What the mapper does

1. **Keyframes.** After each 5 m, the filtered scan becomes a keyframe.
2. **Place search.** A polar grid with the largest height in each cell describes the keyframe. The mapper compares it with earlier
   keyframes, for all directions of the sensor. It uses no position for this search.
3. **Registration.** Voxelized GICP aligns the keyframe with a local map around each candidate. A large error rejects the candidate.
4. **Agreement.** A loop needs a second loop from another keyframe that agrees with it within 1 m and 2 degrees.
5. **Pose graph.** A sparse solver moves all keyframes. A loop that does not fit the others loses its weight.

The mapper runs on the CPU, and its registration runs on the GPU. A new drive starts at an unknown position. The first loops
connect it to the map.

```bash
build/release/demo/slam --out out sun/*.bin --drive snow/*.bin --drive rain/*.bin
python3 tools/view_map.py out map.html    # one file that opens in a browser, without a server or a network
```

`slam` also writes `map.ply`, the pose of each scan before and after the loops, and each loop that it checked.

## The voxel filter

- One centroid and one point count for each occupied voxel, in ascending key order.
- **The same bits on each run.** Each point adds its offset in the voxel as an integer, so the order of
  the threads and of the input points has no effect. The CPU reference gives the same bits as the GPU.
  The centroid differs from the true mean by at most leaf / 2^25 plus the rounding to `float`.
- **A bad point never moves into a wrong voxel.** Very near the range limit, the rounding of `float` can put a point in the next
  voxel: at 104 km with a leaf of 0.1 m, a point can be 0.031 leaf outside of its voxel.

Positions are metres in the sensor frame. The key has `axis_bits` bits for each axis, at most 21, and the
range is ±2^(axis_bits − 1) × leaf. With a leaf of 0.1 m, 13 bits give ±409.6 m and 5 sort passes; 21 bits
give ±104.9 km and 8 passes. The filter does not average the intensity.

![The same 12 m by 12 m area from above: raw scan, and voxels of 0.1 m, 0.25 m and 0.5 m](docs/images/leaf_sizes.png)

*A small part of the same scan from above, with the number of points or voxels in the full scan. A leaf of
0.1 m keeps the thin structures. At 0.5 m, only the large surfaces stay clear.*

## Build and run

The build needs CMake 3.25, Ninja, a C++20 compiler and the CUDA toolkit. The tests also need Catch2 3.
I tested CUDA 13.5 with GCC 16.2.

```bash
cmake --preset release
cmake --build --preset release -j4
ctest --preset release
build/release/demo/demo                      # a synthetic street scan, no download
```

To use real data, download 20 scans (103 MB) to `~/.cache/lidar-scans/boreas`:

```bash
tools/fetch_boreas.sh
build/release/demo/demo --scan <file.bin> --leaf 0.2 --out /tmp/scan   # writes two PLY files
build/release/demo/detect <file.bin> ...                               # one JSON line for each scan
build/release/demo/odometry <file.bin> <file.bin> ...                  # consecutive scans, one pose for each
```

### ROS 2

The package [`ros/voxelrake_ros`](ros/README.md) has a node for the odometry, the objects and the map. A computer without ROS can build and
test it in a container:

```bash
ros/container.sh build
```

### Python

The Python module needs [nanobind](https://github.com/wjakob/nanobind) and NumPy. The input is a `float32` array of shape (n, 4). An
array on the GPU from a library with DLPack, for example PyTorch or CuPy, is used in place, without a copy.

```bash
cmake --preset release -DVR_PYTHON=ON && cmake --build --preset release -j4
PYTHONPATH=build/release/python python3 demo/python_example.py <file.bin> <file.bin> ...
```

```python
import voxelrake

objects = voxelrake.ObjectDetector().run(points)          # boxes, labels, points above the ground
odometry = voxelrake.Odometry()
motion = odometry.run(points, time, times)                # pose (4, 4) from the sensor to the map
```

To make the map, the drive and the snowfall animations again, download 72 more scans (384 MB). The script needs
the Python packages in `tools/requirements.txt`.

```bash
tools/fetch_boreas.sh "" tools/boreas_scenes.txt
python3 tools/map_scene.py
python3 tools/scenes.py drive
python3 tools/scenes.py seasons
```

Use `--preset host` for the CPU reference without CUDA, and `--preset no-cub` for a build without CUB.

```cpp
#include <vector>

#include "voxelrake/object_detector.hpp"

using namespace voxelrake;

std::vector<ObjectBox> find_objects(const std::vector<Point4>& scan) {
    const auto n = static_cast<std::uint32_t>(scan.size());
    const Stream stream;
    const DeviceBuffer<Point4> points(n);       // allocate one time, before the frame loop
    ObjectDetector detector({.max_points = n, .max_voxels = n,
                             .max_pairs = 10'000'000, .max_clusters = 20'000});

    cudaMemcpyAsync(points.data(), scan.data(), n * sizeof(Point4), cudaMemcpyHostToDevice,
                    stream.get());
    DetectionStats stats;
    const Status status = detector.run(points.span(), DetectorConfig{}, stream.get(), stats);
    if (!status.ok()) {
        return {};                              // for kCapacity, status.required has the count
    }
    return {detector.boxes().begin(), detector.boxes().end()};
}
```

To use the library in another CMake project, call `add_subdirectory`, or install it and call `find_package(voxelrake)`. Then link
the target `voxelrake::voxelrake`. The tests and the programs are not built with `add_subdirectory`. The target
`voxelrake::voxelrake_host` is the CPU reference without CUDA.

## Results

All results are from one laptop: RTX 5070 Laptop GPU, Core Ultra 9 285H, driver 620.85.02, CUDA 13.5, AC
power, "balanced" profile. Other programs ran at the same time: the load average was 1.5 to 10, and 16 to 32 for the detector. Each case ran
in 5 separate processes in random order. The raw data is in [docs/results](docs/results).

The baselines are [CUB](https://github.com/NVIDIA/cccl), the primitives library from NVIDIA, and one CPU
thread. The CUB filter is the native filter with the CUB sort and scan. The CPU filter uses a radix sort. A CPU
library with many threads would be faster than this baseline.

### Object detector

![Time of each stage on the GPU and on one CPU thread, and the labelled objects that were found, merged or split](docs/images/detector.svg)

*(a) One Boreas scan of 215,337 points. The bars are medians of 5 process medians. The last pair starts with the scan in host memory
and ends with the boxes in host memory. (b) Found: one cluster has a point IoU above 0.5 with the labelled box. Merged: the
cluster also contains other things. Split: no cluster has half of the object. The rest is neither. The numbers above the bars are the labelled objects with 10 or more voxels.*

| Full detector, wall time [ms] | Tight loop p50 | 10 Hz p50 | p99 |
|---|---|---|---|
| Native, with transfers | 1.6† | 2.1† | to be measured |
| CPU, 1 thread | 97† | 108† | to be measured |

† Preliminary, and also the bars in panel (a). Other programs used the GPU and the CPU during this study: the medians of the 5 GPU
processes at 10 Hz go from 1.7 to 29 ms. These times will be measured again on a quiet machine.
They are for the ground with one plane. The time of the patches is not measured yet.

**Accuracy.** Boreas has labelled boxes for one dry day. I selected the settings on 14 scans and scored 86 other scans of the same
drive one time with each ground model. The labels cover 2,918 objects, and the detector found 85 % of them: 92 % of the cars, 92 % of the cyclists and 77 % of the
pedestrians. Poles, trees and walls have no label, so I cannot give the number of false objects.

**Where it fails:**

- **People who walk together become one object.** 23 % of the pedestrians merged with a neighbour. A radius of 0.3 m is not a
  solution: on the 14 design scans it found 85 % of the objects, and 0.5 m found 87 %.
- **The ground can have steps.** Each patch has its own plane, and two patches do not always agree at their border. In a patch with few
  road points, a hedge or a footpath can become the ground.
- **The direction of a box is approximate.** For the cars that were found, the median error is 6.3° and the 90th percentile is 27°. The
  sensor often sees only one side of a car.
- **There are no labels for rain and snow.** I tested both without labels, see "Sun, snow and rain".

| Cars with a ground error above 0.3 m, 86 scans | 0 to 20 m | 20 to 40 m | 40 to 60 m | 60 to 80 m |
|---|---|---|---|---|
| One plane | 10 % | 11 % | 31 % | 40 % |
| Patches (default) | 8 % | 7 % | 10 % | 12 % |

The ground error is the distance between the ground and the bottom of the labelled box. With one plane, the detector found 83 % of the
objects. I selected the settings of the patches on the same 14 scans, and they come from the same drive as the 86 others.

The clusters are identical to the connected components of SciPy on 100 scans. I did not compare them with PCL.

### Odometry

![Position error against distance, with and without deskew, and the difference between two registration libraries](docs/images/odometry.svg)

*(a) Distance to the reference position after each scan. (b) Motion between two consecutive scans, for 69 pairs. The reference is the
GNSS and inertial solution of the dataset.*

| 70 scans, 94 m | Mean error over 50 m | Error at the end |
|---|---|---|
| With deskew | 0.19 %, 0.25° for each 100 m | 0.20 m |
| Without deskew | 2.99 %, 0.72° for each 100 m | 2.75 m |

| Odometry with transfers, wall time [ms] | p50 | max |
|---|---|---|
| Native | to be measured | to be measured |
| CPU, 1 thread | to be measured | to be measured |

- **The registration agrees with [small_gicp](https://github.com/koide3/small_gicp).** Both libraries got the same points, voxel sizes and first
  guess. The median difference between them is 6 mm and the maximum is 16 mm. Without deskew, each one is approximately
  40 mm from the reference.
- **The 70 scans are a short test** on one dry street at approximately 50 km/h. The next section has longer drives.
- **A fast start has a limit.** The first guess for the second scan is "no motion". With each fourth scan, the start step is 5.7 m, and
  the odometry follows all 18 scans. With each fifth scan, it is 7.1 m, and the odometry loses 13 of 14 scans.
- **A wrong pose can look good.** In a synthetic street, a start step of 3 m gives a wrong pose that counts as tracked. The street
  has equal walls and few objects, so two positions look almost the same.
- **A new map breaks the path.** After three lost scans, the odometry starts a new map at its prediction. The result then has
  `restarted = true`, and the motion during the loss is not known.
- **The odometry has no loop closure**, so its error grows with the distance. See the mapper below.

### Sun, snow and rain

![Position error of three drives, and the share of scans with a wrong ground height along the road](docs/images/weather.svg)

*2,000 consecutive Boreas scans in each condition, on the same road: boreas-2021-09-02-11-42 (sun), boreas-2021-01-26-11-22 (snow) and
boreas-2021-04-29-15-55 (rain). (b) shows the share for each 100 m of the road.*

| | Sun | Snow | Rain |
|---|---|---|---|
| Distance | 1.82 km | 1.77 km | 1.75 km |
| Scans that the odometry lost | 0 | 0 | 0 |
| Mean odometry error over 100 to 800 m | 0.47 % | 0.28 % | 0.34 % |
| Position error at the end | 20 m | 17 m | 17 m |
| Places with a wrong ground height | 3.5 % | 4.2 % | 5.6 % |
| The same, with one plane | 5.9 % | 7.8 % | 9.2 % |
| Clusters that appear again in the next scan | 65 % | 60 % | 62 % |
| The same, with one plane | 58 % | 50 % | 52 % |
| Lost scans with only each fifth scan | 3 of 400 | 9 of 400 | 0 of 400 |

- **The odometry works in all three drives.** In the dry drive, 18 of the 20 m at the end are vertical. In snow and rain, the horizontal
  part is also 10 m. This is one drive for each condition, so the table does not show that snow is better than sun. The error uses the distances of the KITTI benchmark, but the data is not KITTI.
- **The place has more effect on the ground than the weather.** A height is wrong if it differs by more than 0.3 m from the median height of the
  sensor on the dry drive. The worst part, near 1.6 km, is bad in all three drives.
- **With each fifth scan, 0.5 s apart, the odometry loses some scans in sun and snow.** It then starts a new map, and the path has a step.
- **The clusters are less stable in snow and rain.** Trees and hedges split in a new way in each scan, also on the dry drive. Without labels, I
  cannot say how many of the other clusters are snow, spray or real objects.
- **Limits.** The rain is light: drops on the camera and a wet road. The table gives each 10 m of the road the same weight, because a car that waits for
  30 s sees one place 300 times.

### Loops between drives

![Walls, trees and cars from above in three colours. Before the loops, the blue objects are 4 m from the green and orange ones. After, all three are at the same place](docs/images/loops.png)

*One street from three drives, 1.6 km after the start. Before: the odometry of each drive, with its first scan on the reference pose.
After: the map of the mapper, which gets no reference pose. The blue points over the road are falling snow.*

I compared the map with the GNSS and inertial reference of Boreas. The table shows how far apart the map puts two drives at the same place.

| Drives, 2,000 scans each | Loops used | Wrong loops | Before, median [m] | max | After, median [m] | max |
|---|---:|---:|---:|---:|---:|---:|
| Sun and snow | 116 | 0 | 2.44 | 11.11 | 0.12 | 0.37 |
| Sun and rain | 475 | 0 | 1.69 | 5.56 | 0.04 | 0.23 |
| Snow and rain | 292 | 0 | 2.65 | 6.25 | 0.08 | 0.22 |

- **The limits come from sun and snow only.** The rain drive had no part in them. A loop is wrong if its error is more than 1 m or 3 degrees.
- **The margin is small.** The mapper accepts an error value of up to 0.24. In sun and snow, the smallest value of a wrong place was 0.25.
  Of the 2,719 candidates in a run with all three drives, 1,472 were more than 20 m from the correct place, and it accepted none.
- **Many loops stay unfound.** In sun and snow, 91 of 324 keyframes near an earlier place got a loop.
- **The error against the reference stays.** At the end of 1.8 km it is still 18 to 19 m, and 13 to 14 m of this is
  vertical. The drives have a similar drift, and a loop between them cannot show it.
- **No real drive here returns to its own path.** That test is only synthetic: 1.4 laps of a small town, where the largest error
  decreases from 7.8 to 1.2 m.
- **Different towns can look the same.** Four synthetic towns with the same roads stay separate, but only because of the limit for the
  place search. Without this limit, the registration accepts some of these pairs.

### Native kernels against CUB

![Time against input size for scan, sum, compaction and two sorts; the native and CUB curves are close](docs/images/scaling.svg)

*Wall time with the wait for the GPU. The points are the median of 5 process medians, and the bars show the
lowest and the highest process. The sort times contain one copy of the keys. Panel (f): above 1, CUB is faster.*

- At the size of one scan, the native sorts are within 10 % of CUB: 70 against 64 µs for 32-bit keys, and 114
  against 123 µs for 64-bit keys. The native scan takes 25 µs and the CUB scan takes 20 µs.
- **CUB wins at large sizes.** At one million elements, its sorts are 1.3 to 1.4 times faster and its scan is 1.7
  times faster. At four million, its scan is 2.8 times faster. It also wins for sorts of 1,000 elements, and for
  32-bit keys at 4,000 elements (30 against 56 µs).
- **The CPU wins for small inputs.** One thread is faster than the GPU for scan and compaction below
  approximately 65,000 elements, and for a sort of 1,000 elements.

### Latency at the sensor rate

A benchmark usually runs in a tight loop. A robot gets one scan each 100 ms, and the GPU is idle in between.

![Fraction of frames slower than a given latency, in a tight loop and at 10 Hz](docs/images/latency.svg)

*Voxel filter, one Boreas scan of 215,337 points to 122,863 voxels of 0.1 m, input and output in GPU memory.
Panel (a) has 3,000 frames for each curve. Panel (b) has 1,500, and each one starts after a random delay of 0 to 20 ms.*

| Voxel filter, wall time [ms] | Tight loop p50 | p99 | max | 10 Hz p50 | p99 | max | Frames above 1 ms at 10 Hz |
|---|---|---|---|---|---|---|---|
| Native | 0.20 | 0.22 | 0.81 | 0.43 | 3.43 | 3.81 | 12 % (9 to 17) |
| CUB sort and scan | 0.19 | 0.25 | 0.97 | 0.43 | 3.57 | 3.83 | 15 % (11 to 17) |
| CPU, 1 thread | 7.7 | 8.7 | 9.2 | 21.4 | 27.0 | 29.0 | all |
| Native, with transfers | 0.45 | 0.59 | 0.92 | 0.87 | 4.05 | 4.44 | 18 % (15 to 23) |
| CUB, with transfers | 0.44 | 0.60 | 0.92 | 0.86 | 3.84 | 4.39 | 12 % (3 to 19) |

The last column has the range of the 5 processes. At 10 Hz, the frames form two groups: most are fast, and some wait for a stall of
the GPU. The size of the slow group changes from process to process, so these data show no difference between native and CUB there.
With transfers, a frame starts and ends in pinned host memory.

### Why is the tail at 10 Hz 16 times longer?

![Stalls on a 20 ms grid, stall probability against the pause, and the effect of eight conditions](docs/images/stalls.svg)

*(a) Each line is one stall of a very small kernel. The data is from one process of 40 s. (b) The fraction of the runs
with a stall longer than 0.8 ms. The bars show one standard error. (c) The voxel filter at 10 Hz, 1,500 frames for each condition.*

The median and the tail have different causes, and I tested one condition at a time.

**The tail comes from stalls of the GPU.** Sometimes the GPU does not answer for up to 4 ms. The
stalls end on a 20 ms grid: 81 to 99 % of them are within 0.5 ms of one phase, in each process with more than 20 stalls.

- *The GPU must be idle first.* In 1.8 million runs with pauses below 0.2 ms, there was no stall. After a pause of 4 ms or
  more, approximately 10 % of the runs had one.
- *A small kernel each 1 ms removes most of the tail.* 7 of 1,500 frames took longer than 1 ms, against 164 in the baseline.
  With a host that also does not sleep, no frame of 1,500 did, and the p50 went back to 0.19 ms.
- *The host is not the cause.* The tail stays with a blocking wait, with a host that does not sleep, and with all CPUs busy.
- *No change of the performance state was seen.* The driver reported the same state (P4) and the same memory clock before and
  after each of 122 slow frames. A change during a frame would not be visible.
- *The stalls come and go.* In some processes of 30 s, almost no frame was slow.

**A fixed period can hide the tail.** With exactly 100 ms between frames, the phase to the 20 ms grid stays constant.
In five processes, 0, 0, 95, 96 and 0 % of the frames took longer than 1 ms. For this reason, the benchmark adds a random delay of 0 to
20 ms to each frame.

**The p50 is 2.2 times longer, mostly because the GPU was idle.** The small kernel alone decreases it from 0.43 to 0.26 ms.
A host that does not sleep, alone, decreases it to 0.39 ms. Both together give the time of the tight loop. I did not find which part of the GPU becomes slow.

**Not known:** what the GPU or its driver does each 20 ms. A desktop compositor and a browser had the GPU open during all
tests, so I cannot exclude them. The small kernel is a workaround, and I did not measure its power.

## Tests

```bash
ctest --preset release            # all: host and GPU
ctest --preset release -L host    # no GPU necessary
```

Each stage has an oracle that shares no code with it. The primitives are compared with the C++ standard library. The voxel
filter is compared with a `std::map` of voxels that has its own arithmetic, and the clusters with a search over all pairs of points. The ground
and the boxes are compared with synthetic planes and cars of known position, and the odometry with a synthetic street and a known path. A second group of tests compares bits: GPU
against CPU, and native against CUB. These pairs share the arithmetic of one header, so they find errors in the parallel code only. The sizes include 0, 1 and the values around each block limit. The inputs include equal,
sorted and reversed keys, points on voxel borders, negative coordinates, NaN and infinity. The scan and the sort
run 1,000 times each, the ground and the clusters also 1,000 times, and the filter 500 times, to find races.

CI compiles the kernels but cannot run them, because it has no GPU. The GPU tests ran only on the laptop above.

## Related work

Mature projects do more than this library does now:

- [cupoch](https://github.com/neka-nat/cupoch): voxel filter, neighbour search, registration and clusters on the GPU, with Python.
- [FAR-LIO](https://github.com/TUMFTM/FAR-LIO): a complete LiDAR-inertial odometry in CUDA.
- [small_gicp](https://github.com/koide3/small_gicp): fast registration on the CPU, with a parallel voxel filter. I compared only the accuracy with it.
- [gtsam_points](https://github.com/koide3/gtsam_points) and [GLIM](https://github.com/koide3/glim): VGICP factors on the GPU, and SLAM.
- [sycl_points](https://github.com/fateshelled/sycl_points): filters and registration in SYCL.
- [cuPCL](https://github.com/NVIDIA-AI-IOT/cuPCL) and [Open3D](https://github.com/isl-org/Open3D): wider toolkits with GPU parts.

I did not measure the others. This library has a smaller goal: readable kernels, exact repeatability, and
latency percentiles at the sensor rate.

## Credits

- Scan and compaction: D. Merrill and M. Garland, [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back).
- Sort: A. Adinets and D. Merrill, [Onesweep](https://arxiv.org/abs/2206.01784).
- Ground: M. Fischler and R. Bolles, Random Sample Consensus, 1981. The score with the points below the plane is my change. The idea of rings and sectors is from H. Lim, M. Oh and H. Myung, [Patchwork](https://arxiv.org/abs/2108.05560), RA-L 2021. I did not compare with their program.
- Grid: S. Green, [Particle Simulation using CUDA](https://developer.download.nvidia.com/assets/cuda/files/particles.pdf).
- Components: J. Jaiganesh and M. Burtscher, [ECL-CC](https://userweb.cs.txstate.edu/~burtscher/research/ECL-CC/), HPDC 2018.
- Boxes: X. Zhang et al., Efficient L-Shape Fitting for Vehicle Detection Using Laser Scanners, IV 2017. I count points near the border, a simpler form of their closeness score.
- Registration: A. Segal et al., Generalized-ICP, RSS 2009, and K. Koide et al., Voxelized GICP for Fast and Accurate 3D Point Cloud
  Registration, ICRA 2021. The weights use the kernel of S. Geman and D. McClure, 1987.
- Loops: G. Kim and A. Kim, Scan Context, IROS 2018 (place search); J. Mangelson et al., Pairwise Consistent Measurement Set Maximization, ICRA 2018 (agreement); P. Agarwal et al., Dynamic Covariance Scaling, ICRA 2013, and H. Yang et al., Graduated Non-Convexity, RA-L 2020 (weights in the pose graph).
- Shade of the viewer: C. Boucheny, eye-dome lighting, 2009.
- Block-level scans and reductions: D. Kirk, W. Hwu and I. El Hajj, *Programming Massively Parallel Processors*.
- Data: K. Burnett et al., [Boreas: A Multi-Season Autonomous Driving Dataset](https://arxiv.org/abs/2203.10168), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The poses in the odometry figure and all scans come from this dataset. The animations and the figure of the leaf sizes show changed versions of the scans: cut to a part of the scene, filtered to voxels, coloured by height and drawn from a new view.

The kernels are written from the papers and contain no code from these sources.

## Licence

Copyright 2026 Chris McGale.

voxelrake is available under the [Apache License, Version 2.0](LICENSE).
