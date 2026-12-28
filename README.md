# voxelrake

A LiDAR on a robot gives approximately 200,000 points ten times each second. A smaller set of
points that keeps the shape of the scene makes each later step faster. This CUDA and C++20 library will find the objects and the motion from one scan. The first
milestone is complete: a voxel filter with its own scan, reduction, compaction and radix sort kernels.

![A LiDAR scan of a street changes from thin lines of points to solid blue cubes, and back](docs/images/scan_to_voxels.webp)

*One scan of the [Boreas](https://registry.opendata.aws/boreas/) dataset. The points and the voxels
are the output of the demo program. The picture shows the part of the scene within 42 m of the sensor. Each cube is one occupied voxel. The colour shows the height, from light (low) to dark (high).*

### A drive, scan by scan

![A car drives down a street with trees. Each LiDAR scan shows as blue cubes that move toward and past the camera](docs/images/drive.webp)

*70 consecutive Boreas scans (sequence boreas-2021-09-02-11-42), at the 10 Hz of the sensor, voxels of
0.4 m. The demo program filters each scan alone, and it builds no map: the library has no odometry. The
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

![Block diagram: upload and voxel filter are complete; deskew, motion and objects are planned](docs/images/pipeline.svg)

*Solid grey boxes exist now. Dashed boxes are planned: the library does not find objects or motion yet.*

## What the voxel filter gives

- One centroid and one point count for each occupied voxel, in ascending key order.
- **The same bits on each run.** Each point adds its offset in the voxel as an integer, so the order of
  the threads and of the input points has no effect. The CPU reference gives the same bits as the GPU.
  The centroid differs from the true mean by at most leaf / 2^25 plus the rounding to `float`.
- **Bad points are rejected and counted, never moved into a wrong voxel.** This applies to NaN, to
  infinity and to points out of the range.
- **No allocation in the frame loop.** The constructor allocates for a given number of points and voxels.
  If a frame needs more, `run` returns `kCapacity` with the necessary number.

Positions are metres in the sensor frame. The key has `axis_bits` bits for each axis, at most 21, and the
range is ±2^(axis_bits − 1) × leaf. With a leaf of 0.1 m, 13 bits give ±409.6 m and 5 sort passes; 21 bits
give ±104.8 km and 8 passes. The filter does not average the intensity.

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

To use real data, download 20 scans (99 MB) to `~/.cache/lidar-scans/boreas`:

```bash
tools/fetch_boreas.sh
build/release/demo/demo --scan <file.bin> --leaf 0.2 --out /tmp/scan   # writes two PLY files
```

To make the drive and the snowfall animations again, download 72 more scans (385 MB). The script needs
the Python packages in `tools/requirements.txt`.

```bash
tools/fetch_boreas.sh "" tools/boreas_scenes.txt
python3 tools/scenes.py drive
python3 tools/scenes.py seasons
```

Use `--preset host` for the CPU reference without CUDA, and `--preset no-cub` for a build without CUB.

```cpp
#include <vector>

#include "voxelrake/voxel_filter.hpp"

using namespace voxelrake;

bool filter_scan(const std::vector<Point4>& scan) {
    const auto n = static_cast<std::uint32_t>(scan.size());
    const Stream stream;
    const DeviceBuffer<Point4> points(n);       // allocate one time, before the frame loop
    VoxelFilter filter({.max_points = n, .max_voxels = n});

    cudaMemcpyAsync(points.data(), scan.data(), n * sizeof(Point4), cudaMemcpyHostToDevice,
                    stream.get());
    VoxelStats stats{};
    const Status status = filter.run(points.span(), {.leaf = 0.1F, .axis_bits = 13},
                                     stream.get(), stats);
    return status.ok();   // filter.centroids(), filter.counts() and filter.keys() are on the device
}
```

## Results

All results are from one laptop: RTX 5070 Laptop GPU, Core Ultra 9 285H, driver 620.85.02, CUDA 13.5, AC
power, "balanced" profile. Other programs ran at the same time, with a load average of 1.5 to 10. Each case ran
in 5 separate processes in random order. The raw data is in [docs/results](docs/results).

The baselines are [CUB](https://github.com/NVIDIA/cccl), the primitives library from NVIDIA, and one CPU
thread. The CUB filter is the native filter with the CUB sort and scan. The CPU filter uses a radix sort. A CPU
library with many threads would be faster than this baseline.

### Native kernels against CUB

![Time against input size for scan, sum, compaction and two sorts; the native and CUB curves are close](docs/images/scaling.svg)

*Wall time with the wait for the GPU. The points are the median of 5 process medians, and the bars show the
lowest and the highest process. The sort times contain one copy of the keys. Panel (f): above 1, CUB is faster.*

- At the size of one scan, the native sorts are within 10 % of CUB: 70 against 64 µs for 32-bit keys, and 114
  against 123 µs for 64-bit keys. The native scan takes 25 µs and the CUB scan takes 20 µs.
- **CUB wins at large sizes.** At one million elements, its sorts are 1.3 to 1.4 times faster and its scan is 1.7
  times faster. At four million, its scan is 2.8 times faster. It also wins for sorts of 1,000 elements.
- **The CPU wins for small inputs.** One thread is faster than the GPU for scan and compaction below
  approximately 65,000 elements, and for a sort of 1,000 elements.

### Latency at the sensor rate

A benchmark usually runs in a tight loop. A robot gets one scan each 100 ms, and the GPU is idle in between.

![Fraction of frames slower than a given latency, in a tight loop and at 10 Hz](docs/images/latency.svg)

*Voxel filter, one Boreas scan of 215,337 points to 122,863 voxels of 0.1 m, input and output in GPU memory.
Panel (a) has 3,000 frames for each curve. Panel (b) has 1,500, and each one starts after a random delay of 0 to 20 ms.*

| Voxel filter, wall time [ms] | Tight loop p50 | p90 | p99 | max | 10 Hz p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| Native | 0.20 | 0.21 | 0.22 | 0.81 | 0.43 | 1.64 | 3.43 | 3.81 |
| CUB sort and scan | 0.19 | 0.20 | 0.25 | 0.97 | 0.43 | 1.90 | 3.57 | 3.83 |
| CPU, 1 thread | 7.7 | 8.0 | 8.7 | 9.2 | 21.4 | 25.5 | 27.0 | 29.0 |
| Native, with transfers | 0.45 | 0.51 | 0.59 | 0.92 | 0.87 | 2.26 | 4.05 | 4.44 |
| CUB, with transfers | 0.44 | 0.47 | 0.60 | 0.92 | 0.86 | 1.12 | 3.84 | 4.39 |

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

Each test compares with a result that does not come from the tested code. The primitives are compared with the C++
standard library, and with CUB if it is available. The voxel filter is compared with a `std::map` of voxels that has
its own arithmetic. The sizes include 0, 1 and the values around each block limit. The inputs include equal,
sorted and reversed keys, points on voxel borders, negative coordinates, NaN and infinity. The scan and the sort
run 1,000 times each, and the filter 500 times, to find races.

CI compiles the kernels but cannot run them, because it has no GPU. The GPU tests ran only on the laptop above.

## Related work

Mature projects do more than this library does now:

- [cupoch](https://github.com/neka-nat/cupoch): voxel filter, neighbour search, registration and clusters on the GPU, with Python.
- [FAR-LIO](https://github.com/TUMFTM/FAR-LIO): a complete LiDAR-inertial odometry in CUDA.
- [small_gicp](https://github.com/koide3/small_gicp): fast registration on the CPU, with a parallel voxel filter.
- [gtsam_points](https://github.com/koide3/gtsam_points) and [GLIM](https://github.com/koide3/glim): VGICP factors on the GPU, and SLAM.
- [sycl_points](https://github.com/fateshelled/sycl_points): filters and registration in SYCL.
- [cuPCL](https://github.com/NVIDIA-AI-IOT/cuPCL) and [Open3D](https://github.com/isl-org/Open3D): wider toolkits with GPU parts.

I did not measure them. This library has a smaller goal: open kernels without ROS, exact repeatability, and
latency percentiles at the sensor rate.

## Credits

- Scan and compaction: D. Merrill and M. Garland, [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back).
- Sort: A. Adinets and D. Merrill, [Onesweep](https://arxiv.org/abs/2206.01784).
- Block-level scans and reductions: D. Kirk, W. Hwu and I. El Hajj, *Programming Massively Parallel Processors*.
- Data: K. Burnett et al., [Boreas: A Multi-Season Autonomous Driving Dataset](https://arxiv.org/abs/2203.10168), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The animations and the figure of the leaf sizes show changed versions of the scans: cut to a part of the scene, filtered to voxels, coloured by height and drawn from a new view.

The kernels are written from the papers and contain no code from these sources.
