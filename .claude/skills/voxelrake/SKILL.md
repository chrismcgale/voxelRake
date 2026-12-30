---
name: voxelrake
description: Build, test, measure and change this CUDA/C++20 LiDAR library. Use it for work on the voxel filter, the ground, the clusters, the boxes, the registration, the odometry, the kernels, the benchmark, the figures, or the 10 Hz latency.
---

# voxelrake runbook

## Run

```bash
cmake --preset release && cmake --build --preset release -j4
ctest --preset release                       # host and GPU tests
ctest --preset release -L host               # host tests only
build/release/demo/demo                      # synthetic scan
scans=$(tools/fetch_boreas.sh)               # 20 real scans, 103 MB, outside of the repo
build/release/demo/demo --scan "$(ls "$scans"/*.bin | head -1)" --out /tmp/scan
python3 tools/measure.py scaling             # also: latency, tail, stalls, detector, odometry
tools/run_odometry.sh lidar_poses.csv        # accuracy of the odometry, docs/results/odometry.jsonl
python3 tools/map_scene.py                   # animation of the map, 4 minutes
python3 tools/figures.py --scan <file.bin>
python3 tools/animate.py <file.bin>
tools/fetch_boreas.sh "" tools/boreas_scenes.txt    # 72 scans, 384 MB
python3 tools/scenes.py drive                # also: seasons
build/release/demo/detect <file.bin> ...     # objects, one JSON line for each scan
tools/score_objects.py                       # read its first lines: score against the labels
tools/objects.py <file.bin>                  # animation of the objects, 3 minutes
build/release/demo/slam --out out/ a/*.bin --drive b/*.bin    # map with loops
tools/view_map.py out/ map.html              # viewer; map.html?picture#yaw,pitch,distance,x,y,z
tools/score_loops.py out/ poses_a.csv poses_b.csv    # loops and drift against the reference
tools/weather.py run drives.txt out/         # complete drives without labels, then: report out/
```

Other presets: `host` (no CUDA), `host-sanitize`, `no-cub`, `all-archs` (compile only, no GPU).

## Debug and common errors

- **`kCapacity`**: a buffer or a workspace is too small. `required` gives the necessary count.
- **Many points in `out_of_range`**: increase `axis_bits` or `leaf`. The range is 2^(axis_bits - 1) * leaf.
- **A kernel does not end**: a look-back waits for a state that no block writes. Make sure that the
  states and the tile counter are zero before the launch, and that no block returns early.
- **Results change between runs**: look for a store that splits the flag and the value of a state,
  or for a float sum. All sums must be integers.
- **Benchmark numbers change between processes at 10 Hz**: use `--jitter-ms 20`. See Gotchas.
- **`--preset release` fails at configure**: `native` needs a GPU. Use `all-archs`.

- **`TMPDIR` is full during a build**: `nvcc` writes large files to it. Set it to a directory on the disk.

## Architecture

- `include/voxelrake/voxel_key.hpp`: frame, range, key layout, fixed-point sums. Host and device
  compile the same functions.
- `src/cuda/scan_kernel.cuh`: the look-back scan with a functor as input. The voxel filter and the
  compaction use it.
- `src/cuda/radix_sort.cu`: one digit count, then one look-back pass for each 8-bit digit.
- `src/cuda/voxel_filter.cu`: keys, sort, voxel numbers, integer sums, centroids.
- `src/common/*_math.hpp`: float arithmetic of the ground, the clusters, the boxes and the
  registration. Host and device compile the same functions, without fused multiply-add.
- `src/cuda/neighbour_grid.cu`, `grid_lookup.cuh`: sorted grid and hash table for radius searches.
- `ground.cu`, `clusters.cu`, `boxes.cu`, `object_detector.cpp`: the stages of the detector.
- `registration.cu`, `odometry.cu`: normals, map of Gaussian voxels, Gauss-Newton sums, deskew. The
  host solves the 6 x 6 system and holds the motion model, so both backends use the same code there.
- `src/cpu/{place_finder,pose_graph,mapper}.cpp`: loops, on the host only. The mapper gets its
  registration as a function, so `cuda/device_aligner.cpp` can put it on the device.
- `src/common/odometry_flow.hpp`: the decisions of the odometry (search, loss, restart), one template
  for both backends.
- `src/cuda/work.cuh`: all launches, fills and copies. It returns the error of its own calls.
- `src/cub/`: the same operations through CUB. Only the tests and the benchmark use it.
- `src/cpu/`, `include/voxelrake/cpu_*.hpp`: the CPU reference.
- `io/`: Boreas reader and synthetic scan. `demo/`, `bench/`, `tools/`: programs and scripts.

Conventions: metres, sensor frame, constructors throw, frame functions return `Status` and do not
allocate. The name of the project is in the CMake project name, the namespace, the include directory
and this skill directory.

## Gotchas

- The scan of one tile depends on earlier tiles. A tile number must come from the atomic counter, not
  from `blockIdx`, because the hardware does not promise a start order.
- Rejected points have the key ~0. The sort uses one bit more than the cell needs (3b + 1), so that
  these points come last.
- Do not write `a * b + c` in the voxel arithmetic. `nvcc` fuses it, and the host compiler does not.
  The bits are then different.
- The sort swaps its spans when the number of passes is odd. Read the result from `keys`.
- At 10 Hz, the GPU sometimes does not answer for up to 4 ms. These stalls end on a 20 ms grid. A
  frame clock with an exact 100 ms period keeps one phase to this grid, so it always hits the stalls
  or never does.
- A percentile of 100 samples at p99 is almost the maximum. Use many frames.
- Do not launch with `<<<...>>>` and `cudaGetLastError`. The error can be an old one of the user, and
  the read clears it. Use `detail::Work`.
- `sin`, `cos` and `acos` have different bits on the host and on the device. Use only + - * / sqrt in
  shared arithmetic, or calculate on the host and upload.
- CI compiles the kernels but does not run them. Run the GPU tests locally before each commit.

## Changelog and decisions

Newest first.

- Added a ROS 2 node (`ros/`, `ros/container.sh build`). Traps: the container needs
  `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, and scans of 5 MB need `LARGE_DATA` and reliable delivery.
  300 real scans agree with `demo/odometry` within 1 mm, not in bits. The cause is not proved.
- Added the mapper: place finder, loops, pose graph (`mapper.hpp`, `place_finder.hpp`, `pose_graph.hpp`,
  `device_aligner.hpp`), the program `slam`, and an HTML viewer (`tools/view_map.py`). Three drives: no
  wrong loop, 0.22 to 0.37 m between two drives at worst, before 5.6 to 11.1 m.
- Each earlier drive has its own place search. With one search, the scans of the present drive took
  all candidates, and sun and snow had 24 correct candidates and not 180.
- The first cost of a robust edge was constant for each large error, so no loop moved the graph. The
  cost must be the integral of the weight. The limit of the weight now starts high and decreases.
- Two loops that agree joined two different synthetic towns. The limits then came from sun and snow
  (`score_loops.py --limits`). Rain was the test. Do not change the limits to make rain better.
- The patches on 6,000 weather scans: wrong ground height at 3.5, 4.2 and 5.6 % of the places (sun, snow,
  rain), with one plane 5.9, 7.8 and 9.2 %. The snow and rain drives had no part in the design. CPU and
  GPU are identical on 151 of these scans (detector) and 150 (odometry).
- Not added: a second clustering with a smaller radius for small clusters, to separate people who walk
  together. On the 14 design scans the best of 13 variants found 275 of 323 people, before 263, and it
  also split approximately 160 other clusters. The prototype was in Python, and no code stays.
- Drift of the odometry on 2,000 dry scans (1.8 km): 18 of the 20 m at the end are vertical. The length
  of the path is correct within 0.1 %. An inertial sensor or a loop closure would correct this.
- Added install and export targets (`find_package(voxelrake)`), with a test that uses the installed files.
- Added the Python module (nanobind, option `VR_PYTHON`). The GIL is free during a run, and each object
  has a mutex. `pyproject.toml` uses scikit-build-core, and `pip install .` was never run.
- The Python tests found an error of the registration: each point looked only in its own voxel, so a
  wall that moved across a border had no effect. In a synthetic scene the first step was wrong by
  0.44 m with `tracked = true`. Now a point in an empty voxel looks in up to three adjacent voxels.
  On 1,500 dry scans: 0.484 %, before 0.475 %. With each fifth of them: 3 of 300 lost, before 18.
  Option: `RegistrationConfig::use_adjacent`.
- The ground gets 112 patches (7 rings, 16 sectors) after the plane. Cars with a ground error above
  0.3 m at 60 to 80 m: 12 %, before 40 %. Objects found: 85.0 %, before 83.3 % (86 scans). A height
  grid with bilinear interpolation was worse on the 14 design scans. The time is not measured.
- Added a search with 4 m voxels and a new map after three lost scans. A loss is now visible: the
  misfit counts points without a voxel and points with a large error. A limit on the number of
  matches alone did not find wrong poses.
- Start step of 4.3 m: 0 of 24 scans lost, before 21. Each fourth scan failed until the search in adjacent voxels.
- The synthetic street had poles at equal distances of 8 m. A step of one half period had two
  solutions, so the poles are now at irregular distances.
- The odometry times of the night run of 2026-12-30 are for the version without this search.
- Weather benchmark: 2,000 scans each in sun, snow and rain on the same road. The odometry lost no scan. The
  ground plane fails at the same places in all three drives. Compare places, not scans: 147 of the 365
  bad rain scans were one stop of the car. `tools/weather_places.py` does this.
- Added the registration (VGICP) and the odometry. The settings are the first guess and were not tuned on the
  70 scans. A change of the leaf sizes there changes the error only a little.
- The first scan has no known motion and was distorted in the map: this gave an error of 0.13 m in a
  synthetic test. Now the second scan starts a new map after its deskew.
- An independent review found 10 points. Corrected: old CUDA errors of the user, partial output after
  `kCapacity`, overlapping buffers, use with `add_subdirectory`, GPU tests in the CI build, claims in the README.
- Added the detector: ground plane, clusters, boxes. The settings come from 14 labelled scans, and
  the score comes from 86 other scans. Do not select settings on the 86 scans.
- Decision: one ground plane. It is weak beyond 40 m, and zones are a later step.
- Decision: the ground score subtracts the points below the plane, because a hedge or a roof can have
  more points than the road.
- Added `tools/scenes.py` (drive and snowfall animations). It shares the renderer with `animate.py`.
  In the Boreas sensor frame, the direction of travel is 0.80 rad. Next steps to look at: ego-motion
  compensation (the library has no deskew), and a filter for isolated returns (snow).
- First milestone: native primitives, voxel filter, reader, tests, benchmark, study of the 10 Hz tail.
- Decision: native kernels are the default, and CUB is only a reference.
- Decision: integer fixed-point sums, not float sums. The result is the same for each run, each input
  order, and for the CPU and the GPU.
- Decision: a 64-bit key with a selectable number of bits. Fewer bits give fewer sort passes.
- Removed: a correction for the empty slots of the last sort tile. A mutation test showed that no
  later tile reads that count.
