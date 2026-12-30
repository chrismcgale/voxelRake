#!/usr/bin/env bash
# Builds and tests the ROS 2 node in a container, so this computer needs no ROS.
#
#   ros/container.sh build            # build and test (podman gets a ROS image of 306 MB one time)
#   ros/container.sh run COMMAND...   # for example: ros2 launch voxelrake_ros voxelrake.launch.py
#
# WORK: directory for the build (default: ~/.cache/voxelrake-ros). SCANS: optional, visible in the
# container as /scans. If this computer has CUDA in /opt/cuda and a CDI file for its GPU
# (nvidia-ctk cdi generate), the container uses both. If not, the node uses the CPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=${WORK:-$HOME/.cache/voxelrake-ros}
cuda=${CUDA_HOME:-/opt/cuda}
mkdir -p "$work"
# A scan has some megabytes. The normal transport of ROS loses such messages.
options=(--rm --init --network none --shm-size 1g -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
         -e FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA -v "$root:/repository:ro" -v "$work:/work" -w /work)
[[ -n ${SCANS:-} ]] && options+=(-v "$SCANS:/scans:ro")
if [[ -x $cuda/bin/nvcc ]] && compgen -G '/var/run/cdi/nvidia*' /etc/cdi/nvidia* > /dev/null; then
    options+=(--device nvidia.com/gpu=all -v "$cuda:/opt/cuda:ro" -e CUDACXX=/opt/cuda/bin/nvcc)
fi
container() {
    podman run "${options[@]}" docker.io/library/ros:jazzy-ros-base \
        bash -c 'source /opt/ros/jazzy/setup.bash; [ -f install/setup.bash ] && source install/setup.bash; export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/cuda/lib64; "$@"' _ "$@"
}
case ${1:-} in
    build)
        container env MAKEFLAGS="-j${JOBS:-4}" colcon build --base-paths /repository/ros \
            --event-handlers console_direct+ --cmake-args -DCMAKE_CUDA_ARCHITECTURES="${ARCHITECTURES:-120}"
        container colcon test --base-paths /repository/ros --event-handlers console_direct+
        container colcon test-result --verbose
        ;;
    run)
        shift
        container "$@"
        ;;
    *)
        sed -n '2,11p' "$0"
        exit 1
        ;;
esac
