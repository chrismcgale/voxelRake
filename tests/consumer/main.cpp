#include "voxelrake/cpu_object_detector.hpp"

int main() {
    voxelrake::cpu::ObjectDetector detector;
    voxelrake::DetectionStats stats;
    return detector.run({}, {}, stats).ok() ? 0 : 1;
}
