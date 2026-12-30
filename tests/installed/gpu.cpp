#include "voxelrake/object_detector.hpp"

// It only has to link. A machine that compiles the library can be without a GPU.
int main(int argc, char**) {
    if (argc > 1) {
        const voxelrake::Stream stream;
        voxelrake::ObjectDetector detector({10, 10, 10, 10});
        voxelrake::DetectionStats stats;
        return detector.run({}, {}, stream.get(), stats).ok() ? 0 : 1;
    }
    return 0;
}
