#pragma once
// The operations that the benchmark can time. Each one does the same work in each implementation.
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "voxelrake/voxel_key.hpp"

struct OperationConfig {
    std::string operation;       // scan, reduce, compact, sort32, sort64, voxel,
                                 // detect, ground, clusters or boxes
    std::string implementation;  // native, cub or cpu
    std::uint32_t n = 0;
    std::uint32_t key_bits = 0;  // 0: all bits
    bool transfers = false;      // voxel and detect: start and end in pinned host memory
    voxelrake::VoxelConfig voxel{0.1F, 13};
};

class Operation {
public:
    virtual ~Operation() = default;
    // Puts one run on the stream. Device operations return before the work ends, except the voxel
    // filter and the detector, which must wait for their counts. The caller waits for the stream.
    virtual void run(cudaStream_t stream) = 0;
    virtual bool on_device() const = 0;
    virtual std::uint32_t result() const { return 0; }  // number of voxels or clusters
};

// points: input of the voxel operation, the detector and its stages. The other operations make
// random input of n values.
std::unique_ptr<Operation> make_operation(const OperationConfig& config,
                                          const std::vector<voxelrake::Point4>& points);
