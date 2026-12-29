#include "operations.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "voxelrake/cpu_boxes.hpp"
#include "voxelrake/cpu_ground.hpp"
#include "voxelrake/cpu_object_detector.hpp"
#include "voxelrake/object_detector.hpp"
#ifdef HAVE_CUB_REFERENCE
#include "cub_reference.hpp"
#endif

using namespace voxelrake;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace {

void require(const Status& status) {
    if (!status.ok()) {
        throw std::runtime_error(std::string("operation failed: ") + to_string(status.code));
    }
}

template <class T>
std::vector<T> random_values(u32 n, T mask) {
    std::mt19937_64 random(1);
    std::vector<T> values(n);
    std::generate(values.begin(), values.end(), [&] { return static_cast<T>(random()) & mask; });
    return values;
}

template <class T>
DeviceBuffer<T> to_device(const std::vector<T>& host) {
    DeviceBuffer<T> device(static_cast<u32>(host.size()));
    detail::require_cuda(
        cudaMemcpy(device.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
        "upload the input");
    return device;
}

std::vector<u8> random_flags(u32 n) {
    const auto values = random_values<u32>(n, 1);
    return {values.begin(), values.end()};
}

// Scan, reduction and compaction of 32-bit values on the device.
class DeviceValues final : public Operation {
public:
    DeviceValues(const OperationConfig& config, bool use_cub)
        : operation_(config.operation),
          use_cub_(use_cub),
          in_(to_device(random_values<u32>(config.n, 15))),
          flags_(to_device(random_flags(config.n))),
          out_(config.n),
          scalar_(1),
          scan_workspace_(config.n),
          reduce_workspace_(config.n)
#ifdef HAVE_CUB_REFERENCE
          ,
          cub_workspace_(cub_reference::bytes_for(config.n))
#endif
    {
    }

    bool on_device() const override { return true; }

    void run(cudaStream_t stream) override {
#ifdef HAVE_CUB_REFERENCE
        if (use_cub_) {
            if (operation_ == "scan") {
                require(
                    cub_reference::inclusive_scan(in_.span(), out_.data(), cub_workspace_, stream));
            } else if (operation_ == "reduce") {
                require(
                    cub_reference::reduce_sum(in_.span(), scalar_.data(), cub_workspace_, stream));
            } else {
                require(cub_reference::compact(in_.span(), flags_.data(), out_.data(),
                                               scalar_.data(), cub_workspace_, stream));
            }
            return;
        }
#endif
        if (operation_ == "scan") {
            require(inclusive_scan(in_.span(), out_.span(), scan_workspace_, stream));
        } else if (operation_ == "reduce") {
            require(reduce_sum<u32>(in_.span(), scalar_.data(), reduce_workspace_, stream));
        } else {
            require(compact<u32>(in_.span(), flags_.span(), out_.span(), scalar_.data(),
                                 scan_workspace_, stream));
        }
    }

private:
    std::string operation_;
    [[maybe_unused]] bool use_cub_;
    DeviceBuffer<u32> in_;
    DeviceBuffer<u8> flags_;
    DeviceBuffer<u32> out_, scalar_;
    ScanWorkspace scan_workspace_;
    ReduceWorkspace reduce_workspace_;
#ifdef HAVE_CUB_REFERENCE
    cub_reference::Workspace cub_workspace_;
#endif
};

class CpuValues final : public Operation {
public:
    explicit CpuValues(const OperationConfig& config)
        : operation_(config.operation),
          in_(random_values<u32>(config.n, 15)),
          flags_(random_flags(config.n)),
          out_(config.n) {}
    bool on_device() const override { return false; }
    u32 result() const override { return out_.back(); }
    void run(cudaStream_t) override {
        if (operation_ == "scan") {
            std::inclusive_scan(in_.begin(), in_.end(), out_.begin());
        } else if (operation_ == "reduce") {
            out_.back() = std::reduce(in_.begin(), in_.end(), 0U);
        } else {
            u32 kept = 0;
            for (std::size_t i = 0; i < in_.size(); ++i) {
                out_[kept] = in_[i];
                kept += flags_[i];
            }
        }
    }

private:
    std::string operation_;
    std::vector<u32> in_;
    std::vector<u8> flags_;
    std::vector<u32> out_;
};

// Key and 32-bit value pairs. A sort destroys its input, so each run starts with a copy of the
// input. The time of each implementation contains this copy.
template <class Key>
Key key_mask(u32 key_bits) {
    return std::numeric_limits<Key>::max() >> (sizeof(Key) * 8 - key_bits);
}

template <class Key>
class DeviceSort final : public Operation {
public:
    DeviceSort(const OperationConfig& config, u32 key_bits, bool use_cub)
        : n_(config.n),
          key_bits_(key_bits),
          use_cub_(use_cub),
          in_(to_device(random_values<Key>(config.n, key_mask<Key>(key_bits)))),
          keys_(n_),
          spare_keys_(n_),
          values_(n_),
          spare_values_(n_),
          workspace_(n_, key_bits)
#ifdef HAVE_CUB_REFERENCE
          ,
          cub_workspace_(cub_reference::bytes_for(n_))
#endif
    {
        detail::require_cuda(cudaMemset(values_.data(), 0, n_ * sizeof(u32)), "clear");
        detail::require_cuda(cudaMemset(spare_values_.data(), 0, n_ * sizeof(u32)), "clear");
    }
    bool on_device() const override { return true; }
    void run(cudaStream_t stream) override {
        detail::require_cuda(cudaMemcpyAsync(keys_.data(), in_.data(), n_ * sizeof(Key),
                                             cudaMemcpyDeviceToDevice, stream),
                             "copy the keys");
        SortPairs<Key> pairs{keys_.span(), spare_keys_.span(), values_.span(),
                             spare_values_.span()};
#ifdef HAVE_CUB_REFERENCE
        if (use_cub_) {
            require(cub_reference::radix_sort(pairs, key_bits_, cub_workspace_, stream));
            return;
        }
#endif
        require(radix_sort(pairs, key_bits_, workspace_, stream));
    }

private:
    u32 n_, key_bits_;
    [[maybe_unused]] bool use_cub_;
    DeviceBuffer<Key> in_, keys_, spare_keys_;
    DeviceBuffer<u32> values_, spare_values_;
    SortWorkspace workspace_;
#ifdef HAVE_CUB_REFERENCE
    cub_reference::Workspace cub_workspace_;
#endif
};

template <class Key>
class CpuSort final : public Operation {
public:
    CpuSort(const OperationConfig& config, u32 key_bits) : key_bits_(key_bits) {
        for (const Key key : random_values<Key>(config.n, key_mask<Key>(key_bits))) {
            in_.push_back({key, 0});
        }
    }
    bool on_device() const override { return false; }
    void run(cudaStream_t) override {
        data_ = in_;
        cpu::radix_sort(data_, spare_, key_bits_);
    }

private:
    u32 key_bits_;
    std::vector<cpu::KeyValue<Key>> in_, data_, spare_;
};

template <class Filter>
class DeviceVoxel final : public Operation {
public:
    DeviceVoxel(const OperationConfig& config, const std::vector<Point4>& points)
        : config_(config),
          n_(static_cast<u32>(points.size())),
          device_points_(to_device(points)),
          host_points_(n_),
          host_centroids_(n_),
          host_counts_(n_),
          filter_({n_, n_}) {
        std::copy(points.begin(), points.end(), host_points_.data());
    }
    bool on_device() const override { return true; }
    u32 result() const override { return stats_.voxels; }
    void run(cudaStream_t stream) override {
        if (config_.transfers) {
            detail::require_cuda(
                cudaMemcpyAsync(device_points_.data(), host_points_.data(), n_ * sizeof(Point4),
                                cudaMemcpyHostToDevice, stream),
                "upload");
        }
        require(filter_.run(device_points_.span(), config_.voxel, stream, stats_));
        if (config_.transfers) {
            detail::require_cuda(
                cudaMemcpyAsync(host_centroids_.data(), filter_.centroids().data,
                                stats_.voxels * sizeof(Point4), cudaMemcpyDeviceToHost, stream),
                "download");
            detail::require_cuda(
                cudaMemcpyAsync(host_counts_.data(), filter_.counts().data,
                                stats_.voxels * sizeof(u32), cudaMemcpyDeviceToHost, stream),
                "download");
        }
    }

private:
    OperationConfig config_;
    u32 n_;
    DeviceBuffer<Point4> device_points_;
    PinnedBuffer<Point4> host_points_, host_centroids_;
    PinnedBuffer<u32> host_counts_;
    Filter filter_;
    VoxelStats stats_{};
};

class CpuVoxel final : public Operation {
public:
    CpuVoxel(const OperationConfig& config, const std::vector<Point4>& points)
        : config_(config.voxel), points_(points) {}
    bool on_device() const override { return false; }
    u32 result() const override { return static_cast<u32>(cloud_.keys.size()); }
    void run(cudaStream_t) override { require(filter_.run(points_, config_, cloud_)); }

private:
    VoxelConfig config_;
    std::vector<Point4> points_;
    cpu::VoxelFilter filter_;
    cpu::VoxelCloud cloud_;
};

// The input of each stage of the detector, from the CPU reference.
struct StageInputs {
    explicit StageInputs(const OperationConfig& operation, const std::vector<Point4>& points) {
        config.voxel = operation.voxel;
        cpu::VoxelFilter filter;
        require(filter.run(points, config.voxel, cloud));
        require(detector.run(points, config, stats));
    }
    std::vector<Point4> objects() const {
        return {detector.object_points().begin(), detector.object_points().end()};
    }
    std::vector<u32> labels() const { return {detector.labels().begin(), detector.labels().end()}; }
    DetectorConfig config{};
    cpu::VoxelCloud cloud;
    cpu::ObjectDetector detector;
    DetectionStats stats;
};

// detect: the full detector. ground: fit and height selection on the voxels. clusters and boxes:
// these stages on the points above the ground.
class DeviceDetect final : public Operation {
public:
    DeviceDetect(const OperationConfig& config, const std::vector<Point4>& points)
        : config_(config),
          inputs_(config, points),
          n_(static_cast<u32>(points.size())),
          scan_(to_device(points)),
          voxels_(to_device(inputs_.cloud.centroids)),
          objects_(to_device(inputs_.objects())),
          labels_(to_device(inputs_.labels())),
          host_scan_(n_),
          detector_({n_, n_, 10'000'000, 20'000}),
          ground_(n_),
          clusters_({n_, 10'000'000}),
          boxes_({n_, 20'000}) {
        std::copy(points.begin(), points.end(), host_scan_.data());
    }
    bool on_device() const override { return true; }
    u32 result() const override { return inputs_.stats.clusters.clusters; }
    void run(cudaStream_t stream) override {
        const DetectorConfig& config = inputs_.config;
        if (config_.operation == "detect") {
            if (config_.transfers) {
                detail::require_cuda(
                    cudaMemcpyAsync(scan_.data(), host_scan_.data(), n_ * sizeof(Point4),
                                    cudaMemcpyHostToDevice, stream),
                    "upload");
            }
            require(detector_.run(scan_.span(), config, stream, stats_));
        } else if (config_.operation == "ground") {
            require(ground_.fit(voxels_.span(), config.ground, stream, stats_.ground));
            if (config.ground_patches) {
                require(ground_.fit_patches(voxels_.span(), stats_.ground, config.ground, stream,
                                            stats_.patches));
            }
            require(ground_.select(voxels_.span(), stats_.ground, stats_.patches, config.min_height,
                                   config.max_height, stream));
        } else if (config_.operation == "clusters") {
            require(clusters_.run(objects_.span(), config.clusters, stream, stats_.clusters));
        } else {
            require(boxes_.run(objects_.span(), labels_.span(), inputs_.stats.clusters.clusters,
                               config.boxes, stream));
        }
    }

private:
    OperationConfig config_;
    StageInputs inputs_;
    u32 n_;
    DeviceBuffer<Point4> scan_, voxels_, objects_;
    DeviceBuffer<u32> labels_;
    PinnedBuffer<Point4> host_scan_;
    ObjectDetector detector_;
    GroundFinder ground_;
    ClusterFinder clusters_;
    BoxFinder boxes_;
    DetectionStats stats_;
};

class CpuDetect final : public Operation {
public:
    CpuDetect(const OperationConfig& config, const std::vector<Point4>& points)
        : operation_(config.operation),
          inputs_(config, points),
          scan_(points),
          objects_(inputs_.objects()),
          labels_(inputs_.labels()) {}
    bool on_device() const override { return false; }
    u32 result() const override { return inputs_.stats.clusters.clusters; }
    void run(cudaStream_t) override {
        const DetectorConfig& config = inputs_.config;
        if (operation_ == "detect") {
            require(detector_.run(scan_, config, stats_));
        } else if (operation_ == "ground") {
            require(cpu::fit_ground(inputs_.cloud.centroids, config.ground, stats_.ground));
            if (config.ground_patches) {
                require(cpu::fit_patches(inputs_.cloud.centroids, stats_.ground, config.ground,
                                         stats_.patches));
            }
            cpu::select_heights(inputs_.cloud.centroids, stats_.ground, stats_.patches,
                                config.min_height, config.max_height, selected_);
        } else if (operation_ == "clusters") {
            require(finder_.run(objects_, config.clusters, clusters_));
        } else {
            require(cpu::fit_boxes(objects_, labels_, inputs_.stats.clusters.clusters, config.boxes,
                                   boxes_));
        }
    }

private:
    std::string operation_;
    StageInputs inputs_;
    std::vector<Point4> scan_, objects_, selected_;
    std::vector<u32> labels_;
    cpu::ObjectDetector detector_;
    cpu::ClusterFinder finder_;
    cpu::Clusters clusters_;
    std::vector<ObjectBox> boxes_;
    DetectionStats stats_;
};

}  // namespace

std::unique_ptr<Operation> make_operation(const OperationConfig& config,
                                          const std::vector<Point4>& points) {
    const std::string& op = config.operation;
    const bool cpu = config.implementation == "cpu";
    const bool cub = config.implementation == "cub";
    if (!cpu && !cub && config.implementation != "native") {
        throw std::invalid_argument("unknown implementation " + config.implementation);
    }
#ifndef HAVE_CUB_REFERENCE
    if (cub) {
        throw std::invalid_argument("this build has no CUB reference");
    }
#endif
    if (op == "voxel") {
        if (cpu) {
            return std::make_unique<CpuVoxel>(config, points);
        }
#ifdef HAVE_CUB_REFERENCE
        if (cub) {
            return std::make_unique<DeviceVoxel<cub_reference::VoxelFilter>>(config, points);
        }
#endif
        return std::make_unique<DeviceVoxel<VoxelFilter>>(config, points);
    }
    if (op == "detect" || op == "ground" || op == "clusters" || op == "boxes") {
        if (cub) {
            throw std::invalid_argument("the detector has no CUB variant");
        }
        if (cpu) {
            return std::make_unique<CpuDetect>(config, points);
        }
        return std::make_unique<DeviceDetect>(config, points);
    }
    if (config.n == 0) {
        throw std::invalid_argument("--n must be larger than 0");
    }
    if (op == "scan" || op == "reduce" || op == "compact") {
        if (cpu) {
            return std::make_unique<CpuValues>(config);
        }
        return std::make_unique<DeviceValues>(config, cub);
    }
    const auto make_sort = [&]<class Key>(Key) -> std::unique_ptr<Operation> {
        const u32 all_bits = sizeof(Key) * 8;
        const u32 bits = config.key_bits == 0 ? all_bits : config.key_bits;
        if (bits > all_bits) {
            throw std::invalid_argument("--key-bits is larger than the key");
        }
        if (cpu) {
            return std::make_unique<CpuSort<Key>>(config, bits);
        }
        return std::make_unique<DeviceSort<Key>>(config, bits, cub);
    };
    if (op == "sort32") {
        return make_sort(u32{});
    }
    if (op == "sort64") {
        return make_sort(u64{});
    }
    throw std::invalid_argument("unknown operation " + op);
}
