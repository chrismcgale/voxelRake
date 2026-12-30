#include "engine.hpp"

#include <stdexcept>

#include "voxelrake/cpu_object_detector.hpp"
#include "voxelrake/cpu_odometry.hpp"
#ifdef VOXELRAKE_ROS_GPU
#include "voxelrake/device_aligner.hpp"
#include "voxelrake/object_detector.hpp"
#include "voxelrake/odometry.hpp"
#endif

namespace voxelrake_ros {
namespace {

using namespace voxelrake;

class CpuEngine : public Engine {
public:
    explicit CpuEngine(const OdometryConfig& config) : odometry_(config) {}
    Status track(std::span<const Point4> scan, std::span<const float> times, double time,
                 OdometryResult& result) override {
        return odometry_.run(scan, times, time, result);
    }
    std::vector<Point4> points() override {
        return {odometry_.points().begin(), odometry_.points().end()};
    }
    std::vector<Point4> normals() override {
        return {odometry_.normals().begin(), odometry_.normals().end()};
    }
    Status detect(std::span<const Point4> scan, const DetectorConfig& config,
                  std::vector<ObjectBox>& boxes) override {
        DetectionStats stats;
        const Status status = detector_.run(scan, config, stats);
        boxes.assign(detector_.boxes().begin(), detector_.boxes().end());
        return status;
    }
    Aligner aligner() override { return cpu::align_clouds; }

private:
    cpu::Odometry odometry_;
    cpu::ObjectDetector detector_;
};

#ifdef VOXELRAKE_ROS_GPU
class GpuEngine : public Engine {
public:
    GpuEngine(const OdometryConfig& config, std::uint32_t max_points)
        : max_points_(max_points),
          odometry_(config, {max_points, max_points / 2, 400'000}),
          host_points_(max_points),
          host_times_(max_points),
          points_(max_points),
          times_(max_points) {}

    Status track(std::span<const Point4> scan, std::span<const float> times, double time,
                 OdometryResult& result) override {
        const Status status = upload(scan, times);
        return status.ok() ? odometry_.run(points_.first(size(scan)), times_.first(size(times)),
                                           time, stream_.get(), result)
                           : status;
    }
    std::vector<Point4> points() override { return download(odometry_.points()); }
    std::vector<Point4> normals() override { return download(odometry_.normals()); }
    Status detect(std::span<const Point4> scan, const DetectorConfig& config,
                  std::vector<ObjectBox>& boxes) override {
        boxes.clear();
        if (!detector_) {  // most of its memory is for the pairs of near voxels
            detector_ = std::make_unique<ObjectDetector>(
                DetectorLimits{max_points_, max_points_, 8'000'000, 20'000});
        }
        Status status = upload(scan, {});
        DetectionStats stats;
        if (status.ok()) {
            status = detector_->run(points_.first(size(scan)), config, stream_.get(), stats);
        }
        if (status.ok()) {
            boxes.assign(detector_->boxes().begin(), detector_->boxes().end());
        }
        return status;
    }
    Aligner aligner() override { return make_device_aligner({max_points_ / 2, 400'000}); }

private:
    template <class T>
    static std::uint32_t size(std::span<T> values) {
        return static_cast<std::uint32_t>(values.size());
    }
    Status upload(std::span<const Point4> scan, std::span<const float> times) {
        if (scan.size() > max_points_ || times.size() > max_points_) {
            return Status::capacity(size(scan));
        }
        std::copy(scan.begin(), scan.end(), host_points_.data());
        std::copy(times.begin(), times.end(), host_times_.data());
        cudaError_t error = cudaMemcpyAsync(points_.data(), host_points_.data(), scan.size_bytes(),
                                            cudaMemcpyHostToDevice, stream_.get());
        if (error == cudaSuccess && !times.empty()) {
            error = cudaMemcpyAsync(times_.data(), host_times_.data(), times.size_bytes(),
                                    cudaMemcpyHostToDevice, stream_.get());
        }
        return error == cudaSuccess ? Status::success() : Status::device(error);
    }
    static std::vector<Point4> download(DeviceSpan<const Point4> device) {
        std::vector<Point4> host(device.size);
        detail::require_cuda(cudaMemcpy(host.data(), device.data, host.size() * sizeof(Point4),
                                        cudaMemcpyDeviceToHost),
                             "download");
        return host;
    }

    std::uint32_t max_points_;
    Stream stream_;
    Odometry odometry_;
    std::unique_ptr<ObjectDetector> detector_;
    PinnedBuffer<Point4> host_points_;
    PinnedBuffer<float> host_times_;
    DeviceBuffer<Point4> points_;
    DeviceBuffer<float> times_;
};
#endif

}  // namespace

std::unique_ptr<Engine> make_cpu_engine(const OdometryConfig& config) {
    return std::make_unique<CpuEngine>(config);
}

#ifdef VOXELRAKE_ROS_GPU
std::unique_ptr<Engine> make_gpu_engine(const OdometryConfig& config, std::uint32_t max_points) {
    return std::make_unique<GpuEngine>(config, max_points);
}
#else
std::unique_ptr<Engine> make_gpu_engine(const OdometryConfig&, std::uint32_t) {
    throw std::runtime_error("this build has no CUDA: set the parameter use_gpu to false");
}
#endif

}  // namespace voxelrake_ros
