// Python module. A scan is a float32 array of shape (n, 4): a NumPy array, or an array on the GPU
// of any library with DLPack (PyTorch, CuPy, JAX). An array on the GPU is used in place.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "voxelrake/cpu_object_detector.hpp"
#include "voxelrake/cpu_odometry.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"
#include "voxelrake/object_detector.hpp"
#include "voxelrake/odometry.hpp"
#include "voxelrake/voxel_filter.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace voxelrake;

namespace {

using PointArray = nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig>;
using TimeArray = nb::ndarray<const float, nb::shape<-1>, nb::c_contig>;

struct CapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void require(const Status& status) {
    if (status.ok()) {
        return;
    }
    if (status.code == StatusCode::kCapacity) {
        throw CapacityError("a limit is too small: the frame needs " +
                            std::to_string(status.required));
    }
    if (status.code == StatusCode::kInvalidArgument) {
        throw std::invalid_argument("a setting or an argument is not valid");
    }
    throw std::runtime_error(std::string("CUDA: ") +
                             cudaGetErrorString(static_cast<cudaError_t>(status.device_error)));
}

bool use_cpu(const std::string& backend) {
    if (backend != "gpu" && backend != "cpu") {
        throw std::invalid_argument("backend must be \"gpu\" or \"cpu\"");
    }
    return backend == "cpu";
}

template <class Array>
std::uint32_t length(const Array& array) {
    if (array.shape(0) > UINT32_MAX) {
        throw CapacityError("the array has more than 2^32 - 1 rows");
    }
    return static_cast<std::uint32_t>(array.shape(0));
}

// A view of the array in host memory, for the CPU backend.
template <class T, class Array>
std::vector<T> host_values(const Array& array) {
    if (array.device_type() != nb::device::cpu::value) {
        throw std::invalid_argument("the CPU backend needs an array in host memory");
    }
    std::vector<T> values(length(array));
    if (!values.empty()) {
        std::memcpy(static_cast<void*>(values.data()), array.data(), values.size() * sizeof(T));
    }
    return values;
}

// Gives the device address of an array, and copies it to the device if it is in host memory.
template <class T>
class Input {
public:
    explicit Input(std::uint32_t capacity) : pinned_(capacity), device_(capacity) {}

    template <class Array>
    DeviceSpan<const T> get(const Array& array, cudaStream_t stream) {
        const std::uint32_t n = length(array);
        if (array.device_type() == nb::device::cuda::value) {
            int current = 0;
            detail::require_cuda(cudaGetDevice(&current), "get the device");
            if (array.device_id() != current) {
                throw std::invalid_argument("the array is on another GPU");
            }
            if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(T) != 0) {
                throw std::invalid_argument("the array on the GPU is not aligned to 16 bytes");
            }
            return {reinterpret_cast<const T*>(array.data()), n};
        }
        if (array.device_type() != nb::device::cpu::value) {
            throw std::invalid_argument("the array must be in host memory or on a CUDA device");
        }
        if (n > device_.capacity()) {
            throw CapacityError("a limit is too small: the frame needs " + std::to_string(n));
        }
        if (n != 0) {
            std::memcpy(static_cast<void*>(pinned_.data()), array.data(), n * sizeof(T));
            detail::require_cuda(cudaMemcpyAsync(device_.data(), pinned_.data(), n * sizeof(T),
                                                 cudaMemcpyHostToDevice, stream),
                                 "upload");
        }
        return device_.first(n);
    }

private:
    PinnedBuffer<T> pinned_;
    DeviceBuffer<T> device_;
};

template <class T>
std::vector<T> download(DeviceSpan<const T> device) {
    std::vector<T> host(device.size);
    if (!host.empty()) {
        detail::require_cuda(
            cudaMemcpy(host.data(), device.data, host.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
    }
    return host;
}

// Moves the values to a NumPy array with one row for each T.
template <class Scalar, class T>
nb::object to_numpy(std::vector<T> values, std::size_t columns) {
    static_assert(sizeof(T) % sizeof(Scalar) == 0);
    auto* const owner = new std::vector<T>(std::move(values));
    const nb::capsule capsule(owner,
                              [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    const std::size_t shape[2] = {owner->size(), columns};
    return nb::cast(nb::ndarray<nb::numpy, Scalar>(reinterpret_cast<Scalar*>(owner->data()),
                                                   columns == 1 ? 1 : 2, shape, capsule));
}

template <class Scalar>
nb::object matrix(std::vector<Scalar> values, std::size_t rows, std::size_t columns) {
    auto* const owner = new std::vector<Scalar>(std::move(values));
    const nb::capsule capsule(
        owner, [](void* p) noexcept { delete static_cast<std::vector<Scalar>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, Scalar>(owner->data(), {rows, columns}, capsule));
}

// ---------------------------------------------------------------------------------------------------

class PyVoxelFilter {
public:
    PyVoxelFilter(float leaf, std::uint32_t axis_bits, const std::string& backend,
                  std::uint32_t max_points)
        : config_{leaf, axis_bits}, limit_(max_points) {
        if (!is_valid(config_)) {
            throw std::invalid_argument("the leaf or axis_bits is not valid");
        }
        if (!use_cpu(backend)) {
            gpu_ = std::make_unique<Gpu>(max_points);
        }
    }

    nb::dict run(const PointArray& points) {
        std::vector<Point4> centroids;
        std::vector<std::uint32_t> counts;
        VoxelStats stats{};
        {
            const nb::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            if (gpu_ != nullptr) {
                const auto scan = gpu_->input.get(points, gpu_->stream.get());
                require(gpu_->filter.run(scan, config_, gpu_->stream.get(), stats));
                centroids = download(gpu_->filter.centroids());
                counts = download(gpu_->filter.counts());
            } else {
                const auto scan = host_values<Point4>(points);
                if (scan.size() > limit_) {
                    require(Status::capacity(scan.size()));
                }
                require(filter_.run(scan, config_, cloud_));
                centroids = cloud_.centroids;
                counts = cloud_.counts;
                stats = {static_cast<std::uint32_t>(cloud_.keys.size()), cloud_.non_finite,
                         cloud_.out_of_range};
            }
        }
        nb::dict out;
        out["centroids"] = to_numpy<float>(std::move(centroids), 4);
        out["counts"] = to_numpy<std::uint32_t>(std::move(counts), 1);
        out["non_finite"] = stats.non_finite;
        out["out_of_range"] = stats.out_of_range;
        return out;
    }

    // The centroids of the last run on the GPU, without a copy.
    nb::ndarray<const float, nb::device::cuda, nb::shape<-1, 4>, nb::c_contig> device_centroids(
        nb::handle self) {
        if (gpu_ == nullptr) {
            throw std::invalid_argument("the CPU backend has no output on the GPU");
        }
        const std::lock_guard lock(mutex_);
        int current = 0;
        detail::require_cuda(cudaGetDevice(&current), "get the device");
        const DeviceSpan<const Point4> span = gpu_->filter.centroids();
        return {reinterpret_cast<const float*>(span.data),
                {span.size, 4},
                self,
                {},
                nb::dtype<float>(),
                nb::device::cuda::value,
                current};
    }

private:
    struct Gpu {
        explicit Gpu(std::uint32_t n) : input(n), filter({n, n}) {}
        Stream stream;
        Input<Point4> input;
        VoxelFilter filter;
    };
    VoxelConfig config_;
    std::uint32_t limit_;
    std::mutex mutex_;
    std::unique_ptr<Gpu> gpu_;
    cpu::VoxelFilter filter_;
    cpu::VoxelCloud cloud_;
};

class PyObjectDetector {
public:
    PyObjectDetector(float leaf, float radius, std::uint32_t min_points, float min_height,
                     float max_height, bool ground_patches, const std::string& backend,
                     std::uint32_t max_points, std::uint32_t max_pairs, std::uint32_t max_clusters)
        : limit_(max_points) {
        config_.voxel.leaf = leaf;
        config_.clusters.radius = radius;
        config_.clusters.min_points = min_points;
        config_.min_height = min_height;
        config_.max_height = max_height;
        config_.ground_patches = ground_patches;
        if (!is_valid(config_.voxel) || !is_valid(config_.clusters)) {
            throw std::invalid_argument("the leaf, the radius or min_points is not valid");
        }
        if (!use_cpu(backend)) {
            gpu_ = std::make_unique<Gpu>(
                DetectorLimits{max_points, max_points, max_pairs, max_clusters});
        }
    }

    nb::dict run(const PointArray& points) {
        DetectionStats stats;
        std::vector<ObjectBox> boxes;
        std::vector<Point4> object_points;
        std::vector<std::uint32_t> labels;
        {
            const nb::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            if (gpu_ != nullptr) {
                const auto scan = gpu_->input.get(points, gpu_->stream.get());
                require(gpu_->detector.run(scan, config_, gpu_->stream.get(), stats));
                boxes.assign(gpu_->detector.boxes().begin(), gpu_->detector.boxes().end());
                object_points = download(gpu_->detector.object_points());
                labels = download(gpu_->detector.labels());
            } else {
                const auto scan = host_values<Point4>(points);
                if (scan.size() > limit_) {
                    require(Status::capacity(scan.size()));
                }
                require(detector_.run(scan, config_, stats));
                boxes.assign(detector_.boxes().begin(), detector_.boxes().end());
                object_points.assign(detector_.object_points().begin(),
                                     detector_.object_points().end());
                labels.assign(detector_.labels().begin(), detector_.labels().end());
            }
        }
        std::vector<float> rows;
        std::vector<std::uint32_t> counts;
        rows.reserve(7 * boxes.size());
        for (const ObjectBox& b : boxes) {
            rows.insert(rows.end(), {b.x, b.y, b.z, b.length, b.width, b.height, b.yaw});
            counts.push_back(b.points);
        }
        std::vector<std::int32_t> signed_labels(labels.size());
        std::ranges::transform(labels, signed_labels.begin(), [](std::uint32_t label) {
            return label == kNoCluster ? -1 : static_cast<std::int32_t>(label);
        });
        const GroundPlane& g = stats.ground;
        nb::dict out;
        out["boxes"] = matrix(std::move(rows), boxes.size(), 7);
        out["box_points"] = to_numpy<std::uint32_t>(std::move(counts), 1);
        out["points"] = to_numpy<float>(std::move(object_points), 4);
        out["labels"] = to_numpy<std::int32_t>(std::move(signed_labels), 1);
        out["ground"] = g.inliers == 0 ? nb::object(nb::none())
                                       : nb::object(nb::make_tuple(g.nx, g.ny, g.nz, g.d));
        return out;
    }

private:
    struct Gpu {
        explicit Gpu(const DetectorLimits& limits) : input(limits.max_points), detector(limits) {}
        Stream stream;
        Input<Point4> input;
        ObjectDetector detector;
    };
    DetectorConfig config_;
    std::uint32_t limit_;
    std::mutex mutex_;
    std::unique_ptr<Gpu> gpu_;
    cpu::ObjectDetector detector_;
};

class PyOdometry {
public:
    PyOdometry(float leaf, float map_leaf, float min_range, float max_range, double point_time,
               const std::string& backend, std::uint32_t max_points, std::uint32_t max_map_voxels)
        : limit_(max_points) {
        OdometryConfig config;
        config.voxel.leaf = leaf;
        config.map.leaf = map_leaf;
        config.min_range = min_range;
        config.max_range = max_range;
        config.point_time = point_time;
        if (use_cpu(backend)) {
            cpu_ = std::make_unique<cpu::Odometry>(config);
        } else {
            gpu_ = std::make_unique<Gpu>(config,
                                         OdometryLimits{max_points, max_points, max_map_voxels});
        }
    }

    nb::dict run(const PointArray& points, double time, const std::optional<TimeArray>& times) {
        OdometryResult r;
        {
            const nb::gil_scoped_release release;
            const std::lock_guard lock(mutex_);
            if (gpu_ != nullptr) {
                const cudaStream_t stream = gpu_->stream.get();
                const auto scan = gpu_->points.get(points, stream);
                const auto offsets =
                    times ? gpu_->times.get(*times, stream) : DeviceSpan<const float>{};
                require(gpu_->odometry.run(scan, offsets, time, stream, r));
            } else {
                const auto scan = host_values<Point4>(points);
                if (scan.size() > limit_) {
                    require(Status::capacity(scan.size()));
                }
                const auto offsets = times ? host_values<float>(*times) : std::vector<float>{};
                require(cpu_->run(scan, offsets, time, r));
            }
        }
        const auto& m = r.map_from_sensor.rotation;
        const auto& t = r.map_from_sensor.translation;
        nb::dict out;
        out["pose"] = matrix<double>(
            {m[0], m[1], m[2], t[0], m[3], m[4], m[5], t[1], m[6], m[7], m[8], t[2], 0, 0, 0, 1}, 4,
            4);
        out["tracked"] = r.tracked;
        out["restarted"] = r.restarted;
        out["misfit"] = r.registration.misfit;
        out["map_voxels"] = r.map_voxels;
        return out;
    }

private:
    struct Gpu {
        Gpu(const OdometryConfig& config, const OdometryLimits& limits)
            : points(limits.max_points), times(limits.max_points), odometry(config, limits) {}
        Stream stream;
        Input<Point4> points;
        Input<float> times;
        Odometry odometry;
    };
    std::uint32_t limit_;
    std::mutex mutex_;
    std::unique_ptr<Gpu> gpu_;
    std::unique_ptr<cpu::Odometry> cpu_;
};

}  // namespace

NB_MODULE(_core, m) {
    nb::exception<CapacityError>(m, "CapacityError", PyExc_RuntimeError);

    nb::class_<PyVoxelFilter>(m, "VoxelFilter", "One centroid for each occupied voxel.")
        .def(nb::init<float, std::uint32_t, const std::string&, std::uint32_t>(), "leaf"_a = 0.1F,
             nb::kw_only(), "axis_bits"_a = 13, "backend"_a = "gpu", "max_points"_a = 400'000)
        .def("run", &PyVoxelFilter::run, "points"_a.noconvert(),
             "Returns a dict: centroids (m, 4), counts (m,), non_finite, out_of_range.")
        .def_prop_ro(
            "device_centroids",
            [](nb::handle_t<PyVoxelFilter> self) {
                return nb::cast<PyVoxelFilter&>(self).device_centroids(self);
            },
            "The centroids of the last run on the GPU, for DLPack. The next run changes them.");

    nb::class_<PyObjectDetector>(m, "ObjectDetector", "Ground, clusters and boxes of one scan.")
        .def(nb::init<float, float, std::uint32_t, float, float, bool, const std::string&,
                      std::uint32_t, std::uint32_t, std::uint32_t>(),
             nb::kw_only(), "leaf"_a = 0.1F, "radius"_a = 0.5F, "min_points"_a = 10,
             "min_height"_a = 0.3F, "max_height"_a = 1e6F, "ground_patches"_a = true,
             "backend"_a = "gpu", "max_points"_a = 400'000, "max_pairs"_a = 30'000'000,
             "max_clusters"_a = 20'000)
        .def("run", &PyObjectDetector::run, "points"_a.noconvert(),
             "Returns a dict: boxes (k, 7) with x, y, z, length, width, height, yaw; box_points\n"
             "(k,); points (m, 4) above the ground; labels (m,), -1 for no cluster; ground, the\n"
             "plane (nx, ny, nz, d) or None.");

    nb::class_<PyOdometry>(m, "Odometry", "The pose of the sensor for each scan of a drive.")
        .def(nb::init<float, float, float, float, double, const std::string&, std::uint32_t,
                      std::uint32_t>(),
             nb::kw_only(), "leaf"_a = 0.5F, "map_leaf"_a = 1.0F, "min_range"_a = 2.5F,
             "max_range"_a = 120.0F, "point_time"_a = 0.1, "backend"_a = "gpu",
             "max_points"_a = 400'000, "max_map_voxels"_a = 400'000)
        .def(
            "run", &PyOdometry::run, "points"_a.noconvert(), "time"_a,
            "times"_a.noconvert().none() = nb::none(),
            "time: of the scan, seconds. times: (n,) float32, seconds from `time` for each point,\n"
            "or None for no deskew. Returns a dict: pose (4, 4) from the sensor to the map,\n"
            "tracked, restarted, misfit, map_voxels.");
}
