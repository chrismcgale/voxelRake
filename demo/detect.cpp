// Runs the object detector on many scans and writes one JSON line for each scan.
//
//   detect [options] scan.bin ...        or a file with one path on each line: --list file
//
// The first line has the settings. A scan that cannot be read or does not fit gets a line with
// "error", and the program continues. The end code is then 2.
#include <charconv>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "boreas.hpp"
#include "ply.hpp"
#include "voxelrake/cpu_object_detector.hpp"
#include "voxelrake/object_detector.hpp"

using namespace voxelrake;

namespace {

constexpr std::uint32_t kMaxPoints = 400'000;  // a Boreas scan has approximately 220,000
constexpr DetectorLimits kLimits{kMaxPoints, kMaxPoints, 30'000'000, 20'000};

struct Options {
    std::vector<std::string> scans;
    std::string out;         // empty: standard output
    std::string points_dir;  // empty: do not write the points
    bool cpu = false;
    DetectorConfig config{};
};

template <class T>
T parse_number(std::string_view text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("not a number: " + std::string(text));
    }
    return value;
}

constexpr const char* kUsage =
    "usage: detect [--list file] [--out file.jsonl] [--points-dir directory] [--backend gpu|cpu]\n"
    "              [--leaf m] [--radius m] [--min-points n] [--min-height m] [--max-height m]\n"
    "              [--ground-range m] [--ground-tolerance m] [--ground plane|patches] [--seed n] "
    "[scan.bin ...]";

Options parse_options(int argc, char** argv) {
    Options options;
    DetectorConfig& config = options.config;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (!name.starts_with("--")) {
            options.scans.emplace_back(name);
            continue;
        }
        if (i + 1 == argc) {
            throw std::invalid_argument(kUsage);
        }
        const std::string value = argv[++i];
        if (name == "--list") {
            std::ifstream list(value);
            if (!list) {
                throw std::invalid_argument("cannot read " + value);
            }
            for (std::string line; std::getline(list, line);) {
                if (!line.empty()) {
                    options.scans.push_back(line);
                }
            }
        } else if (name == "--out") {
            options.out = value;
        } else if (name == "--points-dir") {
            options.points_dir = value;
        } else if (name == "--backend" && (value == "gpu" || value == "cpu")) {
            options.cpu = value == "cpu";
        } else if (name == "--leaf") {
            config.voxel.leaf = parse_number<float>(value);
        } else if (name == "--radius") {
            config.clusters.radius = parse_number<float>(value);
        } else if (name == "--min-points") {
            config.clusters.min_points = parse_number<std::uint32_t>(value);
        } else if (name == "--min-height") {
            config.min_height = parse_number<float>(value);
        } else if (name == "--max-height") {
            config.max_height = parse_number<float>(value);
        } else if (name == "--ground" && (value == "plane" || value == "patches")) {
            config.ground_patches = value == "patches";
        } else if (name == "--ground-range") {
            config.ground.max_range = parse_number<float>(value);
        } else if (name == "--ground-tolerance") {
            config.ground.tolerance = parse_number<float>(value);
        } else if (name == "--seed") {
            config.ground.seed = parse_number<std::uint32_t>(value);
        } else {
            throw std::invalid_argument(kUsage);
        }
    }
    if (options.scans.empty()) {
        throw std::invalid_argument(kUsage);
    }
    return options;
}

// The result of one scan in host memory.
struct Frame {
    Status status;
    DetectionStats stats;
    std::span<const ObjectBox> boxes;
    std::vector<Point4> points;
    std::vector<std::uint32_t> labels;
    double milliseconds;  // from the scan in host memory to the boxes in host memory
};

class Detector {
public:
    virtual ~Detector() = default;
    virtual Frame run(const std::vector<Point4>& scan, bool with_points) = 0;
};

using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class GpuDetector final : public Detector {
public:
    explicit GpuDetector(const DetectorConfig& config) : config_(config) {}
    Frame run(const std::vector<Point4>& scan, bool with_points) override {
        const auto n = static_cast<std::uint32_t>(scan.size());
        std::copy(scan.begin(), scan.end(), host_scan_.data());
        Frame frame{};
        const auto start = Clock::now();
        detail::require_cuda(cudaMemcpyAsync(scan_.data(), host_scan_.data(), n * sizeof(Point4),
                                             cudaMemcpyHostToDevice, stream_.get()),
                             "upload");
        frame.status = detector_.run(scan_.first(n), config_, stream_.get(), frame.stats);
        frame.milliseconds = since(start);
        frame.boxes = detector_.boxes();
        if (with_points) {
            frame.points = download(detector_.object_points());
            frame.labels = download(detector_.labels());
        }
        return frame;
    }

private:
    template <class T>
    static std::vector<T> download(DeviceSpan<const T> device) {
        std::vector<T> host(device.size);
        detail::require_cuda(
            cudaMemcpy(host.data(), device.data, device.size * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        return host;
    }

    DetectorConfig config_;
    Stream stream_;
    PinnedBuffer<Point4> host_scan_{kMaxPoints};
    DeviceBuffer<Point4> scan_{kMaxPoints};
    ObjectDetector detector_{kLimits};
};

class CpuDetector final : public Detector {
public:
    explicit CpuDetector(const DetectorConfig& config) : config_(config) {}
    Frame run(const std::vector<Point4>& scan, bool with_points) override {
        Frame frame{};
        const auto start = Clock::now();
        frame.status = detector_.run(scan, config_, frame.stats);
        frame.milliseconds = since(start);
        frame.boxes = detector_.boxes();
        if (with_points) {
            frame.points.assign(detector_.object_points().begin(), detector_.object_points().end());
            frame.labels.assign(detector_.labels().begin(), detector_.labels().end());
        }
        return frame;
    }

private:
    DetectorConfig config_;
    cpu::ObjectDetector detector_;
};

// The file names come from the user, so the text needs JSON escapes.
std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        if (static_cast<unsigned char>(c) < 0x20) {
            char code[8];
            std::snprintf(code, sizeof(code), "\\u%04x", c);
            out += code;
        } else {
            out += c;
        }
    }
    return out + '"';
}

void write_settings(std::FILE* out, const Options& options) {
    const DetectorConfig& c = options.config;
    std::fprintf(out,
                 "{\"backend\":\"%s\",\"leaf\":%g,\"radius\":%g,\"min_points\":%u,"
                 "\"min_height\":%g,\"max_height\":%g,\"ground_range\":%g,"
                 "\"ground_tolerance\":%g,\"ground_patches\":%s,\"hypotheses\":%u,\"seed\":%u,"
                 "\"box_fields\":[\"x\",\"y\",\"z\",\"length\",\"width\",\"height\",\"yaw\","
                 "\"points\"]}\n",
                 options.cpu ? "cpu" : "gpu", c.voxel.leaf, c.clusters.radius,
                 c.clusters.min_points, c.min_height, c.max_height, c.ground.max_range,
                 c.ground.tolerance, c.ground_patches ? "true" : "false", c.ground.hypotheses,
                 c.ground.seed);
}

void write_frame(std::FILE* out, const std::string& path, std::size_t points, const Frame& frame,
                 bool with_patches) {
    const DetectionStats& s = frame.stats;
    std::fprintf(out,
                 "{\"scan\":%s,\"points\":%zu,\"voxels\":%u,\"non_finite\":%u,"
                 "\"out_of_range\":%u,\"ground\":[%.9g,%.9g,%.9g,%.9g],\"inliers\":%u,"
                 "\"object_points\":%u,\"pairs\":%llu,\"ms\":%.3f",
                 quoted(path).c_str(), points, s.voxels.voxels, s.voxels.non_finite,
                 s.voxels.out_of_range, s.ground.nx, s.ground.ny, s.ground.nz, s.ground.d,
                 s.ground.inliers, s.object_points,
                 static_cast<unsigned long long>(s.clusters.pairs), frame.milliseconds);
    if (!frame.status.ok()) {
        std::fprintf(out, ",\"error\":\"%s\",\"required\":%llu}\n", to_string(frame.status.code),
                     static_cast<unsigned long long>(frame.status.required));
        return;
    }
    const char* separator = "";
    if (with_patches) {  // a, b, c of each patch
        std::fputs(",\"patches\":[", out);
        for (std::uint32_t k = 0; k < kGroundPatches; ++k) {
            std::fprintf(out, "%s[%.9g,%.9g,%.9g]", separator, s.patches.a[k], s.patches.b[k],
                         s.patches.c[k]);
            separator = ",";
        }
        std::fputs("]", out);
        separator = "";
    }
    std::fputs(",\"boxes\":[", out);
    for (const ObjectBox& b : frame.boxes) {
        std::fprintf(out, "%s[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%u]", separator, b.x, b.y, b.z,
                     b.length, b.width, b.height, b.yaw, b.points);
        separator = ",";
    }
    std::fputs("]}\n", out);
}

int run(const Options& options) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(nullptr, &std::fclose);
    std::FILE* out = stdout;
    if (!options.out.empty()) {
        file.reset(std::fopen(options.out.c_str(), "w"));
        if (file == nullptr) {
            throw std::runtime_error("cannot write " + options.out);
        }
        out = file.get();
    }
    const auto detector = options.cpu ? std::unique_ptr<Detector>(new CpuDetector(options.config))
                                      : std::unique_ptr<Detector>(new GpuDetector(options.config));
    write_settings(out, options);
    bool complete = true;
    for (const std::string& path : options.scans) {
        std::vector<Point4> scan;
        try {
            scan = io::read_boreas_scan(path, kMaxPoints).points;
        } catch (const std::exception& error) {
            std::fprintf(out, "{\"scan\":%s,\"error\":%s}\n", quoted(path).c_str(),
                         quoted(error.what()).c_str());
            complete = false;
            continue;
        }
        const Frame frame = detector->run(scan, !options.points_dir.empty());
        if (frame.status.code == StatusCode::kDevice ||
            frame.status.code == StatusCode::kInvalidArgument) {
            throw std::runtime_error(std::string("detector: ") + to_string(frame.status.code));
        }
        complete = complete && frame.status.ok();
        write_frame(out, path, scan.size(), frame, options.config.ground_patches);
        if (!options.points_dir.empty() && frame.status.ok()) {
            const std::string name = std::filesystem::path(path).stem().string() + ".ply";
            write_labels_ply(std::filesystem::path(options.points_dir) / name, frame.points,
                             frame.labels);
        }
    }
    return complete ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
