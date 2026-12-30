// Times one operation in one load mode and writes one JSON object to the standard output.
//
// Each run gives two times:
//   wall_us  steady_clock around the launch and the wait for the stream
//   gpu_us   between two CUDA events on the stream, before and after the work. The first event gets
//            its time when the GPU starts to process the stream, so this excludes the wake-up.
// With --samples, each run also has:
//   start_ms   start of the run, from the start of the first run after the warm-up
//   launch_us  part of wall_us in which the host launches the work. The voxel filter waits for its
//              count before it returns, so its launch_us contains that wait.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "boreas.hpp"
#include "machine.hpp"
#include "operations.hpp"
#include "synthetic.hpp"
#include "voxelrake/buffer.hpp"
#include "voxelrake/primitives.hpp"

using namespace voxelrake;
using Clock = std::chrono::steady_clock;

namespace {

// The other operations use random values.
bool uses_scan(const std::string& operation) {
    return operation == "voxel" || operation == "detect" || operation == "ground" ||
           operation == "clusters" || operation == "boxes";
}

struct Options {
    OperationConfig operation{.operation = "voxel", .implementation = "native"};
    std::string scan;
    double period_ms = 0;        // 0: tight loop
    double jitter_ms = 0;        // adds a uniform random delay from 0 to this value to each frame
    std::uint32_t warmup = 100;  // runs in the same load mode, not in the result
    std::uint32_t runs = 400;
    std::string wait = "spin";  // how the CUDA driver waits: spin, yield or block
    std::string gap = "sleep";  // what the host does between two frames: sleep or spin
    double keepalive_ms = 0;    // > 0: start a very small kernel at this interval in the gap
    bool probe = false;         // read the GPU state before and after each run
    bool samples = false;       // write each time, not only the percentiles
};

struct Sample {
    double wall_us;
    double gpu_us;
    double start_ms;
    double launch_us;
    GpuState before, after;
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
    "bench --op scan|reduce|compact|sort32|sort64|voxel|detect|ground|clusters|boxes --impl "
    "native|cub|cpu\n"
    "      [--n N] [--key-bits B]                       input of the primitives\n"
    "      [--scan file.bin] [--leaf M] [--axis-bits B] [--transfers]   voxel and detector\n"
    "      [--period-ms P]      0 for a tight loop (default), 100 for a 10 Hz sensor\n"
    "      [--jitter-ms J]      random phase of each frame, to avoid aliasing with the driver\n"
    "      [--warmup N] [--runs N] [--samples] [--probe]\n"
    "      [--wait spin|yield|block] [--gap sleep|spin] [--keepalive-ms K]\n";

Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        const auto value = [&]() -> std::string_view {
            if (i + 1 >= argc) {
                throw std::invalid_argument(kUsage);
            }
            return argv[++i];
        };
        if (name == "--op") {
            o.operation.operation = value();
        } else if (name == "--impl") {
            o.operation.implementation = value();
        } else if (name == "--n") {
            o.operation.n = parse_number<std::uint32_t>(value());
        } else if (name == "--key-bits") {
            o.operation.key_bits = parse_number<std::uint32_t>(value());
        } else if (name == "--scan") {
            o.scan = value();
        } else if (name == "--leaf") {
            o.operation.voxel.leaf = parse_number<float>(value());
        } else if (name == "--axis-bits") {
            o.operation.voxel.axis_bits = parse_number<std::uint32_t>(value());
        } else if (name == "--transfers") {
            o.operation.transfers = true;
        } else if (name == "--period-ms") {
            o.period_ms = parse_number<double>(value());
        } else if (name == "--jitter-ms") {
            o.jitter_ms = parse_number<double>(value());
        } else if (name == "--warmup") {
            o.warmup = parse_number<std::uint32_t>(value());
        } else if (name == "--runs") {
            o.runs = std::max(parse_number<std::uint32_t>(value()), 1U);
        } else if (name == "--wait") {
            o.wait = value();
        } else if (name == "--gap") {
            o.gap = value();
        } else if (name == "--keepalive-ms") {
            o.keepalive_ms = parse_number<double>(value());
        } else if (name == "--probe") {
            o.probe = true;
        } else if (name == "--samples") {
            o.samples = true;
        } else {
            throw std::invalid_argument(kUsage);
        }
    }
    if ((o.wait != "spin" && o.wait != "yield" && o.wait != "block") ||
        (o.gap != "sleep" && o.gap != "spin")) {
        throw std::invalid_argument(kUsage);
    }
    return o;
}

// A one-element scan: the smallest work that uses the same path as a frame.
class KeepAlive {
public:
    KeepAlive() : value_(1), workspace_(1) {}
    void run() const {
        const Status status =
            inclusive_scan(value_.span(), value_.span(), workspace_, stream_.get());
        if (!status.ok()) {
            throw std::runtime_error("the keep-alive kernel failed");
        }
        stream_.wait();
    }

private:
    Stream stream_;
    DeviceBuffer<std::uint32_t> value_;
    ScanWorkspace workspace_;
};

void wait_until(Clock::time_point deadline, const Options& options, const KeepAlive& keepalive) {
    const auto pause_until = [&](Clock::time_point t) {
        if (options.gap == "sleep") {
            std::this_thread::sleep_until(t);
        }
        while (Clock::now() < t) {
        }
    };
    if (options.keepalive_ms > 0) {
        const auto step = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double, std::milli>(options.keepalive_ms));
        for (auto t = Clock::now() + step; t < deadline; t += step) {
            pause_until(t);
            keepalive.run();
        }
    }
    pause_until(deadline);
}

std::vector<Sample> measure(Operation& operation, const Options& options, const Machine& machine) {
    const Stream stream;
    const KeepAlive keepalive;
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    detail::require_cuda(cudaEventCreate(&begin), "create an event");
    detail::require_cuda(cudaEventCreate(&end), "create an event");

    std::vector<Sample> samples;
    samples.reserve(options.runs);
    const auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(options.period_ms));
    Clock::time_point next = Clock::now() + period;
    Clock::time_point first_start = next;
    std::mt19937_64 random(1);
    std::uniform_real_distribution<double> jitter(0.0, options.jitter_ms);
    for (std::uint32_t i = 0; i < options.warmup + options.runs; ++i) {
        if (options.period_ms > 0) {
            const std::chrono::duration<double, std::milli> delay(jitter(random));
            wait_until(next + std::chrono::duration_cast<Clock::duration>(delay), options,
                       keepalive);
            next += period;
        }
        Sample sample{};
        if (options.probe) {
            sample.before = machine.gpu_state();
        }
        const auto start = Clock::now();
        if (i == options.warmup) {
            first_start = start;
        }
        sample.start_ms = std::chrono::duration<double, std::milli>(start - first_start).count();
        if (operation.on_device()) {
            cudaEventRecord(begin, stream.get());
            operation.run(stream.get());
            cudaEventRecord(end, stream.get());
            sample.launch_us =
                std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            stream.wait();
        } else {
            operation.run(nullptr);
        }
        sample.wall_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (options.probe) {
            sample.after = machine.gpu_state();
        }
        if (operation.on_device()) {
            float milliseconds = 0;
            detail::require_cuda(cudaEventElapsedTime(&milliseconds, begin, end),
                                 "read the events");
            sample.gpu_us = 1000.0 * milliseconds;
        }
        if (i >= options.warmup) {
            samples.push_back(sample);
        }
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return samples;
}

// Nearest-rank percentile: the smallest sample that is not smaller than p of all samples.
double percentile(const std::vector<double>& sorted, double p) {
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(sorted.size())));
    return sorted[std::max<std::size_t>(rank, 1) - 1];
}

std::string summary_json(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    std::ostringstream out;
    out << "{\"p50\":" << percentile(values, 0.50) << ",\"p90\":" << percentile(values, 0.90)
        << ",\"p99\":" << percentile(values, 0.99) << ",\"max\":" << values.back()
        << ",\"min\":" << values.front() << '}';
    return out.str();
}

std::vector<double> column(const std::vector<Sample>& samples, double Sample::* field) {
    std::vector<double> values;
    for (const Sample& s : samples) {
        values.push_back(s.*field);
    }
    return values;
}

template <class T, class Write>
void write_array(std::ostream& out, const std::vector<T>& items, Write write) {
    out << '[';
    for (std::size_t i = 0; i < items.size(); ++i) {
        out << (i == 0 ? "" : ",");
        write(items[i]);
    }
    out << ']';
}

void run(const Options& options) {
    unsigned flags = cudaDeviceScheduleSpin;
    if (options.wait == "yield") {
        flags = cudaDeviceScheduleYield;
    } else if (options.wait == "block") {
        flags = cudaDeviceScheduleBlockingSync;
    }
    detail::require_cuda(cudaSetDeviceFlags(flags), "set the wait mode");

    std::vector<Point4> points;
    if (uses_scan(options.operation.operation)) {
        points = options.scan.empty() ? io::make_synthetic_scan({})
                                      : io::read_boreas_scan(options.scan, 2'000'000).points;
    }
    const std::size_t n = points.empty() ? options.operation.n : points.size();

    const Machine machine;
    const std::string load = load_json();
    const GpuState state_before = machine.gpu_state();
    const auto operation = make_operation(options.operation, points);
    const std::vector<Sample> samples = measure(*operation, options, machine);
    const GpuState state_after = machine.gpu_state();

    std::ostream& out = std::cout;
    const auto& op = options.operation;
    out << "{\"operation\":\"" << op.operation << "\",\"implementation\":\"" << op.implementation
        << "\",\"n\":" << n << ",\"key_bits\":" << op.key_bits;
    if (uses_scan(op.operation)) {
        out << ",\"input\":\"" << (options.scan.empty() ? "synthetic" : "boreas")
            << "\",\"leaf_m\":" << op.voxel.leaf << ",\"axis_bits\":" << op.voxel.axis_bits
            << (op.operation == "voxel" ? ",\"voxels\":" : ",\"clusters\":") << operation->result()
            << ",\"transfers\":" << (op.transfers ? "true" : "false");
    }
    out << ",\"period_ms\":" << options.period_ms << ",\"jitter_ms\":" << options.jitter_ms
        << ",\"warmup\":" << options.warmup << ",\"runs\":" << options.runs << ",\"wait\":\""
        << options.wait << "\",\"gap\":\"" << options.gap
        << "\",\"keepalive_ms\":" << options.keepalive_ms
        << ",\"wall_us\":" << summary_json(column(samples, &Sample::wall_us));
    if (operation->on_device()) {
        out << ",\"gpu_us\":" << summary_json(column(samples, &Sample::gpu_us));
    }
    out << ",\"machine\":" << machine.static_json() << ",\"load\":" << load
        << ",\"gpu_before\":" << to_json(state_before) << ",\"gpu_after\":" << to_json(state_after);
    if (options.samples) {
        const auto write_column = [&](const char* name, double Sample::* field) {
            out << ",\"" << name << "\":";
            write_array(out, samples, [&](const Sample& s) { out << s.*field; });
        };
        write_column("wall_samples_us", &Sample::wall_us);
        write_column("gpu_samples_us", &Sample::gpu_us);
        write_column("launch_samples_us", &Sample::launch_us);
        write_column("start_samples_ms", &Sample::start_ms);
    }
    if (options.probe) {
        out << ",\"probe_before\":";
        write_array(out, samples, [&](const Sample& s) { out << to_json(s.before); });
        out << ",\"probe_after\":";
        write_array(out, samples, [&](const Sample& s) { out << to_json(s.after); });
    }
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse_options(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
