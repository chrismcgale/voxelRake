#include "machine.hpp"

#include <nvml.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

nvmlDevice_t handle(void* device) { return static_cast<nvmlDevice_t>(device); }

std::string first_line(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);
    return line;
}

std::string cpu_name() {
    std::ifstream file("/proc/cpuinfo");
    for (std::string line; std::getline(file, line);) {
        if (line.starts_with("model name")) {
            return line.substr(line.find(':') + 2);
        }
    }
    return "unknown";
}

std::string power_source() {
    std::error_code error;
    for (const auto& entry :
         std::filesystem::directory_iterator("/sys/class/power_supply", error)) {
        if (first_line(entry.path() / "type") == "Mains") {
            return first_line(entry.path() / "online") == "1" ? "AC" : "battery";
        }
    }
    return "unknown";
}

}  // namespace

Machine::Machine() {
    nvmlDevice_t device = nullptr;
    if (nvmlInit_v2() != NVML_SUCCESS ||
        nvmlDeviceGetHandleByIndex_v2(0, &device) != NVML_SUCCESS) {
        throw std::runtime_error("NVML is not available");
    }
    device_ = device;
}

Machine::~Machine() { nvmlShutdown(); }

GpuState Machine::gpu_state() const {
    GpuState s;
    nvmlPstates_t state = NVML_PSTATE_UNKNOWN;
    nvmlDeviceGetPerformanceState(handle(device_), &state);
    s.performance_state = static_cast<int>(state);
    nvmlDeviceGetClockInfo(handle(device_), NVML_CLOCK_SM, &s.sm_mhz);
    nvmlDeviceGetClockInfo(handle(device_), NVML_CLOCK_MEM, &s.memory_mhz);
    nvmlTemperature_t temperature{nvmlTemperature_v1, NVML_TEMPERATURE_GPU, 0};
    if (nvmlDeviceGetTemperatureV(handle(device_), &temperature) == NVML_SUCCESS) {
        s.temperature_c = static_cast<unsigned>(temperature.temperature);
    }
    nvmlDeviceGetPowerUsage(handle(device_), &s.power_mw);
    nvmlDeviceGetCurrPcieLinkGeneration(handle(device_), &s.pcie_generation);
    nvmlDeviceGetCurrentClocksEventReasons(handle(device_), &s.clock_event_reasons);
    return s;
}

std::string Machine::static_json() const {
    std::array<char, 96> name{};
    std::array<char, 96> driver{};
    nvmlDeviceGetName(handle(device_), name.data(), name.size());
    nvmlSystemGetDriverVersion(driver.data(), driver.size());
    std::ostringstream out;
    out << "{\"gpu\":\"" << name.data() << "\",\"driver\":\"" << driver.data() << "\",\"nvcc\":\""
        << NVCC_VERSION << "\",\"gpu_architectures\":\"" << GPU_ARCHITECTURES
        << "\",\"host_compiler\":\"" << __VERSION__ << "\",\"cpu\":\"" << cpu_name() << "\"}";
    return out.str();
}

std::string to_json(const GpuState& s) {
    std::ostringstream out;
    out << "{\"pstate\":" << s.performance_state << ",\"sm_mhz\":" << s.sm_mhz
        << ",\"memory_mhz\":" << s.memory_mhz << ",\"temperature_c\":" << s.temperature_c
        << ",\"power_mw\":" << s.power_mw << ",\"pcie_generation\":" << s.pcie_generation
        << ",\"clock_event_reasons\":" << s.clock_event_reasons << '}';
    return out.str();
}

std::string load_json() {
    double load = 0;
    std::ifstream("/proc/loadavg") >> load;
    std::ostringstream out;
    out << "{\"load_average_1min\":" << load << ",\"power_source\":\"" << power_source()
        << "\",\"platform_profile\":\"" << first_line("/sys/firmware/acpi/platform_profile")
        << "\"}";
    return out.str();
}
