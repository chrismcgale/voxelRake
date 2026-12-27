#pragma once
// Reads the state of the machine through NVML and sysfs. It changes no setting.
#include <cstdint>
#include <string>

struct GpuState {
    int performance_state = -1;  // P0 is the fastest
    unsigned sm_mhz = 0;
    unsigned memory_mhz = 0;
    unsigned temperature_c = 0;
    unsigned power_mw = 0;
    unsigned pcie_generation = 0;
    unsigned long long clock_event_reasons = 0;  // bit mask from nvml.h
};

class Machine {
public:
    Machine();
    ~Machine();
    Machine(const Machine&) = delete;
    Machine& operator=(const Machine&) = delete;

    GpuState gpu_state() const;
    std::string static_json() const;  // GPU, driver, CPU and compilers; no host name

private:
    void* device_ = nullptr;
};

std::string to_json(const GpuState& state);
std::string load_json();  // load average, power source and platform profile
