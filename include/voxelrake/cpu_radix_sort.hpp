#pragma once
// LSD radix sort on one CPU thread: 8-bit digits, one histogram pass, then one pass for each digit.
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace voxelrake::cpu {

template <class Key>
struct KeyValue {
    Key key;
    std::uint32_t value;
};

// Stable ascending sort by the low key_bits bits. `spare` is temporary memory.
template <class Key>
void radix_sort(std::vector<KeyValue<Key>>& data, std::vector<KeyValue<Key>>& spare,
                std::uint32_t key_bits) {
    constexpr std::uint32_t kDigitBits = 8;
    const Key mask = static_cast<Key>(~Key{0}) >> (sizeof(Key) * 8 - key_bits);
    const std::uint32_t passes = (key_bits + kDigitBits - 1) / kDigitBits;
    const auto digit = [mask](Key key, std::uint32_t pass) {
        return static_cast<std::uint32_t>((key & mask) >> (pass * kDigitBits)) & 0xffU;
    };
    std::array<std::array<std::uint32_t, 256>, sizeof(Key)> positions{};
    for (const auto& item : data) {
        for (std::uint32_t p = 0; p < passes; ++p) {
            ++positions[p][digit(item.key, p)];
        }
    }
    spare.resize(data.size());
    for (std::uint32_t p = 0; p < passes; ++p) {
        std::uint32_t start = 0;
        for (std::uint32_t& slot : positions[p]) {
            start += std::exchange(slot, start);
        }
        for (const auto& item : data) {
            spare[positions[p][digit(item.key, p)]++] = item;
        }
        data.swap(spare);
    }
}

}  // namespace voxelrake::cpu
