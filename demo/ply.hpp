#pragma once
// Writes binary PLY files, which MeshLab, CloudCompare and Blender can open.
#include <cstdint>
#include <filesystem>
#include <span>

#include "voxelrake/voxel_key.hpp"

void write_points_ply(const std::filesystem::path& path, std::span<const voxelrake::Point4> points);

// For each voxel: centroid x, y, z [m], number of points, and cell cx, cy, cz.
void write_voxels_ply(const std::filesystem::path& path,
                      std::span<const voxelrake::Point4> centroids,
                      std::span<const std::uint32_t> counts, std::span<const std::uint64_t> keys,
                      std::uint32_t axis_bits);
