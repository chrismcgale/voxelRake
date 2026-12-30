#pragma once
// A map with closed loops, from the output of the odometry.
//
// 1. After each `keyframe_distance` metres, the filtered scan becomes a keyframe.
// 2. A PlaceFinder looks for earlier keyframes that look the same.
// 3. The registration aligns the keyframe with a local map around the candidate, first with large
//    voxels and then with small voxels. A large misfit rejects the candidate.
// 4. A loop needs a second loop from another keyframe that agrees with it. One wrong loop alone
// thus
//    does not change the map. The idea is from Mangelson et al., "Pairwise Consistent Measurement
//    Set Maximization for Robust Multi-Robot Map Merging", ICRA 2018.
// 5. The pose graph moves the keyframes. Its robust weights can still switch off a loop.
//
// A new drive, or a restart of the odometry, starts a new part with an unknown position. The first
// loops to another part connect the two parts.
//
// The mapper works on the host. Only the registration can use the device: see Aligner.
#include <functional>
#include <span>
#include <vector>

#include "voxelrake/place_finder.hpp"
#include "voxelrake/pose_graph.hpp"
#include "voxelrake/registration.hpp"

namespace voxelrake {

struct CloudView {
    std::span<const Point4> points;  // in the sensor frame
    std::span<const Point4> normals;
    Pose map_from_sensor;
};

// Aligns `cloud` with a map of the clouds in `target`. The pose of `cloud` is the first guess.
using Aligner =
    std::function<Status(std::span<const CloudView> target, const CloudView& cloud,
                         const MapConfig& map, const RegistrationConfig&, RegistrationResult&)>;

// The limits max_place_distance and max_misfit come from two Boreas drives, one in sun and one in
// snow, with a sensor of 128 beams. In these drives, the smallest misfit of a wrong place was 0.25.
// Another sensor can need other limits.
struct MapperConfig {
    double keyframe_distance = 5.0;  // metres
    PlaceConfig place{};
    double max_place_distance = 0.4;    // see PlaceCandidate
    std::uint32_t max_candidates = 3;   // for each keyframe and each drive
    double min_path = 50.0;             // metres along the path between the two ends of a loop
    std::uint32_t local_keyframes = 3;  // on each side of the candidate, in the local map
    float coarse_leaf = 4.0F;           // metres
    MapConfig map{};
    RegistrationConfig registration{};
    double max_misfit = 0.24;  // see RegistrationResult
    // Two loops agree if they are near each other along both paths, and the difference is small.
    double agree_path = 50.0;        // metres
    double agree_translation = 1.0;  // metres
    double agree_rotation = 0.035;   // radians
    // Sigmas of the edges.
    double step_rotation = 0.001, step_translation = 0.02;  // between two keyframes
    double loop_rotation = 0.005, loop_translation = 0.2;
};

struct Loop {
    std::uint32_t from, to;  // keyframes: from is the earlier keyframe
    Pose from_to;
    double place_distance;  // of the PlaceFinder
    double misfit;
    bool aligned;  // the registration accepts it
    bool used;     // another loop agrees, so it is in the pose graph
};

struct Keyframe {
    std::uint32_t scan;  // number of the call of add
    std::uint32_t part;  // keyframes with the same number have known positions to each other
    double path;         // metres along the path of its drive
    std::vector<Point4> points, normals;
};

class Mapper {
public:
    // Without an aligner, the registration runs on the CPU.
    explicit Mapper(const MapperConfig& config = {}, Aligner aligner = {});

    // The points and normals of the odometry, in the sensor frame, and its pose. `new_part`: the
    // pose has no relation to the pose before. Always true for the first scan.
    Status add(std::span<const Point4> points, std::span<const Point4> normals,
               const Pose& odometry_pose, bool new_part = false);

    std::span<const Keyframe> keyframes() const { return keyframes_; }
    std::span<const Pose> keyframe_poses() const { return graph_.poses(); }
    std::span<const Loop> loops() const { return loops_; }  // all that the registration checked
    double weight(const Loop& loop) const;                  // in the pose graph, 0 to 1

    struct ScanPose {
        std::uint32_t part;
        Pose map_from_sensor;
    };
    std::vector<ScanPose> scan_poses() const;  // one for each call of add
    ScanPose last_scan_pose() const;           // there must be a scan

    // One point for each occupied voxel of a part, in the map frame: the first keyframe of the part
    // with the smallest number. w is the number of keyframes that saw the voxel.
    std::vector<Point4> map_points(float leaf, std::uint32_t part = 0,
                                   std::uint32_t min_keyframes = 1) const;

private:
    Status search(std::uint32_t keyframe);
    Status check(const PlaceCandidate& candidate, std::uint32_t keyframe);
    bool agree(const Loop& a, const Loop& b) const;
    void use(Loop& loop);
    GraphEdge edge(const Loop& loop) const;

    struct Scan {
        std::uint32_t keyframe;
        Pose keyframe_from_scan;
    };
    ScanPose pose_of(const Scan& scan) const;

    MapperConfig config_;
    Aligner aligner_;
    PlaceFinder places_;
    PoseGraph graph_;
    std::vector<Keyframe> keyframes_;
    std::vector<Pose> odometry_;         // of each keyframe
    std::vector<std::uint32_t> drives_;  // of each keyframe: this number never changes
    std::vector<Scan> scans_;
    std::vector<Loop> loops_;
    double path_ = 0;
    Pose last_;
};

namespace cpu {
Status align_clouds(std::span<const CloudView> target, const CloudView& cloud, const MapConfig& map,
                    const RegistrationConfig& config, RegistrationResult& result);
}

}  // namespace voxelrake
