#pragma once
// The decisions of the odometry, on the host. Both backends use this class, so they take the same
// decisions if their sums have the same bits.
//
// Backend has these functions, which return Status:
//   prepare(table, voxels)       deskew, filter and normals of the new scan
//   align(guess, result)         registration to the map
//   align_coarse(guess, result)  registration to a map with large voxels that has only the last
//                                scan of keep()
//   insert(pose), remove_far(position), clear_map()
//   keep(pose)                   stores the new scan for align_coarse
// and map_size().
#include <algorithm>

#include "odometry_math.hpp"

namespace voxelrake::detail {

template <class Backend>
class OdometryFlow {
public:
    Status run(Backend& backend, const OdometryConfig& config, double time,
               OdometryResult& result) {
        result = {};
        Status status = backend.prepare(motion_.table(config.point_time), result.voxels);
        if (!status.ok()) {
            return status;
        }
        result.map_from_sensor = motion_.predict(time);
        const bool first = !motion_.started();
        result.tracked = first;
        if (!first) {
            status = find_pose(backend, config, result);
        }
        if (!status.ok()) {
            return status;
        }
        const bool new_motion = !first && !motion_.has_motion() && result.tracked;
        motion_.update(result.map_from_sensor, time, result.tracked);
        lost_ = result.tracked ? 0 : lost_ + 1;
        if (new_motion) {
            // The scans before this one are distorted, because their motion was not known.
            VoxelStats voxels;
            status = backend.prepare(motion_.table(config.point_time), voxels);
        }
        if (lost_ >= config.max_lost && result.voxels.voxels >= config.registration.min_matches) {
            result.restarted = true;
            lost_ = 0;
        }
        if (status.ok() && (new_motion || result.restarted)) {
            status = backend.clear_map();
        }
        if (status.ok() && (result.tracked || result.restarted)) {
            status = backend.insert(result.map_from_sensor);
            if (status.ok()) {
                status = backend.remove_far(result.map_from_sensor.translation);
            }
            if (status.ok()) {
                status = backend.keep(result.map_from_sensor);
            }
        }
        result.map_voxels = backend.map_size();
        return status;
    }

private:
    // A wrong pose can also be a local minimum. It leaves many points without a near voxel.
    static bool good(const OdometryConfig& config, const RegistrationResult& result) {
        return result.converged && result.misfit <= config.max_misfit;
    }

    Status find_pose(Backend& backend, const OdometryConfig& config, OdometryResult& result) {
        const Pose guess = result.map_from_sensor;
        Status status = backend.align(guess, result.registration);
        result.tracked = good(config, result.registration);
        // Without a known motion, the first guess can be wrong by some metres, and a wrong pose can
        // look good. Then the second search always runs, and the lower misfit wins.
        if (status.ok() && (!result.tracked || !motion_.has_motion())) {
            // Large voxels find a larger motion, but are not accurate. The map then corrects it.
            RegistrationResult coarse;
            RegistrationResult fine;
            status = backend.align_coarse(guess, coarse);
            if (status.ok() && coarse.converged) {
                status = backend.align(coarse.map_from_sensor, fine);
                if (good(config, fine) &&
                    (!result.tracked || fine.misfit < result.registration.misfit)) {
                    result.registration = fine;
                    result.tracked = true;
                    result.coarse = true;
                }
            }
        }
        if (result.tracked) {
            result.map_from_sensor = result.registration.map_from_sensor;
        }
        return status;
    }

    MotionModel motion_;
    std::uint32_t lost_ = 0;
};

}  // namespace voxelrake::detail
