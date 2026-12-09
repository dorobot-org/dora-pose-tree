/* Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE. */
#pragma once

#include "dora_pose_tree.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dora_pose_tree {
namespace eigen {

inline Eigen::Vector3d to_eigen_translation(const Pose3& pose) noexcept {
    return Eigen::Vector3d(pose.translation[0], pose.translation[1], pose.translation[2]);
}

inline Eigen::Quaterniond to_eigen_quaternion(const Pose3& pose) noexcept {
    // Eigen::Quaterniond(w, x, y, z) whereas Pose3::rotation is [x, y, z, w].
    return Eigen::Quaterniond(pose.rotation[3], pose.rotation[0], pose.rotation[1],
                              pose.rotation[2]);
}

inline Eigen::Isometry3d to_eigen_isometry(const Pose3& pose) noexcept {
    Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
    iso.linear() = to_eigen_quaternion(pose).normalized().toRotationMatrix();
    iso.translation() = to_eigen_translation(pose);
    return iso;
}

inline Eigen::Matrix4d to_eigen_matrix4(const Pose3& pose) {
    const auto row_major = pose.to_matrix4();
    Eigen::Matrix4d out;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out(r, c) = row_major[static_cast<std::size_t>(r * 4 + c)];
        }
    }
    return out;
}

inline Pose3 from_eigen_isometry(const Eigen::Isometry3d& iso) {
    const Eigen::Vector3d t = iso.translation();
    const Eigen::Quaterniond q(iso.rotation());
    return Pose3{
        {t.x(), t.y(), t.z()},
        {q.x(), q.y(), q.z(), q.w()},
    };
}

inline Eigen::Isometry3d get_isometry(const PoseTree& tree,
                                      FrameId target,
                                      FrameId source,
                                      std::int64_t stamp_ns,
                                      QueryOptions opts = {}) {
    return to_eigen_isometry(tree.get(target, source, stamp_ns, opts));
}

inline Eigen::Isometry3d get_isometry_at_version(const PoseTree& tree,
                                                 FrameId target,
                                                 FrameId source,
                                                 std::int64_t stamp_ns,
                                                 std::uint64_t version,
                                                 QueryOptions opts = {}) {
    return to_eigen_isometry(tree.get_at_version(target, source, stamp_ns, version, opts));
}

inline Eigen::Isometry3d get_latest_isometry(const PoseTree& tree,
                                             FrameId target,
                                             FrameId source) {
    return to_eigen_isometry(tree.get_latest(target, source));
}

inline void transform_points(const PoseTree& tree,
                             FrameId target,
                             FrameId source,
                             std::int64_t stamp_ns,
                             std::vector<Eigen::Vector3d>& points,
                             QueryOptions opts = {}) {
    static_assert(sizeof(Eigen::Vector3d) == 3 * sizeof(double),
                  "Eigen::Vector3d must be tightly packed 3 doubles");
    double* ptr = points.empty() ? nullptr : points.data()->data();
    tree.transform_points_f64(target, source, stamp_ns, ptr, points.size(), opts);
}

}  // namespace eigen
}  // namespace dora_pose_tree
