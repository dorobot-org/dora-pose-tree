/* Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE. */
#pragma once

#include "dora_pose_tree.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dora_pose_tree {

using FrameId = std::uint32_t;

enum class QueryMode : std::uint32_t {
    Interpolate = DPT_QUERY_INTERPOLATE,
    Nearest = DPT_QUERY_NEAREST,
    Previous = DPT_QUERY_PREVIOUS,
    Latest = DPT_QUERY_LATEST,
};

struct QueryOptions {
    QueryMode mode = QueryMode::Interpolate;
    std::optional<std::int64_t> max_extrapolation_ns = std::nullopt;
};

class Error final : public std::runtime_error {
public:
    explicit Error(DptStatus status, const char* context = nullptr)
        : std::runtime_error(build_message(status, context)), status_(status) {}

    DptStatus status() const noexcept { return status_; }

private:
    static std::string build_message(DptStatus status, const char* context) {
        const char* desc = dpt_status_str(status);
        if (context == nullptr || context[0] == '\0') {
            return std::string(desc != nullptr ? desc : "dora-pose-tree error");
        }
        return std::string(context) + ": " + (desc != nullptr ? desc : "dora-pose-tree error");
    }

    DptStatus status_;
};

namespace detail {

inline void check_status(DptStatus status, const char* context) {
    if (status != DPT_OK) {
        throw Error(status, context);
    }
}

inline void ensure_no_interior_nul(const std::string& value, DptStatus err, const char* context) {
    if (value.find('\0') != std::string::npos) {
        throw Error(err, context);
    }
}

inline DptQueryMode to_c_mode(QueryMode mode) noexcept {
    return static_cast<DptQueryMode>(static_cast<std::uint32_t>(mode));
}

inline std::int64_t to_c_extrapolation(const QueryOptions& opts) {
    if (!opts.max_extrapolation_ns.has_value()) {
        return DPT_DEFAULT_EXTRAPOLATION;
    }
    if (*opts.max_extrapolation_ns < 0) {
        throw Error(DPT_ERR_INVALID_ARGUMENT,
                    "QueryOptions::max_extrapolation_ns must be non-negative");
    }
    return *opts.max_extrapolation_ns;
}

template <typename Fn>
inline std::vector<std::uint8_t> encode_with_exact_size(DptPacketKind kind,
                                                        std::size_t count,
                                                        const char* context,
                                                        Fn&& fn) {
    std::size_t required = 0;
    check_status(dpt_encoded_size(kind, count, &required), context);
    std::vector<std::uint8_t> buf(required);
    std::size_t written = 0;
    check_status(fn(buf.data(), buf.size(), &written), context);
    buf.resize(written);
    return buf;
}

}  // namespace detail

struct Config {
    std::size_t max_frames = 256;
    std::size_t max_static_edges = 256;
    std::size_t max_static_history = 8;
    std::size_t max_dynamic_edges = 32;
    std::size_t max_samples_per_edge = 1024;
    std::int64_t default_max_extrapolation_ns = 0;

    static Config defaults() noexcept { return from_c(dpt_config_default()); }

    static Config from_c(const DptConfig& cfg) noexcept {
        return Config{
            cfg.max_frames,
            cfg.max_static_edges,
            cfg.max_static_history,
            cfg.max_dynamic_edges,
            cfg.max_samples_per_edge,
            cfg.default_max_extrapolation_ns,
        };
    }

    DptConfig to_c() const noexcept {
        return DptConfig{
            max_frames,
            max_static_edges,
            max_static_history,
            max_dynamic_edges,
            max_samples_per_edge,
            default_max_extrapolation_ns,
        };
    }
};

struct Pose3 {
    std::array<double, 3> translation{0.0, 0.0, 0.0};
    std::array<double, 4> rotation{0.0, 0.0, 0.0, 1.0};

    constexpr Pose3() noexcept = default;

    constexpr Pose3(std::array<double, 3> translation_xyz,
                    std::array<double, 4> rotation_xyzw) noexcept
        : translation(translation_xyz), rotation(rotation_xyzw) {}

    explicit Pose3(const DptPose3& raw) noexcept
        : translation{raw.translation[0], raw.translation[1], raw.translation[2]},
          rotation{raw.rotation[0], raw.rotation[1], raw.rotation[2], raw.rotation[3]} {}

    DptPose3 to_c() const noexcept {
        return DptPose3{
            {translation[0], translation[1], translation[2]},
            {rotation[0], rotation[1], rotation[2], rotation[3]},
        };
    }

    static constexpr Pose3 identity() noexcept { return Pose3{}; }

    static constexpr Pose3 body_to_optical() noexcept {
        return Pose3{{0.0, 0.0, 0.0}, {-0.5, 0.5, -0.5, 0.5}};
    }

    static Pose3 from_xyz_rpy(std::array<double, 3> xyz, std::array<double, 3> rpy_rad) {
        DptPose3 out{};
        detail::check_status(dpt_pose3_from_xyz_rpy(xyz.data(), rpy_rad.data(), &out),
                             "Pose3::from_xyz_rpy");
        return Pose3(out);
    }

    static Pose3 from_xyz_rpy_deg(std::array<double, 3> xyz, std::array<double, 3> rpy_deg) {
        DptPose3 out{};
        detail::check_status(dpt_pose3_from_xyz_rpy_deg(xyz.data(), rpy_deg.data(), &out),
                             "Pose3::from_xyz_rpy_deg");
        return Pose3(out);
    }

    Pose3 compose(const Pose3& rhs) const {
        const DptPose3 lhs_c = to_c();
        const DptPose3 rhs_c = rhs.to_c();
        DptPose3 out{};
        detail::check_status(dpt_pose3_compose(&lhs_c, &rhs_c, &out), "Pose3::compose");
        return Pose3(out);
    }

    Pose3 operator*(const Pose3& rhs) const { return compose(rhs); }

    Pose3 inverse() const {
        const DptPose3 c = to_c();
        DptPose3 out{};
        detail::check_status(dpt_pose3_inverse(&c, &out), "Pose3::inverse");
        return Pose3(out);
    }

    Pose3 slerp(const Pose3& other, double alpha) const {
        const DptPose3 a_c = to_c();
        const DptPose3 b_c = other.to_c();
        DptPose3 out{};
        detail::check_status(dpt_pose3_slerp(&a_c, &b_c, alpha, &out), "Pose3::slerp");
        return Pose3(out);
    }

    std::array<double, 3> transform_point(std::array<double, 3> point) const {
        const DptPose3 c = to_c();
        std::array<double, 3> out{};
        detail::check_status(dpt_pose3_transform_point(&c, point.data(), out.data()),
                             "Pose3::transform_point");
        return out;
    }

    std::array<double, 16> to_matrix4() const {
        const DptPose3 c = to_c();
        std::array<double, 16> out{};
        detail::check_status(dpt_pose3_to_matrix4(&c, out.data()), "Pose3::to_matrix4");
        return out;
    }
};

struct WireSample {
    std::uint64_t parent_key = 0;
    std::uint64_t child_key = 0;
    std::int64_t stamp_ns = 0;
    Pose3 pose{};

    DptWireSample to_c() const noexcept {
        return DptWireSample{parent_key, child_key, stamp_ns, pose.to_c()};
    }

    static WireSample from_names(const std::string& parent,
                                 const std::string& child,
                                 std::int64_t stamp_ns,
                                 const Pose3& pose) {
        detail::ensure_no_interior_nul(parent, DPT_ERR_INVALID_FRAME_NAME,
                                       "WireSample::from_names(parent)");
        detail::ensure_no_interior_nul(child, DPT_ERR_INVALID_FRAME_NAME,
                                       "WireSample::from_names(child)");
        std::uint64_t p_key = 0;
        std::uint64_t c_key = 0;
        detail::check_status(dpt_frame_key_from_name(parent.c_str(), &p_key),
                             "WireSample::from_names(parent)");
        detail::check_status(dpt_frame_key_from_name(child.c_str(), &c_key),
                             "WireSample::from_names(child)");
        return WireSample{p_key, c_key, stamp_ns, pose};
    }

    static WireSample static_from_names(const std::string& parent,
                                        const std::string& child,
                                        const Pose3& pose) {
        return from_names(parent, child, 0, pose);
    }
};

struct RemoveEdge {
    std::uint64_t parent_key = 0;
    std::uint64_t child_key = 0;

    DptRemoveEdge to_c() const noexcept { return DptRemoveEdge{parent_key, child_key}; }

    static RemoveEdge from_names(const std::string& parent, const std::string& child) {
        detail::ensure_no_interior_nul(parent, DPT_ERR_INVALID_FRAME_NAME,
                                       "RemoveEdge::from_names(parent)");
        detail::ensure_no_interior_nul(child, DPT_ERR_INVALID_FRAME_NAME,
                                       "RemoveEdge::from_names(child)");
        std::uint64_t p_key = 0;
        std::uint64_t c_key = 0;
        detail::check_status(dpt_frame_key_from_name(parent.c_str(), &p_key),
                             "RemoveEdge::from_names(parent)");
        detail::check_status(dpt_frame_key_from_name(child.c_str(), &c_key),
                             "RemoveEdge::from_names(child)");
        return RemoveEdge{p_key, c_key};
    }
};

class PoseTree {
public:
    explicit PoseTree(const Config& config = Config::defaults()) {
        const DptConfig c_cfg = config.to_c();
        DptTree* raw_ptr = nullptr;
        detail::check_status(dpt_tree_new(&c_cfg, &raw_ptr), "PoseTree::PoseTree");
        handle_.reset(raw_ptr);
    }

    PoseTree(const PoseTree&) = delete;
    PoseTree& operator=(const PoseTree&) = delete;

    PoseTree(PoseTree&&) noexcept = default;
    PoseTree& operator=(PoseTree&&) noexcept = default;
    ~PoseTree() = default;

    DptTree* raw() noexcept { return handle_.get(); }
    const DptTree* raw() const noexcept { return handle_.get(); }

    FrameId find_or_create_frame(const std::string& name) {
        detail::ensure_no_interior_nul(name, DPT_ERR_INVALID_FRAME_NAME,
                                       "PoseTree::find_or_create_frame");
        FrameId id = 0;
        detail::check_status(dpt_find_or_create_frame(require_handle(), name.c_str(), &id),
                             "PoseTree::find_or_create_frame");
        return id;
    }

    FrameId frame(const std::string& name) { return find_or_create_frame(name); }

    std::optional<FrameId> find_frame(const std::string& name) const {
        detail::ensure_no_interior_nul(name, DPT_ERR_INVALID_FRAME_NAME, "PoseTree::find_frame");
        FrameId id = 0;
        const DptStatus status = dpt_find_frame(require_handle(), name.c_str(), &id);
        if (status == DPT_OK) {
            return id;
        }
        if (status == DPT_ERR_UNKNOWN_FRAME) {
            return std::nullopt;
        }
        throw Error(status, "PoseTree::find_frame");
    }

    std::uint64_t frame_key(FrameId id) const {
        std::uint64_t key = 0;
        detail::check_status(dpt_frame_key(require_handle(), id, &key), "PoseTree::frame_key");
        return key;
    }

    static std::uint64_t frame_key_from_name(const std::string& name) {
        detail::ensure_no_interior_nul(name, DPT_ERR_INVALID_FRAME_NAME,
                                       "PoseTree::frame_key_from_name");
        std::uint64_t key = 0;
        detail::check_status(dpt_frame_key_from_name(name.c_str(), &key),
                             "PoseTree::frame_key_from_name");
        return key;
    }

    std::string frame_name(FrameId id) const {
        std::array<char, 65> buf{};
        std::size_t len = 0;
        detail::check_status(dpt_frame_name(require_handle(), id, buf.data(), buf.size(), &len),
                             "PoseTree::frame_name");
        return std::string(buf.data(), len);
    }

    std::uint64_t set_dynamic(FrameId parent,
                              FrameId child,
                              std::int64_t stamp_ns,
                              const Pose3& pose) {
        const DptPose3 c_pose = pose.to_c();
        std::uint64_t version = 0;
        detail::check_status(
            dpt_set_dynamic(require_handle(), parent, child, stamp_ns, &c_pose, &version),
            "PoseTree::set_dynamic");
        return version;
    }

    std::uint64_t set(FrameId parent, FrameId child, std::int64_t stamp_ns, const Pose3& pose) {
        return set_dynamic(parent, child, stamp_ns, pose);
    }

    std::uint64_t set_static(FrameId parent, FrameId child, const Pose3& pose) {
        const DptPose3 c_pose = pose.to_c();
        std::uint64_t version = 0;
        detail::check_status(dpt_set_static(require_handle(), parent, child, &c_pose, &version),
                             "PoseTree::set_static");
        return version;
    }

    std::uint64_t remove_edge(FrameId frame_a, FrameId frame_b) {
        std::uint64_t version = 0;
        detail::check_status(dpt_remove_edge(require_handle(), frame_a, frame_b, &version),
                             "PoseTree::remove_edge");
        return version;
    }

    std::uint64_t current_version() const {
        std::uint64_t version = 0;
        detail::check_status(dpt_current_version(require_handle(), &version),
                             "PoseTree::current_version");
        return version;
    }

    Pose3 get(FrameId target,
              FrameId source,
              std::int64_t stamp_ns,
              QueryOptions opts = {}) const {
        DptPose3 out{};
        detail::check_status(dpt_get(require_handle(), target, source, stamp_ns,
                                     detail::to_c_mode(opts.mode),
                                     detail::to_c_extrapolation(opts), &out),
                             "PoseTree::get");
        return Pose3(out);
    }

    Pose3 get_at_version(FrameId target,
                         FrameId source,
                         std::int64_t stamp_ns,
                         std::uint64_t version,
                         QueryOptions opts = {}) const {
        DptPose3 out{};
        detail::check_status(dpt_get_at_version(require_handle(), target, source, stamp_ns, version,
                                                detail::to_c_mode(opts.mode),
                                                detail::to_c_extrapolation(opts), &out),
                             "PoseTree::get_at_version");
        return Pose3(out);
    }

    Pose3 get_latest(FrameId target, FrameId source) const {
        DptPose3 out{};
        detail::check_status(dpt_get_latest(require_handle(), target, source, &out),
                             "PoseTree::get_latest");
        return Pose3(out);
    }

    std::size_t apply_wire_bytes(const std::uint8_t* bytes, std::size_t len) {
        std::size_t applied = 0;
        detail::check_status(dpt_apply_wire_bytes(require_handle(), bytes, len, &applied),
                             "PoseTree::apply_wire_bytes");
        return applied;
    }

    std::size_t apply_wire_bytes(const std::vector<std::uint8_t>& bytes) {
        static const std::uint8_t kEmptyByte = 0;
        const std::uint8_t* ptr = bytes.empty() ? &kEmptyByte : bytes.data();
        return apply_wire_bytes(ptr, bytes.size());
    }

    static std::vector<std::uint8_t> encode_dynamic_batch(const std::vector<WireSample>& samples) {
        return encode_wire_samples(DPT_PACKET_DYNAMIC_BATCH, samples);
    }

    static std::vector<std::uint8_t> encode_static_batch(const std::vector<WireSample>& samples) {
        return encode_wire_samples(DPT_PACKET_STATIC_BATCH, samples);
    }

    static std::vector<std::uint8_t> encode_manifest(const std::vector<std::string>& names) {
        std::vector<const char*> c_names;
        c_names.reserve(names.size());
        for (const auto& name : names) {
            detail::ensure_no_interior_nul(name, DPT_ERR_INVALID_FRAME_NAME,
                                           "PoseTree::encode_manifest");
            c_names.push_back(name.c_str());
        }
        return detail::encode_with_exact_size(
            DPT_PACKET_FRAME_MANIFEST, c_names.size(), "PoseTree::encode_manifest",
            [&](std::uint8_t* out, std::size_t cap, std::size_t* written) {
                return dpt_encode_manifest(c_names.empty() ? nullptr : c_names.data(),
                                           c_names.size(), out, cap, written);
            });
    }

    static std::vector<std::uint8_t> encode_remove_batch(const std::vector<RemoveEdge>& removals) {
        std::vector<DptRemoveEdge> c_removals;
        c_removals.reserve(removals.size());
        for (const auto& r : removals) {
            c_removals.push_back(r.to_c());
        }
        return detail::encode_with_exact_size(
            DPT_PACKET_REMOVE_EDGE_BATCH, c_removals.size(), "PoseTree::encode_remove_batch",
            [&](std::uint8_t* out, std::size_t cap, std::size_t* written) {
                return dpt_encode_remove_batch(c_removals.empty() ? nullptr : c_removals.data(),
                                               c_removals.size(), out, cap, written);
            });
    }

    std::size_t load_frames_yaml(const std::string& path) {
        detail::ensure_no_interior_nul(path, DPT_ERR_INVALID_ARGUMENT,
                                       "PoseTree::load_frames_yaml");
        std::size_t loaded = 0;
        detail::check_status(dpt_load_frames_yaml(require_handle(), path.c_str(), &loaded),
                             "PoseTree::load_frames_yaml");
        return loaded;
    }

    std::size_t load_dora_nav_robot_yaml(const std::string& path) {
        detail::ensure_no_interior_nul(path, DPT_ERR_INVALID_ARGUMENT,
                                       "PoseTree::load_dora_nav_robot_yaml");
        std::size_t loaded = 0;
        detail::check_status(
            dpt_load_dora_nav_robot_yaml(require_handle(), path.c_str(), &loaded),
            "PoseTree::load_dora_nav_robot_yaml");
        return loaded;
    }

    void transform_points_f64(FrameId target,
                              FrameId source,
                              std::int64_t stamp_ns,
                              double* points_xyz,
                              std::size_t point_count,
                              QueryOptions opts = {}) const {
        detail::check_status(
            dpt_transform_points_f64(require_handle(), target, source, stamp_ns,
                                     detail::to_c_mode(opts.mode),
                                     detail::to_c_extrapolation(opts), points_xyz, point_count),
            "PoseTree::transform_points_f64");
    }

    void transform_points_f64(FrameId target,
                              FrameId source,
                              std::int64_t stamp_ns,
                              std::vector<std::array<double, 3>>& points,
                              QueryOptions opts = {}) const {
        double* data = points.empty() ? nullptr : points.data()->data();
        transform_points_f64(target, source, stamp_ns, data, points.size(), opts);
    }

private:
    struct TreeDeleter {
        void operator()(DptTree* ptr) const noexcept { dpt_tree_free(ptr); }
    };

    static std::vector<std::uint8_t> encode_wire_samples(DptPacketKind kind,
                                                         const std::vector<WireSample>& samples) {
        std::vector<DptWireSample> c_samples;
        c_samples.reserve(samples.size());
        for (const auto& s : samples) {
            c_samples.push_back(s.to_c());
        }
        const char* ctx = (kind == DPT_PACKET_DYNAMIC_BATCH) ? "PoseTree::encode_dynamic_batch"
                                                             : "PoseTree::encode_static_batch";
        return detail::encode_with_exact_size(
            kind, c_samples.size(), ctx,
            [&](std::uint8_t* out, std::size_t cap, std::size_t* written) {
                const DptWireSample* ptr = c_samples.empty() ? nullptr : c_samples.data();
                return (kind == DPT_PACKET_DYNAMIC_BATCH)
                           ? dpt_encode_dynamic_batch(ptr, c_samples.size(), out, cap, written)
                           : dpt_encode_static_batch(ptr, c_samples.size(), out, cap, written);
            });
    }

    DptTree* require_handle() {
        if (!handle_) {
            throw Error(DPT_ERR_NULL_POINTER, "PoseTree moved-from handle");
        }
        return handle_.get();
    }

    const DptTree* require_handle() const {
        if (!handle_) {
            throw Error(DPT_ERR_NULL_POINTER, "PoseTree moved-from handle");
        }
        return handle_.get();
    }

    std::unique_ptr<DptTree, TreeDeleter> handle_;
};

}  // namespace dora_pose_tree
