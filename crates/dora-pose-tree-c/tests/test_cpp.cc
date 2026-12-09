#include "dora_pose_tree.h"
#include "dora_pose_tree.hpp"
#ifdef DPT_TEST_EIGEN
#include "dora_pose_tree_eigen.hpp"
#endif

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define DPT_GETPID _getpid
#else
#include <unistd.h>
#define DPT_GETPID getpid
#endif

namespace {

constexpr double kTol = 1e-12;

void assert_vec3_close(const double a[3], const double b[3], double tol = kTol) {
    for (int i = 0; i < 3; ++i) {
        const double diff = std::abs(a[i] - b[i]);
        if (diff > tol) {
            std::fprintf(stderr, "vec3 mismatch at [%d]: %.17g vs %.17g (diff=%.3e, tol=%.3e)\n",
                         i, a[i], b[i], diff, tol);
            std::abort();
        }
    }
}

void assert_pose_close(const DptPose3& a, const DptPose3& b, double tol = kTol) {
    assert_vec3_close(a.translation, b.translation, tol);
    const double dot = a.rotation[0] * b.rotation[0] + a.rotation[1] * b.rotation[1] +
                       a.rotation[2] * b.rotation[2] + a.rotation[3] * b.rotation[3];
    const double sign = (dot < 0.0) ? -1.0 : 1.0;
    for (int i = 0; i < 4; ++i) {
        const double diff = std::abs(a.rotation[i] - sign * b.rotation[i]);
        if (diff > tol) {
            std::fprintf(stderr,
                         "quat mismatch at [%d]: [%.17g, %.17g, %.17g, %.17g] vs "
                         "[%.17g, %.17g, %.17g, %.17g] (diff=%.3e, tol=%.3e)\n",
                         i, a.rotation[0], a.rotation[1], a.rotation[2], a.rotation[3],
                         b.rotation[0], b.rotation[1], b.rotation[2], b.rotation[3], diff, tol);
            std::abort();
        }
    }
}

std::string make_temp_yaml_path(const char* tag) {
    return "/tmp/dora_pose_tree_c_" + std::string(tag) + "_" +
           std::to_string(static_cast<long long>(DPT_GETPID())) + ".yaml";
}

void write_text_file(const std::string& path, const std::string& contents) {
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    assert(out.is_open());
    out << contents;
    out.close();
    assert(out.good());
}

void test_review_focus_5_null_utf8_and_buffers() {
    const DptConfig cfg = dpt_config_default();
    assert(cfg.max_frames == 256);
    assert(cfg.max_static_edges == 256);
    assert(cfg.max_static_history == 8);
    assert(cfg.max_dynamic_edges == 32);
    assert(cfg.max_samples_per_edge == 1024);
    assert(cfg.default_max_extrapolation_ns == 0);

    // Safe no-op free on nullptr
    dpt_tree_free(nullptr);

    DptTree* tree = nullptr;
    assert(dpt_tree_new(nullptr, &tree) == DPT_ERR_NULL_POINTER);
    assert(dpt_tree_new(&cfg, nullptr) == DPT_ERR_NULL_POINTER);

    DptConfig bad_cfg = cfg;
    bad_cfg.max_frames = 0;
    assert(dpt_tree_new(&bad_cfg, &tree) == DPT_ERR_INVALID_ARGUMENT);
    assert(tree == nullptr);

    DptConfig neg_extrap_cfg = cfg;
    neg_extrap_cfg.default_max_extrapolation_ns = -1;
    assert(dpt_tree_new(&neg_extrap_cfg, &tree) == DPT_ERR_INVALID_ARGUMENT);
    assert(tree == nullptr);
    neg_extrap_cfg.default_max_extrapolation_ns = -500;
    assert(dpt_tree_new(&neg_extrap_cfg, &tree) == DPT_ERR_INVALID_ARGUMENT);
    assert(tree == nullptr);

    assert(dpt_tree_new(&cfg, &tree) == DPT_OK);
    assert(tree != nullptr);

    uint32_t id = 0;
    uint64_t key = 0;
    uint64_t ver = 0;
    size_t len = 0;
    DptPose3 pose = dpt_pose3_identity();
    char name_buf[128]{};
    uint8_t wire_buf[512]{};

    // Null pointer checks across frame & tree functions
    assert(dpt_find_or_create_frame(nullptr, "map", &id) == DPT_ERR_NULL_POINTER);
    assert(dpt_find_or_create_frame(tree, nullptr, &id) == DPT_ERR_NULL_POINTER);
    assert(dpt_find_or_create_frame(tree, "map", nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_find_frame(nullptr, "map", &id) == DPT_ERR_NULL_POINTER);
    assert(dpt_find_frame(tree, nullptr, &id) == DPT_ERR_NULL_POINTER);
    assert(dpt_find_frame(tree, "map", nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_frame_key(nullptr, 0, &key) == DPT_ERR_NULL_POINTER);
    assert(dpt_frame_key(tree, 0, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_frame_key_from_name(nullptr, &key) == DPT_ERR_NULL_POINTER);
    assert(dpt_frame_key_from_name("map", nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_frame_name(nullptr, 0, name_buf, sizeof(name_buf), &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_frame_name(tree, 0, nullptr, sizeof(name_buf), &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_frame_name(tree, 0, name_buf, sizeof(name_buf), nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_set_dynamic(nullptr, 0, 1, 100, &pose, &ver) == DPT_ERR_NULL_POINTER);
    assert(dpt_set_dynamic(tree, 0, 1, 100, nullptr, &ver) == DPT_ERR_NULL_POINTER);

    assert(dpt_set_static(nullptr, 0, 1, &pose, &ver) == DPT_ERR_NULL_POINTER);
    assert(dpt_set_static(tree, 0, 1, nullptr, &ver) == DPT_ERR_NULL_POINTER);

    assert(dpt_remove_edge(nullptr, 0, 1, &ver) == DPT_ERR_NULL_POINTER);

    assert(dpt_current_version(nullptr, &ver) == DPT_ERR_NULL_POINTER);
    assert(dpt_current_version(tree, nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_get(nullptr, 0, 1, 0, DPT_QUERY_INTERPOLATE, -1, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_get(tree, 0, 1, 0, DPT_QUERY_INTERPOLATE, -1, nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_get_at_version(nullptr, 0, 1, 0, 0, DPT_QUERY_INTERPOLATE, -1, &pose) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_get_at_version(tree, 0, 1, 0, 0, DPT_QUERY_INTERPOLATE, -1, nullptr) ==
           DPT_ERR_NULL_POINTER);

    assert(dpt_get_latest(nullptr, 0, 1, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_get_latest(tree, 0, 1, nullptr) == DPT_ERR_NULL_POINTER);

    assert(dpt_apply_wire_bytes(nullptr, wire_buf, 16, &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_apply_wire_bytes(tree, nullptr, 16, &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_apply_wire_bytes(tree, nullptr, 0, &len) == DPT_ERR_NULL_POINTER);

    assert(dpt_encoded_size(DPT_PACKET_DYNAMIC_BATCH, 1, nullptr) == DPT_ERR_NULL_POINTER);

    const DptWireSample sample{1, 2, 100, dpt_pose3_identity()};
    assert(dpt_encode_dynamic_batch(nullptr, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_dynamic_batch(&sample, 1, nullptr, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_dynamic_batch(&sample, 1, wire_buf, sizeof(wire_buf), nullptr) ==
           DPT_ERR_NULL_POINTER);

    assert(dpt_encode_static_batch(nullptr, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_static_batch(&sample, 1, nullptr, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_static_batch(&sample, 1, wire_buf, sizeof(wire_buf), nullptr) ==
           DPT_ERR_NULL_POINTER);

    const char* valid_names[1] = {"map"};
    const char* null_elem_names[1] = {nullptr};
    assert(dpt_encode_manifest(nullptr, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_manifest(null_elem_names, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_manifest(valid_names, 1, nullptr, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_manifest(valid_names, 1, wire_buf, sizeof(wire_buf), nullptr) ==
           DPT_ERR_NULL_POINTER);

    const DptRemoveEdge rem{1, 2};
    assert(dpt_encode_remove_batch(nullptr, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_remove_batch(&rem, 1, nullptr, sizeof(wire_buf), &len) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_encode_remove_batch(&rem, 1, wire_buf, sizeof(wire_buf), nullptr) ==
           DPT_ERR_NULL_POINTER);

    assert(dpt_load_frames_yaml(nullptr, "/tmp/none.yaml", &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_load_frames_yaml(tree, nullptr, &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_load_dora_nav_robot_yaml(nullptr, "/tmp/none.yaml", &len) == DPT_ERR_NULL_POINTER);
    assert(dpt_load_dora_nav_robot_yaml(tree, nullptr, &len) == DPT_ERR_NULL_POINTER);

    double pts[3] = {1.0, 2.0, 3.0};
    assert(dpt_transform_points_f64(nullptr, 0, 0, 0, DPT_QUERY_INTERPOLATE, -1, pts, 1) ==
           DPT_ERR_NULL_POINTER);
    assert(dpt_transform_points_f64(tree, 0, 0, 0, DPT_QUERY_INTERPOLATE, -1, nullptr, 1) ==
           DPT_ERR_NULL_POINTER);

    const double xyz[3] = {0.0, 0.0, 0.0};
    const double rpy[3] = {0.0, 0.0, 0.0};
    double mat[16]{};
    double out_pt[3]{};
    assert(dpt_pose3_from_xyz_rpy(nullptr, rpy, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_from_xyz_rpy(xyz, nullptr, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_from_xyz_rpy(xyz, rpy, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_from_xyz_rpy_deg(nullptr, rpy, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_compose(nullptr, &pose, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_compose(&pose, nullptr, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_compose(&pose, &pose, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_inverse(nullptr, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_inverse(&pose, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_slerp(nullptr, &pose, 0.5, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_slerp(&pose, nullptr, 0.5, &pose) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_slerp(&pose, &pose, 0.5, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_transform_point(nullptr, xyz, out_pt) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_transform_point(&pose, nullptr, out_pt) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_transform_point(&pose, xyz, nullptr) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_to_matrix4(nullptr, mat) == DPT_ERR_NULL_POINTER);
    assert(dpt_pose3_to_matrix4(&pose, nullptr) == DPT_ERR_NULL_POINTER);

    // Invalid UTF-8 checks
    const char invalid_utf8[] = {'b', 'a', 'd', '\xff', '\xfe', '\x00'};
    const char* bad_utf8_names[1] = {invalid_utf8};
    assert(dpt_find_or_create_frame(tree, invalid_utf8, &id) == DPT_ERR_INVALID_UTF8);
    assert(dpt_find_frame(tree, invalid_utf8, &id) == DPT_ERR_INVALID_UTF8);
    assert(dpt_frame_key_from_name(invalid_utf8, &key) == DPT_ERR_INVALID_UTF8);
    assert(dpt_encode_manifest(bad_utf8_names, 1, wire_buf, sizeof(wire_buf), &len) ==
           DPT_ERR_INVALID_UTF8);
    assert(dpt_load_frames_yaml(tree, invalid_utf8, &len) == DPT_ERR_INVALID_UTF8);
    assert(dpt_load_dora_nav_robot_yaml(tree, invalid_utf8, &len) == DPT_ERR_INVALID_UTF8);

    // Empty / oversized frame names
    const std::string too_long(65, 'a');
    assert(dpt_find_or_create_frame(tree, "", &id) == DPT_ERR_INVALID_FRAME_NAME);
    assert(dpt_find_or_create_frame(tree, too_long.c_str(), &id) == DPT_ERR_INVALID_FRAME_NAME);

    // Undersized output buffers return DPT_ERR_BUFFER_TOO_SMALL and report required bytes
    assert(dpt_encode_dynamic_batch(&sample, 1, wire_buf, 95, &len) == DPT_ERR_BUFFER_TOO_SMALL);
    assert(len == 96);
    assert(dpt_encode_static_batch(&sample, 1, wire_buf, 16, &len) == DPT_ERR_BUFFER_TOO_SMALL);
    assert(len == 96);
    const char* two_names[2] = {"map", "odom"};
    assert(dpt_encode_manifest(two_names, 2, wire_buf, 175, &len) == DPT_ERR_BUFFER_TOO_SMALL);
    assert(len == 176);
    const DptRemoveEdge two_rems[2] = {{1, 2}, {2, 3}};
    assert(dpt_encode_remove_batch(two_rems, 2, wire_buf, 47, &len) == DPT_ERR_BUFFER_TOO_SMALL);
    assert(len == 48);

    uint32_t map_id = 0;
    assert(dpt_find_or_create_frame(tree, "map", &map_id) == DPT_OK);
    assert(dpt_frame_name(tree, map_id, name_buf, 3, &len) == DPT_ERR_BUFFER_TOO_SMALL);
    assert(len == 4);
    assert(dpt_frame_name(tree, map_id, name_buf, sizeof(name_buf), &len) == DPT_OK);
    assert(len == 3);
    assert(std::strcmp(name_buf, "map") == 0);

    // Zero-count empty array edge cases succeed safely
    assert(dpt_encode_dynamic_batch(nullptr, 0, wire_buf, 16, &len) == DPT_OK);
    assert(len == 16);
    assert(dpt_transform_points_f64(tree, map_id, map_id, 0, DPT_QUERY_INTERPOLATE, -1, nullptr, 0) ==
           DPT_OK);

    // Invalid pose validation
    DptPose3 zero_quat{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    assert(dpt_set_static(tree, map_id, map_id, &zero_quat, nullptr) == DPT_ERR_INVALID_POSE);

    // Invalid enum discriminants and negative extrapolation tolerances (other than -1)
    assert(std::strcmp(dpt_status_str(static_cast<DptStatus>(9999)), "unknown status") == 0);
    assert(std::strcmp(dpt_status_str(static_cast<DptStatus>(-42)), "unknown status") == 0);

    size_t sz_out = 0;
    assert(dpt_encoded_size(static_cast<DptPacketKind>(99), 1, &sz_out) ==
           DPT_ERR_INVALID_ARGUMENT);

    assert(dpt_get(tree, map_id, map_id, 0, static_cast<DptQueryMode>(99),
                   DPT_DEFAULT_EXTRAPOLATION, &pose) == DPT_ERR_INVALID_ARGUMENT);
    assert(dpt_get_at_version(tree, map_id, map_id, 0, 0, static_cast<DptQueryMode>(99),
                              DPT_DEFAULT_EXTRAPOLATION, &pose) == DPT_ERR_INVALID_ARGUMENT);
    assert(dpt_transform_points_f64(tree, map_id, map_id, 0, static_cast<DptQueryMode>(99),
                                    DPT_DEFAULT_EXTRAPOLATION, pts,
                                    1) == DPT_ERR_INVALID_ARGUMENT);

    assert(dpt_get(tree, map_id, map_id, 0, DPT_QUERY_INTERPOLATE, -2, &pose) ==
           DPT_ERR_INVALID_ARGUMENT);
    assert(dpt_get_at_version(tree, map_id, map_id, 0, 0, DPT_QUERY_INTERPOLATE, -100, &pose) ==
           DPT_ERR_INVALID_ARGUMENT);
    assert(dpt_transform_points_f64(tree, map_id, map_id, 0, DPT_QUERY_INTERPOLATE, -2, pts, 1) ==
           DPT_ERR_INVALID_ARGUMENT);
    assert(dpt_transform_points_f64(tree, map_id, map_id, 0, DPT_QUERY_INTERPOLATE, -2, nullptr,
                                    0) == DPT_ERR_INVALID_ARGUMENT);

    dpt_tree_free(tree);
}

void test_multi_hop_slerp_and_rust_golden_parity() {
    const DptConfig cfg = dpt_config_default();
    DptTree* tree = nullptr;
    assert(dpt_tree_new(&cfg, &tree) == DPT_OK);

    uint32_t map = 0, odom = 0, base = 0, arm_base = 0, ee_link = 0, wrist_opt = 0;
    assert(dpt_find_or_create_frame(tree, "map", &map) == DPT_OK);
    assert(dpt_find_or_create_frame(tree, "odom", &odom) == DPT_OK);
    assert(dpt_find_or_create_frame(tree, "base_footprint", &base) == DPT_OK);
    assert(dpt_find_or_create_frame(tree, "arm_base", &arm_base) == DPT_OK);
    assert(dpt_find_or_create_frame(tree, "ee_link", &ee_link) == DPT_OK);
    assert(dpt_find_or_create_frame(tree, "wrist_d405_optical", &wrist_opt) == DPT_OK);

    const double t_m_o_0_xyz[3] = {1.0, 0.0, 0.0};
    const double t_m_o_0_rpy[3] = {0.0, 0.0, 0.2};
    const double t_m_o_1_xyz[3] = {2.0, 1.0, 0.0};
    const double t_m_o_1_rpy[3] = {0.0, 0.0, 0.6};
    DptPose3 t_m_o_0{}, t_m_o_1{};
    assert(dpt_pose3_from_xyz_rpy(t_m_o_0_xyz, t_m_o_0_rpy, &t_m_o_0) == DPT_OK);
    assert(dpt_pose3_from_xyz_rpy(t_m_o_1_xyz, t_m_o_1_rpy, &t_m_o_1) == DPT_OK);
    assert(dpt_set_dynamic(tree, map, odom, 1000, &t_m_o_0, nullptr) == DPT_OK);
    assert(dpt_set_dynamic(tree, map, odom, 2000, &t_m_o_1, nullptr) == DPT_OK);

    const double t_o_b_0_xyz[3] = {0.5, -0.2, 0.0};
    const double t_o_b_0_rpy[3] = {0.0, 0.0, -0.1};
    const double t_o_b_1_xyz[3] = {1.5, 0.2, 0.0};
    const double t_o_b_1_rpy[3] = {0.0, 0.0, 0.3};
    DptPose3 t_o_b_0{}, t_o_b_1{};
    assert(dpt_pose3_from_xyz_rpy(t_o_b_0_xyz, t_o_b_0_rpy, &t_o_b_0) == DPT_OK);
    assert(dpt_pose3_from_xyz_rpy(t_o_b_1_xyz, t_o_b_1_rpy, &t_o_b_1) == DPT_OK);
    assert(dpt_set_dynamic(tree, odom, base, 1000, &t_o_b_0, nullptr) == DPT_OK);
    assert(dpt_set_dynamic(tree, odom, base, 2000, &t_o_b_1, nullptr) == DPT_OK);

    const double t_b_a_xyz[3] = {0.12, 0.0, 0.28};
    const double t_b_a_rpy[3] = {0.0, 0.0, 0.0};
    DptPose3 t_b_a{};
    assert(dpt_pose3_from_xyz_rpy(t_b_a_xyz, t_b_a_rpy, &t_b_a) == DPT_OK);
    assert(dpt_set_static(tree, base, arm_base, &t_b_a, nullptr) == DPT_OK);

    const double t_a_e_0_xyz[3] = {0.25, 0.1, 0.3};
    const double t_a_e_0_rpy[3] = {0.1, 0.2, 0.3};
    const double t_a_e_1_xyz[3] = {0.35, -0.1, 0.5};
    const double t_a_e_1_rpy[3] = {0.3, -0.2, 0.7};
    DptPose3 t_a_e_0{}, t_a_e_1{};
    assert(dpt_pose3_from_xyz_rpy(t_a_e_0_xyz, t_a_e_0_rpy, &t_a_e_0) == DPT_OK);
    assert(dpt_pose3_from_xyz_rpy(t_a_e_1_xyz, t_a_e_1_rpy, &t_a_e_1) == DPT_OK);
    assert(dpt_set_dynamic(tree, arm_base, ee_link, 1000, &t_a_e_0, nullptr) == DPT_OK);
    assert(dpt_set_dynamic(tree, arm_base, ee_link, 2000, &t_a_e_1, nullptr) == DPT_OK);

    const double t_e_m_xyz[3] = {-0.03, 0.0, 0.04};
    const double t_e_m_rpy[3] = {0.0, -0.15, 0.0};
    DptPose3 t_e_m{}, t_e_opt{};
    assert(dpt_pose3_from_xyz_rpy(t_e_m_xyz, t_e_m_rpy, &t_e_m) == DPT_OK);
    const DptPose3 body_to_opt = dpt_pose3_body_to_optical();
    assert(dpt_pose3_compose(&t_e_m, &body_to_opt, &t_e_opt) == DPT_OK);
    assert(dpt_set_static(tree, ee_link, wrist_opt, &t_e_opt, nullptr) == DPT_OK);

    // Analytical expected forward pose at stamp_ns = 1250 (alpha = 0.25)
    DptPose3 s0{}, s1{}, s2{}, c0{}, c1{}, c2{}, expected_forward{}, expected_reverse{};
    assert(dpt_pose3_slerp(&t_m_o_0, &t_m_o_1, 0.25, &s0) == DPT_OK);
    assert(dpt_pose3_slerp(&t_o_b_0, &t_o_b_1, 0.25, &s1) == DPT_OK);
    assert(dpt_pose3_slerp(&t_a_e_0, &t_a_e_1, 0.25, &s2) == DPT_OK);
    assert(dpt_pose3_compose(&s0, &s1, &c0) == DPT_OK);
    assert(dpt_pose3_compose(&c0, &t_b_a, &c1) == DPT_OK);
    assert(dpt_pose3_compose(&c1, &s2, &c2) == DPT_OK);
    assert(dpt_pose3_compose(&c2, &t_e_opt, &expected_forward) == DPT_OK);
    assert(dpt_pose3_inverse(&expected_forward, &expected_reverse) == DPT_OK);

    // Golden values independently verified against Rust PoseTree::get at stamp_ns = 1250
    const DptPose3 rust_golden_forward{
        {2.343507131843647, 0.5189653650859698, 0.6724604070832487},
        {-0.599292990825819, 0.3477354115048934, -0.2548078098548239, 0.6745376007084819},
    };
    assert_pose_close(expected_forward, rust_golden_forward, 1e-12);

    DptPose3 got_forward{}, got_reverse{};
    assert(dpt_get(tree, map, wrist_opt, 1250, DPT_QUERY_INTERPOLATE, -1, &got_forward) == DPT_OK);
    assert(dpt_get(tree, wrist_opt, map, 1250, DPT_QUERY_INTERPOLATE, -1, &got_reverse) == DPT_OK);
    assert_pose_close(got_forward, rust_golden_forward, 1e-12);
    assert_pose_close(got_reverse, expected_reverse, 1e-12);

    // Transform points in place and verify against transform_point
    const double pt_in[3] = {0.1, -0.2, 0.8};
    double expected_pt[3]{};
    assert(dpt_pose3_transform_point(&rust_golden_forward, pt_in, expected_pt) == DPT_OK);

    double pts[6] = {pt_in[0], pt_in[1], pt_in[2], 0.0, 0.0, 0.0};
    assert(dpt_transform_points_f64(tree, map, wrist_opt, 1250, DPT_QUERY_INTERPOLATE, -1, pts,
                                    2) == DPT_OK);
    assert_vec3_close(&pts[0], expected_pt, 1e-12);
    assert_vec3_close(&pts[3], rust_golden_forward.translation, 1e-12);

    // Fail-closed extrapolation bounds vs explicit clamp tolerance
    DptPose3 dummy{};
    assert(dpt_get(tree, map, wrist_opt, 2100, DPT_QUERY_INTERPOLATE, -1, &dummy) ==
           DPT_ERR_EXTRAPOLATION_FUTURE);
    assert(dpt_get(tree, map, wrist_opt, 900, DPT_QUERY_INTERPOLATE, -1, &dummy) ==
           DPT_ERR_EXTRAPOLATION_PAST);
    assert(dpt_get(tree, map, wrist_opt, 2100, DPT_QUERY_INTERPOLATE, 100, &dummy) == DPT_OK);

    // Latest query & matrix4 consistency
    DptPose3 latest{};
    assert(dpt_get_latest(tree, arm_base, ee_link, &latest) == DPT_OK);
    assert_pose_close(latest, t_a_e_1, 1e-12);

    DptPose3 nearest_pose{}, prev_pose{};
    assert(dpt_get(tree, arm_base, ee_link, 1800, DPT_QUERY_NEAREST, -1, &nearest_pose) == DPT_OK);
    assert_pose_close(nearest_pose, t_a_e_1, 1e-12);
    assert(dpt_get(tree, arm_base, ee_link, 1800, DPT_QUERY_PREVIOUS, -1, &prev_pose) == DPT_OK);
    assert_pose_close(prev_pose, t_a_e_0, 1e-12);

    double mat4[16]{};
    assert(dpt_pose3_to_matrix4(&rust_golden_forward, mat4) == DPT_OK);
    const double mat_pt[3] = {
        mat4[0] * pt_in[0] + mat4[1] * pt_in[1] + mat4[2] * pt_in[2] + mat4[3],
        mat4[4] * pt_in[0] + mat4[5] * pt_in[1] + mat4[6] * pt_in[2] + mat4[7],
        mat4[8] * pt_in[0] + mat4[9] * pt_in[1] + mat4[10] * pt_in[2] + mat4[11],
    };
    assert_vec3_close(mat_pt, expected_pt, 1e-12);

    assert(dpt_status_str(DPT_OK) != nullptr);
    assert(std::strlen(dpt_status_str(DPT_ERR_BUFFER_TOO_SMALL)) > 0);

    dpt_tree_free(tree);
}

void test_versioned_snapshots_and_remove_edge() {
    using namespace dora_pose_tree;

    PoseTree tree;
    const auto base = tree.find_or_create_frame("base_footprint");
    const auto wrist = tree.find_or_create_frame("wrist_d405_link");

    const Pose3 p_v1 = Pose3::from_xyz_rpy({0.03, 0.0, 0.05}, {0.0, -0.1, 0.0});
    const uint64_t v1 = tree.set_static(base, wrist, p_v1);
    assert(tree.current_version() == v1);

    const Pose3 p_v2 = Pose3::from_xyz_rpy({0.04, 0.01, 0.06}, {0.0, -0.2, 0.05});
    const uint64_t v2 = tree.set_static(base, wrist, p_v2);
    assert(v2 > v1);

    // Snapshot v1 still sees p_v1 while current version sees p_v2
    assert_pose_close(tree.get_at_version(base, wrist, 0, v1).to_c(), p_v1.to_c(), 1e-12);
    assert_pose_close(tree.get(base, wrist, 0).to_c(), p_v2.to_c(), 1e-12);

    // Remove edge: current version disconnects, prior versions remain readable
    const uint64_t v3 = tree.remove_edge(base, wrist);
    assert(v3 > v2);
    DptPose3 out{};
    assert(dpt_get(tree.raw(), base, wrist, 0, DPT_QUERY_INTERPOLATE, -1, &out) ==
           DPT_ERR_DISCONNECTED_FRAMES);
    assert_pose_close(tree.get_at_version(base, wrist, 0, v1).to_c(), p_v1.to_c(), 1e-12);
    assert_pose_close(tree.get_at_version(base, wrist, 0, v2).to_c(), p_v2.to_c(), 1e-12);
}

void test_wire_encode_and_apply_roundtrip() {
    using namespace dora_pose_tree;

    PoseTree consumer;

    // 1. Encode static + dynamic BEFORE manifest (placeholder frame recovery test)
    const Pose3 p_static = Pose3::from_xyz_rpy({0.12, 0.0, 0.28}, {0.0, 0.0, 0.0});
    const Pose3 p_dyn_0 = Pose3::from_xyz_rpy({0.25, 0.1, 0.3}, {0.1, 0.2, 0.3});
    const Pose3 p_dyn_1 = Pose3::from_xyz_rpy({0.35, -0.1, 0.5}, {0.3, -0.2, 0.7});

    const auto static_bytes = PoseTree::encode_static_batch({
        WireSample::static_from_names("base_footprint", "arm_base", p_static),
    });
    const auto dynamic_bytes = PoseTree::encode_dynamic_batch({
        WireSample::from_names("arm_base", "ee_link", 1000, p_dyn_0),
        WireSample::from_names("arm_base", "ee_link", 2000, p_dyn_1),
    });
    const auto manifest_bytes =
        PoseTree::encode_manifest({"base_footprint", "arm_base", "ee_link"});

    assert(consumer.apply_wire_bytes(static_bytes) == 1);
    assert(consumer.apply_wire_bytes(dynamic_bytes) == 2);
    assert(!consumer.find_frame("ee_link").has_value());
    assert(consumer.apply_wire_bytes(manifest_bytes) == 3);

    const auto base = consumer.find_frame("base_footprint");
    const auto ee = consumer.find_frame("ee_link");
    assert(base.has_value());
    assert(ee.has_value());

    const Pose3 got = consumer.get(*base, *ee, 1500);
    const Pose3 expected = p_static.compose(p_dyn_0.slerp(p_dyn_1, 0.5));
    assert_pose_close(got.to_c(), expected.to_c(), 1e-12);

    // 2. Encode and apply remove batch
    const auto remove_bytes = PoseTree::encode_remove_batch({
        RemoveEdge::from_names("arm_base", "ee_link"),
    });
    assert(consumer.apply_wire_bytes(remove_bytes) == 1);
    DptPose3 out{};
    assert(dpt_get(consumer.raw(), *base, *ee, 1500, DPT_QUERY_INTERPOLATE, -1, &out) ==
           DPT_ERR_DISCONNECTED_FRAMES);

    // 3. Corrupt packet detection
    std::vector<uint8_t> bad_magic = static_bytes;
    bad_magic[0] = 'X';
    assert(dpt_apply_wire_bytes(consumer.raw(), bad_magic.data(), bad_magic.size(), nullptr) ==
           DPT_ERR_WIRE_INVALID_MAGIC);

    assert(dpt_apply_wire_bytes(consumer.raw(), static_bytes.data(), static_bytes.size() - 1,
                                nullptr) == DPT_ERR_WIRE_TRUNCATED_PACKET);

    std::vector<uint8_t> trailing = static_bytes;
    trailing.push_back(0);
    assert(dpt_apply_wire_bytes(consumer.raw(), trailing.data(), trailing.size(), nullptr) ==
           DPT_ERR_WIRE_TRAILING_BYTES);
}

void test_yaml_loaders_and_cpp17_raii() {
    using namespace dora_pose_tree;

    const std::string frames_path = make_temp_yaml_path("frames");
    const std::string robot_path = make_temp_yaml_path("robot");
    const std::string conflict_path = make_temp_yaml_path("conflict");
    const std::string ambig_path = make_temp_yaml_path("ambig");

    write_text_file(frames_path,
                    "transforms:\n"
                    "  - parent: base_footprint\n"
                    "    child: arm_base\n"
                    "    xyz: [0.15, 0.0, 0.35]\n"
                    "    rpy_rad: [0.0, 0.0, 1.5707963267948966]\n"
                    "  - parent: ee_link\n"
                    "    child: wrist_d405\n"
                    "    xyz: [0.03, 0.0, 0.05]\n"
                    "    rpy_deg: [0.0, -10.0, 0.0]\n"
                    "    optical: true\n");

    write_text_file(robot_path,
                    "base:\n"
                    "  base_link:\n"
                    "    xyz: [0.0, 0.0, 0.12]\n"
                    "    rpy: [0.0, 0.0, 0.0]\n"
                    "sensors:\n"
                    "  lidar:\n"
                    "    mount:\n"
                    "      xyz: [0.18, 0.0, 0.30]\n"
                    "      rpy: [0.0, 0.05, 0.25]\n"
                    "    imu_in_lidar:\n"
                    "      xyz: [0.0, 0.0, -0.02]\n"
                    "      rpy: [0.1, -0.05, 1.5707963267948966]\n");

    write_text_file(conflict_path,
                    "sensors:\n"
                    "  lidar:\n"
                    "    mount:\n"
                    "      xyz: [0.1, 0.0, 0.3]\n"
                    "      rpy: [0.0, 0.0, 0.0]\n"
                    "    imu_in_lidar:\n"
                    "      xyz: [0.0, 0.0, -0.02]\n"
                    "      rpy: [0.0, 0.0, 0.0]\n"
                    "  imu:\n"
                    "    mount:\n"
                    "      xyz: [0.0, 0.0, 0.15]\n"
                    "      rpy: [0.0, 0.0, 0.0]\n");

    write_text_file(ambig_path,
                    "- parent: a\n"
                    "  child: b\n"
                    "  xyz: [0.0, 0.0, 0.0]\n"
                    "  rpy_rad: [0.0, 0.0, 0.0]\n"
                    "  rpy_deg: [0.0, 0.0, 0.0]\n");

    PoseTree tree;
    assert(tree.load_frames_yaml(frames_path) == 3);
    assert(tree.load_dora_nav_robot_yaml(robot_path) == 3);

    const auto base = *tree.find_frame("base_footprint");
    const auto arm = *tree.find_frame("arm_base");
    const auto ee = *tree.find_frame("ee_link");
    const auto wrist_opt = *tree.find_frame("wrist_d405_optical");
    const auto imu = *tree.find_frame("imu");

    constexpr double kHalfPi = 1.57079632679489661923;
    const Pose3 expected_arm = Pose3::from_xyz_rpy({0.15, 0.0, 0.35}, {0.0, 0.0, kHalfPi});
    assert_pose_close(tree.get(base, arm, 0).to_c(), expected_arm.to_c(), 1e-12);

    const Pose3 expected_wrist_opt =
        Pose3::from_xyz_rpy_deg({0.03, 0.0, 0.05}, {0.0, -10.0, 0.0})
            .compose(Pose3::body_to_optical());
    assert_pose_close(tree.get(ee, wrist_opt, 0).to_c(), expected_wrist_opt.to_c(), 1e-12);

    const Pose3 expected_imu =
        Pose3::from_xyz_rpy({0.18, 0.0, 0.30}, {0.0, 0.05, 0.25})
            .compose(Pose3::from_xyz_rpy({0.0, 0.0, -0.02}, {0.1, -0.05, kHalfPi}));
    assert_pose_close(tree.get(base, imu, 0).to_c(), expected_imu.to_c(), 1e-12);

    // Loader error codes
    size_t dummy = 0;
    assert(dpt_load_frames_yaml(tree.raw(), "/tmp/definitely_missing_dpt_xyz.yaml", &dummy) ==
           DPT_ERR_IO);
    assert(dpt_load_dora_nav_robot_yaml(tree.raw(), conflict_path.c_str(), &dummy) ==
           DPT_ERR_IMU_SOURCE_CONFLICT);
    assert(dpt_load_frames_yaml(tree.raw(), ambig_path.c_str(), &dummy) ==
           DPT_ERR_AMBIGUOUS_ROTATION);

    // Move semantics + batch point transformation via C++ wrapper
    PoseTree moved_tree(std::move(tree));
    std::vector<std::array<double, 3>> pts = {{0.0, 0.0, 1.0}, {1.0, 2.0, 3.0}};
    moved_tree.transform_points_f64(ee, wrist_opt, 0, pts);
    const auto p0_expected = expected_wrist_opt.transform_point({0.0, 0.0, 1.0});
    assert_vec3_close(pts[0].data(), p0_expected.data(), 1e-12);

    // C++ Error exception carries DptStatus
    bool caught = false;
    try {
        (void)moved_tree.get(base, wrist_opt, 0);
    } catch (const Error& err) {
        caught = (err.status() == DPT_ERR_DISCONNECTED_FRAMES);
    }
    assert(caught);

    // C++ QueryOptions rejects negative max_extrapolation_ns instead of clamping to 0
    bool caught_neg_get = false;
    try {
        (void)moved_tree.get(ee, wrist_opt, 0, QueryOptions{QueryMode::Interpolate, -5});
    } catch (const Error& err) {
        caught_neg_get = (err.status() == DPT_ERR_INVALID_ARGUMENT);
    }
    assert(caught_neg_get);

    bool caught_neg_ver = false;
    try {
        (void)moved_tree.get_at_version(ee, wrist_opt, 0, moved_tree.current_version(),
                                        QueryOptions{QueryMode::Interpolate, -1});
    } catch (const Error& err) {
        caught_neg_ver = (err.status() == DPT_ERR_INVALID_ARGUMENT);
    }
    assert(caught_neg_ver);

    bool caught_neg_pts = false;
    try {
        moved_tree.transform_points_f64(ee, wrist_opt, 0, pts,
                                        QueryOptions{QueryMode::Interpolate, -10});
    } catch (const Error& err) {
        caught_neg_pts = (err.status() == DPT_ERR_INVALID_ARGUMENT);
    }
    assert(caught_neg_pts);

    std::remove(frames_path.c_str());
    std::remove(robot_path.c_str());
    std::remove(conflict_path.c_str());
    std::remove(ambig_path.c_str());
}

#ifdef DPT_TEST_EIGEN
void test_eigen_adapter() {
    using namespace dora_pose_tree;

    PoseTree tree;
    const auto a = tree.frame("a");
    const auto b = tree.frame("b");
    const Pose3 p0 = Pose3::from_xyz_rpy({0.25, -0.4, 1.2}, {0.1, -0.2, 0.7});
    const uint64_t v1 = tree.set_static(a, b, p0);

    const Eigen::Isometry3d iso = eigen::get_isometry(tree, a, b, 0);
    const Eigen::Isometry3d iso_v1 = eigen::get_isometry_at_version(tree, a, b, 0, v1);
    const Eigen::Isometry3d iso_latest = eigen::get_latest_isometry(tree, a, b);
    assert(iso.isApprox(iso_v1, 1e-12));
    assert(iso.isApprox(iso_latest, 1e-12));

    const Pose3 roundtrip = eigen::from_eigen_isometry(iso);
    assert_pose_close(roundtrip.to_c(), p0.to_c(), 1e-12);

    const Eigen::Matrix4d m4 = eigen::to_eigen_matrix4(p0);
    assert(m4.isApprox(iso.matrix(), 1e-12));

    std::vector<Eigen::Vector3d> pts = {
        Eigen::Vector3d(1.0, -2.0, 0.5),
        Eigen::Vector3d(0.0, 0.0, 0.0),
    };
    const Eigen::Vector3d expected0 = iso * pts[0];
    const Eigen::Vector3d expected1 = iso * pts[1];
    eigen::transform_points(tree, a, b, 0, pts);
    assert(pts[0].isApprox(expected0, 1e-12));
    assert(pts[1].isApprox(expected1, 1e-12));
}
#endif

}  // namespace

int main() {
    test_review_focus_5_null_utf8_and_buffers();
    test_multi_hop_slerp_and_rust_golden_parity();
    test_versioned_snapshots_and_remove_edge();
    test_wire_encode_and_apply_roundtrip();
    test_yaml_loaders_and_cpp17_raii();
#ifdef DPT_TEST_EIGEN
    test_eigen_adapter();
#endif
    std::printf("All dora-pose-tree C11 & C++17 tests passed.\n");
    return 0;
}
