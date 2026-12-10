use std::ffi::CString;
use std::ptr;

use dora_pose_tree::{Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions};
use dora_pose_tree_c::{
    dpt_apply_wire_bytes, dpt_config_default, dpt_encode_dynamic_batch, dpt_encode_manifest,
    dpt_encode_remove_batch, dpt_encode_static_batch, dpt_find_or_create_frame, dpt_frame_key,
    dpt_get, dpt_pose3_identity, dpt_set_dynamic, dpt_set_static, dpt_status_str, dpt_tree_free,
    dpt_tree_new, DptPose3, DptQueryMode, DptRemoveEdge, DptStatus, DptTree, DptWireSample,
};

#[test]
fn test_rust_golden_parity_with_c_abi() {
    // 1. Compute reference value using pure-Rust PoseTree
    let rust_tree = PoseTree::new(PoseTreeConfig::default());
    let map = rust_tree.find_or_create_frame("map").unwrap();
    let odom = rust_tree.find_or_create_frame("odom").unwrap();
    let base = rust_tree.find_or_create_frame("base_footprint").unwrap();
    let arm_base = rust_tree.find_or_create_frame("arm_base").unwrap();
    let ee_link = rust_tree.find_or_create_frame("ee_link").unwrap();
    let wrist_opt = rust_tree
        .find_or_create_frame("wrist_d405_optical")
        .unwrap();

    let t_m_o_0 = Pose3::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.2]).unwrap();
    let t_m_o_1 = Pose3::from_xyz_rpy([2.0, 1.0, 0.0], [0.0, 0.0, 0.6]).unwrap();
    rust_tree.set(map, odom, 1000, t_m_o_0).unwrap();
    rust_tree.set(map, odom, 2000, t_m_o_1).unwrap();

    let t_o_b_0 = Pose3::from_xyz_rpy([0.5, -0.2, 0.0], [0.0, 0.0, -0.1]).unwrap();
    let t_o_b_1 = Pose3::from_xyz_rpy([1.5, 0.2, 0.0], [0.0, 0.0, 0.3]).unwrap();
    rust_tree.set(odom, base, 1000, t_o_b_0).unwrap();
    rust_tree.set(odom, base, 2000, t_o_b_1).unwrap();

    let t_b_a = Pose3::from_xyz_rpy([0.12, 0.0, 0.28], [0.0, 0.0, 0.0]).unwrap();
    rust_tree.set_static(base, arm_base, t_b_a).unwrap();

    let t_a_e_0 = Pose3::from_xyz_rpy([0.25, 0.1, 0.3], [0.1, 0.2, 0.3]).unwrap();
    let t_a_e_1 = Pose3::from_xyz_rpy([0.35, -0.1, 0.5], [0.3, -0.2, 0.7]).unwrap();
    rust_tree.set(arm_base, ee_link, 1000, t_a_e_0).unwrap();
    rust_tree.set(arm_base, ee_link, 2000, t_a_e_1).unwrap();

    let t_e_opt = Pose3::from_xyz_rpy([-0.03, 0.0, 0.04], [0.0, -0.15, 0.0])
        .unwrap()
        .compose(&Pose3::BODY_TO_OPTICAL);
    rust_tree.set_static(ee_link, wrist_opt, t_e_opt).unwrap();

    let rust_pose = rust_tree
        .get(
            map,
            wrist_opt,
            1250,
            QueryOptions {
                mode: QueryMode::Interpolate,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();

    // 2. Execute the identical scenario through the C ABI
    unsafe {
        let cfg = dpt_config_default();
        let mut c_tree: *mut DptTree = ptr::null_mut();
        assert_eq!(dpt_tree_new(&cfg, &mut c_tree), DptStatus::DPT_OK);

        let names = [
            "map",
            "odom",
            "base_footprint",
            "arm_base",
            "ee_link",
            "wrist_d405_optical",
        ];
        let mut ids = [0u32; 6];
        for (idx, name) in names.iter().enumerate() {
            let cname = CString::new(*name).unwrap();
            assert_eq!(
                dpt_find_or_create_frame(c_tree, cname.as_ptr(), &mut ids[idx]),
                DptStatus::DPT_OK
            );
        }

        let to_c = |p: Pose3| DptPose3 {
            translation: p.translation,
            rotation: p.rotation,
        };
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[0],
                ids[1],
                1000,
                &to_c(t_m_o_0),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[0],
                ids[1],
                2000,
                &to_c(t_m_o_1),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[1],
                ids[2],
                1000,
                &to_c(t_o_b_0),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[1],
                ids[2],
                2000,
                &to_c(t_o_b_1),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_static(c_tree, ids[2], ids[3], &to_c(t_b_a), ptr::null_mut()),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[3],
                ids[4],
                1000,
                &to_c(t_a_e_0),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_dynamic(
                c_tree,
                ids[3],
                ids[4],
                2000,
                &to_c(t_a_e_1),
                ptr::null_mut()
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_set_static(c_tree, ids[4], ids[5], &to_c(t_e_opt), ptr::null_mut()),
            DptStatus::DPT_OK
        );

        let mut c_pose = dpt_pose3_identity();
        assert_eq!(
            dpt_get(
                c_tree,
                ids[0],
                ids[5],
                1250,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -1,
                &mut c_pose
            ),
            DptStatus::DPT_OK
        );

        for i in 0..3 {
            assert!(
                (c_pose.translation[i] - rust_pose.translation[i]).abs() <= 1e-12,
                "rust translation = {:?}, c = {:?}",
                rust_pose.translation,
                c_pose.translation
            );
        }
        for i in 0..4 {
            assert!(
                (c_pose.rotation[i] - rust_pose.rotation[i]).abs() <= 1e-12,
                "rust rotation = {:?}, c = {:?}",
                rust_pose.rotation,
                c_pose.rotation
            );
        }

        // Verify exact reference values for C++ golden assertion
        let expected_t = [2.343507131843647, 0.5189653650859698, 0.6724604070832487];
        let expected_q = [
            -0.599292990825819,
            0.3477354115048934,
            -0.2548078098548239,
            0.6745376007084819,
        ];
        for (actual, expected) in rust_pose.translation.iter().zip(expected_t) {
            assert!(
                (actual - expected).abs() <= 1e-12,
                "actual rust pose = {rust_pose:?}"
            );
        }
        for (actual, expected) in rust_pose.rotation.iter().zip(expected_q) {
            assert!(
                (actual - expected).abs() <= 1e-12,
                "actual rust pose = {rust_pose:?}"
            );
        }

        let mut k0 = 0u64;
        let mut k1 = 0u64;
        assert_eq!(dpt_frame_key(c_tree, ids[0], &mut k0), DptStatus::DPT_OK);
        assert_eq!(dpt_frame_key(c_tree, ids[1], &mut k1), DptStatus::DPT_OK);

        // Smoke-check wire encode/apply + status_str via C ABI
        let mut buf = [0u8; 512];
        let mut written = 0usize;
        let sample = DptWireSample {
            parent_key: k0,
            child_key: k1,
            stamp_ns: 3000,
            pose: to_c(t_m_o_1),
        };
        assert_eq!(
            dpt_encode_dynamic_batch(&sample, 1, buf.as_mut_ptr(), buf.len(), &mut written),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_apply_wire_bytes(c_tree, buf.as_ptr(), written, ptr::null_mut()),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_encode_static_batch(&sample, 1, buf.as_mut_ptr(), buf.len(), &mut written),
            DptStatus::DPT_OK
        );
        let c_map = CString::new("map").unwrap();
        let ptrs = [c_map.as_ptr()];
        assert_eq!(
            dpt_encode_manifest(ptrs.as_ptr(), 1, buf.as_mut_ptr(), buf.len(), &mut written),
            DptStatus::DPT_OK
        );
        let rem = DptRemoveEdge {
            parent_key: k0,
            child_key: k1,
        };
        assert_eq!(
            dpt_encode_remove_batch(&rem, 1, buf.as_mut_ptr(), buf.len(), &mut written),
            DptStatus::DPT_OK
        );
        assert!(!dpt_status_str(DptStatus::DPT_OK).is_null());

        dpt_tree_free(c_tree);
    }
}

#[test]
fn test_c_abi_error_codes_and_unaligned_points() {
    use std::ffi::CStr;

    use dora_pose_tree_c::{
        dpt_current_version, dpt_encoded_size, dpt_find_frame, dpt_get_at_version,
        dpt_load_dora_nav_robot_yaml, dpt_load_frames_yaml, dpt_remove_edge,
        dpt_transform_points_f64, DptPacketKind,
    };

    unsafe {
        let cfg = dpt_config_default();
        let mut tree: *mut DptTree = ptr::null_mut();

        // Null pointer validation
        assert_eq!(
            dpt_tree_new(ptr::null(), &mut tree),
            DptStatus::DPT_ERR_NULL_POINTER
        );
        assert!(tree.is_null());

        assert_eq!(dpt_tree_new(&cfg, &mut tree), DptStatus::DPT_OK);
        assert_eq!(
            dpt_current_version(ptr::null(), &mut 0),
            DptStatus::DPT_ERR_NULL_POINTER
        );
        assert_eq!(
            dpt_current_version(tree, ptr::null_mut()),
            DptStatus::DPT_ERR_NULL_POINTER
        );

        let bad_utf8 = [b'a', 0xff, 0];
        let mut out_id = 0u32;
        assert_eq!(
            dpt_find_or_create_frame(tree, bad_utf8.as_ptr().cast(), &mut out_id),
            DptStatus::DPT_ERR_INVALID_UTF8
        );
        assert_eq!(
            dpt_find_frame(tree, bad_utf8.as_ptr().cast(), &mut out_id),
            DptStatus::DPT_ERR_INVALID_UTF8
        );

        let mut a = 0u32;
        let mut b = 0u32;
        let ca = CString::new("a").unwrap();
        let cb = CString::new("b").unwrap();
        assert_eq!(
            dpt_find_or_create_frame(tree, ca.as_ptr(), &mut a),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_find_or_create_frame(tree, cb.as_ptr(), &mut b),
            DptStatus::DPT_OK
        );

        let pose = DptPose3 {
            translation: [1.0, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        };
        let mut v1 = 0u64;
        assert_eq!(
            dpt_set_static(tree, a, b, &pose, &mut v1),
            DptStatus::DPT_OK
        );
        assert_eq!(
            dpt_remove_edge(tree, a, b, ptr::null_mut()),
            DptStatus::DPT_OK
        );

        let mut got = dpt_pose3_identity();
        assert_eq!(
            dpt_get_at_version(
                tree,
                a,
                b,
                0,
                v1,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -1,
                &mut got
            ),
            DptStatus::DPT_OK
        );
        assert_eq!(got.translation, [1.0, 2.0, 3.0]);

        // Unaligned f64 points buffer works without UB
        assert_eq!(
            dpt_set_static(tree, a, b, &pose, ptr::null_mut()),
            DptStatus::DPT_OK
        );
        let mut raw_bytes = [0u8; 32];
        let unaligned_ptr = raw_bytes.as_mut_ptr().add(1).cast::<f64>();
        ptr::write_unaligned(unaligned_ptr, 0.5);
        ptr::write_unaligned(unaligned_ptr.add(1), -1.0);
        ptr::write_unaligned(unaligned_ptr.add(2), 2.0);
        assert_eq!(
            dpt_transform_points_f64(
                tree,
                a,
                b,
                0,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -1,
                unaligned_ptr,
                1
            ),
            DptStatus::DPT_OK
        );
        assert!((ptr::read_unaligned(unaligned_ptr) - 1.5).abs() <= 1e-12);
        assert!((ptr::read_unaligned(unaligned_ptr.add(1)) - 1.0).abs() <= 1e-12);
        assert!((ptr::read_unaligned(unaligned_ptr.add(2)) - 5.0).abs() <= 1e-12);

        // Missing YAML paths map to DPT_ERR_IO
        let missing = CString::new("/tmp/does_not_exist_dpt_abi_parity.yaml").unwrap();
        assert_eq!(
            dpt_load_frames_yaml(tree, missing.as_ptr(), ptr::null_mut()),
            DptStatus::DPT_ERR_IO
        );
        assert_eq!(
            dpt_load_dora_nav_robot_yaml(tree, missing.as_ptr(), ptr::null_mut()),
            DptStatus::DPT_ERR_IO
        );

        // Negative default_max_extrapolation_ns in config is rejected
        let mut neg_cfg = dpt_config_default();
        neg_cfg.default_max_extrapolation_ns = -1;
        let mut bad_tree: *mut DptTree = ptr::null_mut();
        assert_eq!(
            dpt_tree_new(&neg_cfg, &mut bad_tree),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert!(bad_tree.is_null());

        // Negative max_extrapolation_ns other than -1 and invalid discriminants are rejected
        assert_eq!(
            dpt_get(
                tree,
                a,
                b,
                0,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -2,
                &mut got
            ),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            dpt_get_at_version(
                tree,
                a,
                b,
                0,
                v1,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -42,
                &mut got
            ),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            dpt_transform_points_f64(
                tree,
                a,
                b,
                0,
                DptQueryMode::DPT_QUERY_INTERPOLATE,
                -2,
                unaligned_ptr,
                1
            ),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );

        // Invalid enum discriminants across FFI boundary are handled with zero UB
        assert_eq!(
            CStr::from_ptr(dpt_status_str(DptStatus(9999)))
                .to_str()
                .unwrap(),
            "unknown status"
        );
        let mut sz = 0usize;
        assert_eq!(
            dpt_encoded_size(DptPacketKind(99), 1, &mut sz),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            dpt_get(tree, a, b, 0, DptQueryMode(99), -1, &mut got),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            dpt_get_at_version(tree, a, b, 0, v1, DptQueryMode(99), -1, &mut got),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            dpt_transform_points_f64(tree, a, b, 0, DptQueryMode(99), -1, unaligned_ptr, 1),
            DptStatus::DPT_ERR_INVALID_ARGUMENT
        );

        dpt_tree_free(tree);
    }
}
