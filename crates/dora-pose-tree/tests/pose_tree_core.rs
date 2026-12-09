use std::sync::{Arc, Barrier};
use std::thread;

use dora_pose_tree::{
    FrameId, FrameKey, Pose3, PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions,
    MAX_FRAME_NAME_LEN,
};

fn default_opts() -> QueryOptions {
    QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    }
}

fn assert_vec3_close(a: [f64; 3], b: [f64; 3], tol: f64) {
    for i in 0..3 {
        assert!(
            (a[i] - b[i]).abs() <= tol,
            "vec3 mismatch at [{i}]: {} vs {} (tol {tol})",
            a[i],
            b[i]
        );
    }
}

fn assert_pose_close(a: &Pose3, b: &Pose3, tol: f64) {
    assert_vec3_close(a.translation, b.translation, tol);
    let dot: f64 = (0..4).map(|i| a.rotation[i] * b.rotation[i]).sum();
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    for i in 0..4 {
        assert!(
            (a.rotation[i] - sign * b.rotation[i]).abs() <= tol,
            "quat mismatch at [{i}]: {:?} vs {:?} (tol {tol})",
            a.rotation,
            b.rotation
        );
    }
}

#[test]
fn test_same_frame_returns_identity_and_unknown_fails() {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let a = tree.find_or_create_frame("isolated_frame").unwrap();
    let unknown = FrameId(999);

    assert_eq!(
        tree.get(a, a, 123_456, default_opts()),
        Ok(Pose3::identity())
    );
    assert_eq!(
        tree.get_at_version(a, a, 123_456, 0, default_opts()),
        Ok(Pose3::identity())
    );
    assert_eq!(tree.get_latest(a, a), Ok(Pose3::identity()));

    let mut pts64 = [[1.5, -2.5, 3.5]];
    assert_eq!(
        tree.transform_points_f64(a, a, 123_456, default_opts(), &mut pts64),
        Ok(())
    );
    assert_eq!(pts64, [[1.5, -2.5, 3.5]]);

    let mut pts32 = [[1.5_f32, -2.5, 3.5]];
    assert_eq!(
        tree.transform_points_f32(a, a, 123_456, default_opts(), &mut pts32),
        Ok(())
    );
    assert_eq!(pts32, [[1.5_f32, -2.5, 3.5]]);

    assert_eq!(
        tree.get(unknown, unknown, 0, default_opts()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.get(a, unknown, 0, default_opts()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.get(unknown, a, 0, default_opts()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.get_at_version(unknown, a, 0, 0, default_opts()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.get_latest(a, unknown),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.set(a, unknown, 0, Pose3::identity()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.set_static(unknown, a, Pose3::identity()),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.remove_edge(a, unknown),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.transform_points_f64(a, unknown, 0, default_opts(), &mut pts64),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(
        tree.transform_points_f32(unknown, a, 0, default_opts(), &mut pts32),
        Err(PoseTreeError::UnknownFrame)
    );
    assert_eq!(tree.find_frame("does_not_exist"), None);
    assert_eq!(tree.frame_key(unknown), None);
    let mut buf = [0u8; MAX_FRAME_NAME_LEN];
    assert_eq!(tree.frame_name(unknown, &mut buf), None);
}

#[test]
fn test_multi_hop_chain_and_inversion() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    let map = tree.find_or_create_frame("map").unwrap();
    let odom = tree.find_or_create_frame("odom").unwrap();
    let base_footprint = tree.find_or_create_frame("base_footprint").unwrap();
    let arm_base = tree.find_or_create_frame("arm_base").unwrap();
    let ee_link = tree.find_or_create_frame("ee_link").unwrap();
    let wrist_d405_optical = tree.find_or_create_frame("wrist_d405_optical").unwrap();

    // Dynamic map -> odom
    let t_map_odom_0 = Pose3::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.2]).unwrap();
    let t_map_odom_1 = Pose3::from_xyz_rpy([2.0, 1.0, 0.0], [0.0, 0.0, 0.6]).unwrap();
    tree.set(map, odom, 1_000, t_map_odom_0).unwrap();
    tree.set(map, odom, 2_000, t_map_odom_1).unwrap();

    // Dynamic odom -> base_footprint
    let t_odom_base_0 = Pose3::from_xyz_rpy([0.5, -0.2, 0.0], [0.0, 0.0, -0.1]).unwrap();
    let t_odom_base_1 = Pose3::from_xyz_rpy([1.5, 0.2, 0.0], [0.0, 0.0, 0.3]).unwrap();
    tree.set(odom, base_footprint, 1_000, t_odom_base_0)
        .unwrap();
    tree.set(odom, base_footprint, 2_000, t_odom_base_1)
        .unwrap();

    // Static base_footprint -> arm_base
    let t_base_arm = Pose3::from_xyz_rpy([0.12, 0.0, 0.28], [0.0, 0.0, 0.0]).unwrap();
    tree.set_static(base_footprint, arm_base, t_base_arm)
        .unwrap();

    // Dynamic arm_base -> ee_link
    let t_arm_ee_0 = Pose3::from_xyz_rpy([0.25, 0.1, 0.3], [0.1, 0.2, 0.3]).unwrap();
    let t_arm_ee_1 = Pose3::from_xyz_rpy([0.35, -0.1, 0.5], [0.3, -0.2, 0.7]).unwrap();
    tree.set(arm_base, ee_link, 1_000, t_arm_ee_0).unwrap();
    tree.set(arm_base, ee_link, 2_000, t_arm_ee_1).unwrap();

    // Static ee_link -> wrist_d405_optical (includes body->optical)
    let t_ee_mount = Pose3::from_xyz_rpy([-0.03, 0.0, 0.04], [0.0, -0.15, 0.0]).unwrap();
    let t_ee_optical = t_ee_mount.compose(&Pose3::BODY_TO_OPTICAL);
    tree.set_static(ee_link, wrist_d405_optical, t_ee_optical)
        .unwrap();

    let stamp = 1_250;
    let alpha = 0.25;
    let expected_forward = t_map_odom_0
        .slerp(&t_map_odom_1, alpha)
        .compose(&t_odom_base_0.slerp(&t_odom_base_1, alpha))
        .compose(&t_base_arm)
        .compose(&t_arm_ee_0.slerp(&t_arm_ee_1, alpha))
        .compose(&t_ee_optical);
    let expected_reverse = expected_forward.inverse();

    let got_forward = tree
        .get(map, wrist_d405_optical, stamp, default_opts())
        .unwrap();
    let got_reverse = tree
        .get(wrist_d405_optical, map, stamp, default_opts())
        .unwrap();

    assert_pose_close(&got_forward, &expected_forward, 1e-12);
    assert_pose_close(&got_reverse, &expected_reverse, 1e-12);

    let pt = [0.1, -0.2, 0.8];
    let mut pts64 = [pt];
    tree.transform_points_f64(map, wrist_d405_optical, stamp, default_opts(), &mut pts64)
        .unwrap();
    assert_vec3_close(pts64[0], expected_forward.transform_point(pt), 1e-12);

    let mut pts32 = [[pt[0] as f32, pt[1] as f32, pt[2] as f32]];
    tree.transform_points_f32(map, wrist_d405_optical, stamp, default_opts(), &mut pts32)
        .unwrap();
    let exp32 = expected_forward.transform_point(pt);
    for i in 0..3 {
        assert!((pts32[0][i] as f64 - exp32[i]).abs() < 1e-5);
    }
}

#[test]
fn test_undirected_forest_cycle_rejected_and_reversed_write_inverts() {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let a = tree.find_or_create_frame("A").unwrap();
    let b = tree.find_or_create_frame("B").unwrap();
    let c = tree.find_or_create_frame("C").unwrap();

    let t_ac = Pose3::from_xyz_rpy([1.0, 2.0, 0.0], [0.1, -0.2, 0.4]).unwrap();
    let t_bc = Pose3::from_xyz_rpy([-0.5, 0.3, 1.2], [0.2, 0.3, -0.5]).unwrap();

    tree.set(a, c, 100, t_ac).unwrap();
    tree.set(b, c, 100, t_bc).unwrap();

    // Closing cycle A - B must fail without mutating version
    let v_before = tree.current_version();
    assert_eq!(
        tree.set(a, b, 100, Pose3::identity()),
        Err(PoseTreeError::CycleDetected)
    );
    assert_eq!(
        tree.set_static(b, a, Pose3::identity()),
        Err(PoseTreeError::CycleDetected)
    );
    assert_eq!(
        tree.set(a, a, 100, Pose3::identity()),
        Err(PoseTreeError::CycleDetected)
    );
    assert_eq!(tree.current_version(), v_before);

    // Multi-hop query through shared child C: T_AB = T_AC * T_BC^{-1}
    let expected_ab = t_ac.compose(&t_bc.inverse());
    let got_ab = tree.get(a, b, 100, default_opts()).unwrap();
    assert_pose_close(&got_ab, &expected_ab, 1e-12);

    // Reversed write set(C, A, t2, T_CA) updates canonical A -> C inverted
    let t_ca_new = Pose3::from_xyz_rpy([0.4, -1.1, 2.2], [-0.3, 0.5, 0.8]).unwrap();
    tree.set(c, a, 200, t_ca_new).unwrap();

    let got_ca = tree.get(c, a, 200, default_opts()).unwrap();
    let got_ac = tree.get(a, c, 200, default_opts()).unwrap();
    assert_pose_close(&got_ca, &t_ca_new, 1e-12);
    assert_pose_close(&got_ac, &t_ca_new.inverse(), 1e-12);

    // Interpolation between t=100 (T_AC) and t=200 (T_CA^{-1})
    let expected_mid = t_ac.slerp(&t_ca_new.inverse(), 0.5);
    let got_mid = tree.get(a, c, 150, default_opts()).unwrap();
    assert_pose_close(&got_mid, &expected_mid, 1e-12);
}

#[test]
fn test_dynamic_interpolation_modes_and_out_of_order() {
    let config = PoseTreeConfig {
        max_samples_per_edge: 4,
        ..PoseTreeConfig::default()
    };
    let tree = PoseTree::new(config);
    let a = tree.find_or_create_frame("a").unwrap();
    let b = tree.find_or_create_frame("b").unwrap();

    let p100 = Pose3::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
    let p200 = Pose3::from_xyz_rpy([2.0, 0.0, 0.0], [0.0, 0.0, 0.4]).unwrap();
    let p300 = Pose3::from_xyz_rpy([3.0, 0.0, 0.0], [0.0, 0.0, 0.8]).unwrap();

    // Out-of-order insert: 100, 300, then 200
    tree.set(a, b, 100, p100).unwrap();
    tree.set(a, b, 300, p300).unwrap();
    tree.set(a, b, 200, p200).unwrap();

    // Interpolate
    let got_interp = tree
        .get(
            a,
            b,
            150,
            QueryOptions {
                mode: QueryMode::Interpolate,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();
    assert_pose_close(&got_interp, &p100.slerp(&p200, 0.5), 1e-12);

    // Nearest
    let got_near_low = tree
        .get(
            a,
            b,
            130,
            QueryOptions {
                mode: QueryMode::Nearest,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();
    assert_pose_close(&got_near_low, &p100, 1e-12);

    let got_near_high = tree
        .get(
            a,
            b,
            270,
            QueryOptions {
                mode: QueryMode::Nearest,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();
    assert_pose_close(&got_near_high, &p300, 1e-12);

    // Previous
    let got_prev = tree
        .get(
            a,
            b,
            290,
            QueryOptions {
                mode: QueryMode::Previous,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();
    assert_pose_close(&got_prev, &p200, 1e-12);

    // Latest
    let got_latest = tree
        .get(
            a,
            b,
            0,
            QueryOptions {
                mode: QueryMode::Latest,
                max_extrapolation_ns: None,
            },
        )
        .unwrap();
    assert_pose_close(&got_latest, &p300, 1e-12);
    assert_pose_close(&tree.get_latest(a, b).unwrap(), &p300, 1e-12);

    // Duplicate stamp overwrite in place (does not advance ring capacity)
    let p200_new = Pose3::from_xyz_rpy([2.5, 0.0, 0.0], [0.0, 0.0, 0.5]).unwrap();
    tree.set(a, b, 200, p200_new).unwrap();
    assert_pose_close(
        &tree.get(a, b, 200, default_opts()).unwrap(),
        &p200_new,
        1e-12,
    );

    // Fill ring capacity (4): [100, 200, 300, 400], then wrap around with 500 -> [200, 300, 400, 500]
    let p400 = Pose3::from_xyz_rpy([4.0, 0.0, 0.0], [0.0, 0.0, 1.0]).unwrap();
    let p500 = Pose3::from_xyz_rpy([5.0, 0.0, 0.0], [0.0, 0.0, 1.2]).unwrap();
    tree.set(a, b, 400, p400).unwrap();
    tree.set(a, b, 500, p500).unwrap();

    assert_eq!(
        tree.get(a, b, 150, default_opts()),
        Err(PoseTreeError::ExtrapolationPast { delta_ns: 50 })
    );

    // Timestamp predating oldest entry (200) in full ring must return TimestampTooOld without mutating version
    let v_before = tree.current_version();
    assert_eq!(
        tree.set(a, b, 150, p100),
        Err(PoseTreeError::TimestampTooOld)
    );
    assert_eq!(tree.current_version(), v_before);
}

#[test]
fn test_extrapolation_fail_closed_and_bounded_clamp() {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let a = tree.find_or_create_frame("a").unwrap();
    let b = tree.find_or_create_frame("b").unwrap();

    let p_old = Pose3::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.1]).unwrap();
    let p_new = Pose3::from_xyz_rpy([2.0, 0.0, 0.0], [0.0, 0.0, 0.2]).unwrap();
    let t_old = 100_000_000;
    let t_new = 200_000_000;
    tree.set(a, b, t_old, p_old).unwrap();
    tree.set(a, b, t_new, p_new).unwrap();

    // Default max_extrapolation_ns = 0 fails closed
    assert_eq!(
        tree.get(a, b, t_old - 1, default_opts()),
        Err(PoseTreeError::ExtrapolationPast { delta_ns: 1 })
    );
    assert_eq!(
        tree.get(a, b, t_new + 1, default_opts()),
        Err(PoseTreeError::ExtrapolationFuture { delta_ns: 1 })
    );

    // Bounded 5 ms clamp
    let clamp_opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: Some(5_000_000),
    };
    let clamped_past = tree.get(a, b, t_old - 5_000_000, clamp_opts).unwrap();
    assert_pose_close(&clamped_past, &p_old, 1e-12);
    let clamped_future = tree.get(a, b, t_new + 5_000_000, clamp_opts).unwrap();
    assert_pose_close(&clamped_future, &p_new, 1e-12);

    assert_eq!(
        tree.get(a, b, t_old - 6_000_000, clamp_opts),
        Err(PoseTreeError::ExtrapolationPast {
            delta_ns: 6_000_000
        })
    );
    assert_eq!(
        tree.get(a, b, t_new + 6_000_000, clamp_opts),
        Err(PoseTreeError::ExtrapolationFuture {
            delta_ns: 6_000_000
        })
    );
}

#[test]
fn test_versioned_snapshot_consistent_across_static_hot_reload_and_remove_edge() {
    let config = PoseTreeConfig {
        max_frames: 16,
        max_static_edges: 4,
        max_static_history: 8,
        max_dynamic_edges: 4,
        max_samples_per_edge: 16,
        default_max_extrapolation_ns: 0,
    };
    let tree = PoseTree::new(config);
    let map = tree.find_or_create_frame("map").unwrap();
    let base = tree.find_or_create_frame("base").unwrap();
    let wrist = tree.find_or_create_frame("wrist").unwrap();
    let cam = tree.find_or_create_frame("cam").unwrap();

    let p_map_base_100 = Pose3::from_xyz_rpy([1.0, 2.0, 0.0], [0.0, 0.0, 0.25]).unwrap();
    let p_base_wrist_1 = Pose3::from_xyz_rpy([0.1, 0.0, 0.3], [0.0, 0.1, 0.0]).unwrap();
    let p_wrist_cam = Pose3::BODY_TO_OPTICAL;

    tree.set(map, base, 100, p_map_base_100).unwrap();
    tree.set_static(base, wrist, p_base_wrist_1).unwrap();
    let v1 = tree.set_static(wrist, cam, p_wrist_cam).unwrap();

    // v2: static hot-reload of base -> wrist
    let p_base_wrist_2 = Pose3::from_xyz_rpy([0.2, -0.05, 0.35], [0.1, -0.2, 0.3]).unwrap();
    let v2 = tree.set_static(base, wrist, p_base_wrist_2).unwrap();

    // v3: remove wrist -> cam
    let v3 = tree.remove_edge(wrist, cam).unwrap();

    // v4 & v5: insert newer sample t=200 then out-of-order t=150 on map -> base
    let p_map_base_200 = Pose3::from_xyz_rpy([3.0, 2.0, 0.0], [0.0, 0.0, 0.75]).unwrap();
    let p_map_base_150 = Pose3::from_xyz_rpy([5.0, 9.0, 1.0], [0.2, 0.1, 0.5]).unwrap();
    let v4 = tree.set(map, base, 200, p_map_base_200).unwrap();
    let v5 = tree.set(map, base, 150, p_map_base_150).unwrap();

    // Snapshot v1 still sees old static pose and pre-removal wrist -> cam edge
    let exp_v1 = p_map_base_100
        .compose(&p_base_wrist_1)
        .compose(&p_wrist_cam);
    assert_pose_close(
        &tree
            .get_at_version(map, cam, 100, v1, default_opts())
            .unwrap(),
        &exp_v1,
        1e-12,
    );

    // Snapshot v2 sees updated static pose and pre-removal wrist -> cam edge
    let exp_v2 = p_map_base_100
        .compose(&p_base_wrist_2)
        .compose(&p_wrist_cam);
    assert_pose_close(
        &tree
            .get_at_version(map, cam, 100, v2, default_opts())
            .unwrap(),
        &exp_v2,
        1e-12,
    );

    // Snapshot v3 & current see wrist -> cam removed
    assert_eq!(
        tree.get_at_version(map, cam, 100, v3, default_opts()),
        Err(PoseTreeError::DisconnectedFrames)
    );
    assert_eq!(
        tree.get(map, cam, 100, default_opts()),
        Err(PoseTreeError::DisconnectedFrames)
    );

    // Dynamic sample version isolation: at v4, t=150 was not yet written (v5 > v4),
    // so query at t=150 must interpolate between t=100 and t=200; at v5 it hits t=150 directly.
    let got_dyn_v4 = tree
        .get_at_version(map, base, 150, v4, default_opts())
        .unwrap();
    assert_pose_close(
        &got_dyn_v4,
        &p_map_base_100.slerp(&p_map_base_200, 0.5),
        1e-12,
    );
    let got_dyn_v5 = tree
        .get_at_version(map, base, 150, v5, default_opts())
        .unwrap();
    assert_pose_close(&got_dyn_v5, &p_map_base_150, 1e-12);

    // Repeated remove_edge + re-create alternating static and dynamic well past max_static_edges / max_dynamic_edges (4)
    for iter in 0..40_i64 {
        let p_dyn = Pose3::from_xyz_rpy([iter as f64, 0.0, 0.0], [0.0, 0.0, 0.1]).unwrap();
        tree.set(wrist, cam, 1000 + iter, p_dyn).unwrap();
        assert_eq!(
            tree.set_static(wrist, cam, p_dyn),
            Err(PoseTreeError::EdgeKindMismatch)
        );
        assert_pose_close(
            &tree.get(wrist, cam, 1000 + iter, default_opts()).unwrap(),
            &p_dyn,
            1e-12,
        );
        tree.remove_edge(cam, wrist).unwrap();

        let p_stat = Pose3::from_xyz_rpy([0.0, iter as f64, 0.0], [0.1, 0.0, 0.0]).unwrap();
        tree.set_static(cam, wrist, p_stat).unwrap();
        assert_eq!(
            tree.set(wrist, cam, 2000 + iter, p_stat),
            Err(PoseTreeError::EdgeKindMismatch)
        );
        assert_pose_close(
            &tree.get(wrist, cam, 9999, default_opts()).unwrap(),
            &p_stat.inverse(),
            1e-12,
        );
        tree.remove_edge(wrist, cam).unwrap();
    }
}

#[test]
fn test_concurrent_readers_and_writers() {
    let tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let map = tree.find_or_create_frame("map").unwrap();
    let base = tree.find_or_create_frame("base").unwrap();
    let ee = tree.find_or_create_frame("ee").unwrap();

    let static_a = Pose3::from_xyz_rpy([0.1, 0.0, 0.5], [0.0, 0.0, 0.0]).unwrap();
    let static_b = Pose3::from_xyz_rpy([0.2, 0.0, 0.5], [0.0, 0.0, 0.0]).unwrap();

    tree.set(map, base, 0, Pose3::identity()).unwrap();
    tree.set_static(base, ee, static_a).unwrap();

    let barrier = Arc::new(Barrier::new(6));
    let mut handles = Vec::new();

    // Writer 1: dynamic updates on map -> base
    {
        let tree = Arc::clone(&tree);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for i in 1..=5_000_i64 {
                let x = i as f64 * 0.001;
                let pose = Pose3::from_xyz_rpy([x, 2.0 * x, 0.0], [0.0, 0.0, 0.0]).unwrap();
                tree.set(map, base, i * 1_000_000, pose).unwrap();
            }
        }));
    }

    // Writer 2: static hot-reloads on base -> ee
    {
        let tree = Arc::clone(&tree);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for i in 0..5_000_usize {
                let p = if i % 2 == 0 { static_a } else { static_b };
                tree.set_static(base, ee, p).unwrap();
            }
        }));
    }

    // 4 Reader threads: 2500 ops each => 10,000 reads + 10,000 writes = 20,000 total ops
    for _ in 0..4 {
        let tree = Arc::clone(&tree);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for i in 0..2_500_usize {
                let pose = tree.get_latest(map, ee).unwrap();
                let x = pose.translation[0];
                // Valid poses only ever have base->ee x in {0.1, 0.2} and y = 2 * (x - offset)
                let base_x_a = x - 0.1;
                let base_x_b = x - 0.2;
                let matches_a = (pose.translation[1] - 2.0 * base_x_a).abs() < 1e-9;
                let matches_b = (pose.translation[1] - 2.0 * base_x_b).abs() < 1e-9;
                assert!(
                    matches_a || matches_b,
                    "torn pose detected at iter {i}: {:?}",
                    pose
                );
                let norm_sq: f64 = pose.rotation.iter().map(|v| v * v).sum();
                assert!((norm_sq - 1.0).abs() < 1e-12);

                let v = tree.current_version();
                match tree.get_at_version(
                    map,
                    ee,
                    0,
                    v,
                    QueryOptions {
                        mode: QueryMode::Latest,
                        max_extrapolation_ns: None,
                    },
                ) {
                    Ok(snap) => {
                        let sx = snap.translation[0];
                        let sbase_a = sx - 0.1;
                        let sbase_b = sx - 0.2;
                        let smatches_a = (snap.translation[1] - 2.0 * sbase_a).abs() < 1e-9;
                        let smatches_b = (snap.translation[1] - 2.0 * sbase_b).abs() < 1e-9;
                        assert!(
                            smatches_a || smatches_b,
                            "torn snapshot pose detected at iter {i}: {:?}",
                            snap
                        );
                        let snorm_sq: f64 = snap.rotation.iter().map(|v| v * v).sum();
                        assert!((snorm_sq - 1.0).abs() < 1e-12);
                    }
                    // Writer 2 may hot-reload the 8-entry static history > 8 times between
                    // reading `v` and calling `get_at_version(..., v, ...)`.
                    Err(PoseTreeError::EmptyEdge) => {}
                    Err(other) => panic!("unexpected error in concurrent snapshot read: {other:?}"),
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_frame_placeholder_registration_collision_and_for_each() {
    let config = PoseTreeConfig {
        max_frames: 4,
        ..PoseTreeConfig::default()
    };
    let tree = PoseTree::new(config);

    // Invalid names rejected
    assert_eq!(
        tree.find_or_create_frame(""),
        Err(PoseTreeError::InvalidFrameName)
    );
    let too_long = "x".repeat(MAX_FRAME_NAME_LEN + 1);
    assert_eq!(
        tree.find_or_create_frame(&too_long),
        Err(PoseTreeError::InvalidFrameName)
    );
    assert_eq!(
        tree.find_or_create_frame("bad\0name"),
        Err(PoseTreeError::InvalidFrameName)
    );

    // Exact max length accepted
    let max_name = "f".repeat(MAX_FRAME_NAME_LEN);
    let f_max = tree.find_or_create_frame(&max_name).unwrap();
    assert_eq!(tree.find_frame(&max_name), Some(f_max));

    // Placeholder creation by key
    let wrist_key = FrameKey::from_name("wrist_d405_optical");
    let f_wrist = tree.find_or_create_frame_by_key(wrist_key).unwrap();
    assert_eq!(tree.frame_key(f_wrist), Some(wrist_key));
    let mut name_buf = [0u8; MAX_FRAME_NAME_LEN];
    assert_eq!(tree.frame_name(f_wrist, &mut name_buf), None);
    assert_eq!(tree.find_frame("wrist_d405_optical"), None);

    // Mismatched key -> KeyCollision
    assert_eq!(
        tree.register_frame_name(FrameKey(0xdead_beef), "wrist_d405_optical"),
        Err(PoseTreeError::KeyCollision)
    );

    // Register placeholder name in place
    let f_wrist_named = tree
        .register_frame_name(wrist_key, "wrist_d405_optical")
        .unwrap();
    assert_eq!(f_wrist_named, f_wrist);
    assert_eq!(tree.find_frame("wrist_d405_optical"), Some(f_wrist));
    let n = tree.frame_name(f_wrist, &mut name_buf).unwrap();
    assert_eq!(&name_buf[..n], b"wrist_d405_optical");

    // Idempotent re-registration succeeds
    assert_eq!(
        tree.register_frame_name(wrist_key, "wrist_d405_optical"),
        Ok(f_wrist)
    );

    // Another placeholder stays unnamed for for_each_frame
    let anon_key = FrameKey(42);
    let f_anon = tree.find_or_create_frame_by_key(anon_key).unwrap();
    let f_4 = tree.find_or_create_frame("fourth").unwrap();
    assert_eq!(
        tree.find_or_create_frame("fifth"),
        Err(PoseTreeError::CapacityExceeded)
    );

    let mut visited = Vec::new();
    tree.for_each_frame(|id, key, name| {
        visited.push((id, key, name.map(str::to_owned)));
    });
    assert_eq!(
        visited,
        vec![
            (f_max, FrameKey::from_name(&max_name), Some(max_name)),
            (f_wrist, wrist_key, Some("wrist_d405_optical".to_string())),
            (f_anon, anon_key, None),
            (
                f_4,
                FrameKey::from_name("fourth"),
                Some("fourth".to_string())
            ),
        ]
    );
}

#[test]
fn test_pose_validation_and_normalization_on_set() {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let a = tree.find_or_create_frame("a").unwrap();
    let b = tree.find_or_create_frame("b").unwrap();

    let bad_nan = Pose3 {
        translation: [f64::NAN, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
    };
    let bad_zero = Pose3 {
        translation: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 0.0],
    };
    assert_eq!(tree.set(a, b, 10, bad_nan), Err(PoseTreeError::InvalidPose));
    assert_eq!(
        tree.set_static(a, b, bad_zero),
        Err(PoseTreeError::InvalidPose)
    );
    assert_eq!(tree.current_version(), 0);

    // Non-unit valid quaternion is normalized
    let unnorm = Pose3 {
        translation: [1.0, 2.0, 3.0],
        rotation: [0.0, 0.0, 0.0, 2.0],
    };
    tree.set_static(a, b, unnorm).unwrap();
    let got = tree.get(a, b, 0, default_opts()).unwrap();
    assert_pose_close(
        &got,
        &Pose3 {
            translation: [1.0, 2.0, 3.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        1e-12,
    );
}

#[test]
fn test_chain_too_deep_and_wide_star_topology() {
    let tree = PoseTree::new(PoseTreeConfig::default());
    let mut frames = Vec::with_capacity(70);
    for i in 0..70 {
        frames.push(tree.find_or_create_frame(&format!("chain_{i}")).unwrap());
    }
    for i in 0..65 {
        tree.set_static(
            frames[i],
            frames[i + 1],
            Pose3::from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
    }

    // 64 hops (= MAX_CHAIN_DEPTH) succeeds
    let got64 = tree.get(frames[0], frames[64], 0, default_opts()).unwrap();
    assert_vec3_close(got64.translation, [64.0, 0.0, 0.0], 1e-12);

    // 65 hops (> MAX_CHAIN_DEPTH) returns ChainTooDeep
    assert_eq!(
        tree.get(frames[0], frames[65], 0, default_opts()),
        Err(PoseTreeError::ChainTooDeep)
    );

    // Disconnected component still returns DisconnectedFrames even alongside a 65-hop chain
    let isolated_a = frames[68];
    let isolated_b = frames[69];
    tree.set_static(isolated_a, isolated_b, Pose3::identity())
        .unwrap();
    assert_eq!(
        tree.get(frames[0], isolated_a, 0, default_opts()),
        Err(PoseTreeError::DisconnectedFrames)
    );

    // Wide star graph with 120 children (> MAX_CHAIN_DEPTH) still resolves 2-hop paths
    let star = PoseTree::new(PoseTreeConfig::default());
    let hub = star.find_or_create_frame("hub").unwrap();
    let mut leaves = Vec::new();
    for i in 0..120 {
        let leaf = star.find_or_create_frame(&format!("leaf_{i}")).unwrap();
        star.set_static(
            hub,
            leaf,
            Pose3::from_xyz_rpy([i as f64, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        leaves.push(leaf);
    }
    let got_star = star.get(leaves[0], leaves[119], 0, default_opts()).unwrap();
    assert_vec3_close(got_star.translation, [119.0, 0.0, 0.0], 1e-12);
}

#[test]
fn test_config_defaults_and_static_history_wrap_and_capacity_limits() {
    let def = PoseTreeConfig::default();
    assert_eq!(def.max_frames, 256);
    assert_eq!(def.max_static_edges, 256);
    assert_eq!(def.max_static_history, 8);
    assert_eq!(def.max_dynamic_edges, 32);
    assert_eq!(def.max_samples_per_edge, 1024);
    assert_eq!(def.default_max_extrapolation_ns, 0);
    assert_eq!(QueryOptions::default().mode, QueryMode::Interpolate);
    assert_eq!(QueryOptions::default().max_extrapolation_ns, None);

    // Static history ring wraparound & reversed static update
    let cfg = PoseTreeConfig {
        max_frames: 8,
        max_static_edges: 2,
        max_static_history: 3,
        max_dynamic_edges: 1,
        max_samples_per_edge: 3,
        default_max_extrapolation_ns: 0,
    };
    let tree = PoseTree::new(cfg);
    let a = tree.find_or_create_frame("a").unwrap();
    let b = tree.find_or_create_frame("b").unwrap();
    let c = tree.find_or_create_frame("c").unwrap();
    let d = tree.find_or_create_frame("d").unwrap();

    let mut versions = Vec::new();
    for i in 0..5 {
        let p = Pose3::from_xyz_rpy([i as f64, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
        let v = if i % 2 == 0 {
            tree.set_static(a, b, p).unwrap()
        } else {
            tree.set_static(b, a, p.inverse()).unwrap()
        };
        versions.push((v, p));
    }
    // Earliest 2 versions evicted from 3-entry ring -> EmptyEdge; last 3 preserved
    for &(v, _) in &versions[..2] {
        assert_eq!(
            tree.get_at_version(a, b, 0, v, default_opts()),
            Err(PoseTreeError::EmptyEdge)
        );
    }
    for &(v, p) in &versions[2..] {
        assert_pose_close(
            &tree.get_at_version(a, b, 0, v, default_opts()).unwrap(),
            &p,
            1e-12,
        );
    }

    // Active edge capacity limits (static=2, dynamic=1)
    tree.set_static(b, c, Pose3::identity()).unwrap();
    assert_eq!(
        tree.set_static(c, d, Pose3::identity()),
        Err(PoseTreeError::CapacityExceeded)
    );
    tree.set(c, d, 10, Pose3::identity()).unwrap();
    assert_eq!(
        tree.set(a, d, 10, Pose3::identity()),
        Err(PoseTreeError::CycleDetected)
    );
    // Use separate frames to test dynamic CapacityExceeded without cycle
    let e = tree.find_or_create_frame("e").unwrap();
    let f = tree.find_or_create_frame("f").unwrap();
    assert_eq!(
        tree.set(e, f, 10, Pose3::identity()),
        Err(PoseTreeError::CapacityExceeded)
    );

    // Dynamic ring: prepending earlier stamp into non-full ring + out-of-order insert into full ring
    let p20 = Pose3::from_xyz_rpy([20.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
    let p10 = Pose3::from_xyz_rpy([10.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
    let p30 = Pose3::from_xyz_rpy([30.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
    let p25 = Pose3::from_xyz_rpy([25.0, 0.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
    tree.set(c, d, 20, p20).unwrap();
    tree.set(c, d, 30, p30).unwrap();
    // Ring currently [10_id, 20, 30] -> wait, stamp 10 was already inserted above!
    // Let's remove and recreate on c->d to test prepend on non-full ring cleanly
    tree.remove_edge(c, d).unwrap();
    tree.set(c, d, 20, p20).unwrap();
    tree.set(c, d, 10, p10).unwrap();
    tree.set(c, d, 30, p30).unwrap();
    // Full ring is now [10, 20, 30]; out-of-order 25 evicts oldest (10) -> [20, 25, 30]
    tree.set(c, d, 25, p25).unwrap();
    assert_eq!(
        tree.get(c, d, 15, default_opts()),
        Err(PoseTreeError::ExtrapolationPast { delta_ns: 5 })
    );
    assert_pose_close(&tree.get(c, d, 25, default_opts()).unwrap(), &p25, 1e-12);
}
