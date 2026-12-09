use dora_pose_tree::{
    FrameKey, Pose3, PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions,
};
use dora_pose_tree_sync::{
    apply_tf_bytes, encode_dynamic_into, encode_manifest_into, encode_remove_into,
    encode_static_into, encoded_size, ApplyReport, PacketKind, TfFrameEntry, TfPublisherBuffer,
    TfRemoveEdge, TfWireSample, WireError,
};

fn assert_pose_close(a: &Pose3, b: &Pose3, tol: f64) {
    for i in 0..3 {
        assert!(
            (a.translation[i] - b.translation[i]).abs() <= tol,
            "translation[{i}] mismatch: {} vs {} (tol {tol})",
            a.translation[i],
            b.translation[i]
        );
    }
    let dot: f64 = (0..4).map(|i| a.rotation[i] * b.rotation[i]).sum();
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    for i in 0..4 {
        assert!(
            (a.rotation[i] - sign * b.rotation[i]).abs() <= tol,
            "rotation[{i}] mismatch: {:?} vs {:?} (tol {tol})",
            a.rotation,
            b.rotation
        );
    }
}

#[test]
fn test_tf_publisher_buffer_allocate_data_sample_pattern() {
    let mut buf = TfPublisherBuffer::with_capacities(8, 8, 16, 8, 2048);
    let initial_cap = buf.byte_capacity();
    assert!(initial_cap >= 2048);

    // 1. Dynamic batch staged and written directly into caller-allocated slice (`allocate_data_sample`).
    let p1 = Pose3::from_xyz_rpy([0.1, 0.2, 0.3], [0.05, -0.1, 0.25]).unwrap();
    let p2 = Pose3::from_xyz_rpy([0.4, -0.1, 0.5], [-0.2, 0.15, -0.3]).unwrap();

    buf.push_dynamic(TfWireSample::from_names("map", "odom", 10_000, p1));
    buf.push_dynamic(TfWireSample::from_names(
        "odom",
        "base_footprint",
        10_000,
        p2,
    ));
    assert_eq!(buf.dynamic_len(), 2);
    assert_eq!(
        buf.dynamic_byte_len(),
        encoded_size(PacketKind::DynamicBatch, 2)
    );

    // Too-small slice must return BufferTooSmall without clearing staged samples.
    let mut too_small = vec![0u8; buf.dynamic_byte_len() - 1];
    assert_eq!(
        buf.write_dynamic_into(&mut too_small),
        Err(WireError::BufferTooSmall {
            required: buf.dynamic_byte_len(),
            actual: buf.dynamic_byte_len() - 1,
        })
    );
    assert_eq!(buf.dynamic_len(), 2);

    // Exact-sized caller slice succeeds (simulating Dora `allocate_data_sample`).
    let mut sample_payload = vec![0u8; buf.dynamic_byte_len()];
    let written = buf.write_dynamic_into(&mut sample_payload).unwrap();
    assert_eq!(written, sample_payload.len());

    let tree = PoseTree::new(PoseTreeConfig::default());
    let report = apply_tf_bytes(&tree, &sample_payload[..written]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::DynamicBatch,
            applied: 2,
        }
    );

    // 2. Reusable internal byte buffer (`encode_*` / `finish_*`) never grows within capacity.
    for tick in 1..=1_000_i64 {
        buf.clear_dynamic();
        buf.push_dynamic(TfWireSample::from_names(
            "map",
            "odom",
            10_000 + tick * 1_000,
            p1,
        ));
        let packet_bytes = buf.finish_dynamic().unwrap();
        assert_eq!(
            packet_bytes.len(),
            encoded_size(PacketKind::DynamicBatch, 1)
        );
        apply_tf_bytes(&tree, packet_bytes).unwrap();
    }
    assert_eq!(buf.byte_capacity(), initial_cap);

    // 3. Direct slice helpers + unaligned output slice.
    let mut unaligned_backing = vec![0u8; 512];
    let static_samples = [TfWireSample::static_from_names(
        "base_footprint",
        "arm_base",
        Pose3::identity(),
    )];
    let n_stat = encode_static_into(&static_samples, &mut unaligned_backing[1..]).unwrap();
    assert_eq!(
        apply_tf_bytes(&tree, &unaligned_backing[1..1 + n_stat]).unwrap(),
        ApplyReport {
            kind: PacketKind::StaticBatch,
            applied: 1,
        }
    );

    let man_entries = [
        TfFrameEntry::from_name("map").unwrap(),
        TfFrameEntry::from_name("odom").unwrap(),
        TfFrameEntry::from_name("base_footprint").unwrap(),
        TfFrameEntry::from_name("arm_base").unwrap(),
    ];
    let n_man = encode_manifest_into(&man_entries, &mut unaligned_backing[3..]).unwrap();
    apply_tf_bytes(&tree, &unaligned_backing[3..3 + n_man]).unwrap();

    let n_dyn = encode_dynamic_into(
        &[TfWireSample::from_names("map", "odom", 20_000_000, p1)],
        &mut unaligned_backing[1..],
    )
    .unwrap();
    apply_tf_bytes(&tree, &unaligned_backing[1..1 + n_dyn]).unwrap();

    let n_rem = encode_remove_into(
        &[TfRemoveEdge::from_names("base_footprint", "arm_base")],
        &mut unaligned_backing[5..],
    )
    .unwrap();
    assert_eq!(
        apply_tf_bytes(&tree, &unaligned_backing[5..5 + n_rem]).unwrap(),
        ApplyReport {
            kind: PacketKind::RemoveEdgeBatch,
            applied: 1,
        }
    );

    let base_id = tree.find_frame("base_footprint").unwrap();
    let arm_id = tree.find_frame("arm_base").unwrap();
    assert_eq!(
        tree.get_latest(base_id, arm_id),
        Err(PoseTreeError::DisconnectedFrames)
    );
}

#[test]
fn test_replicate_full_tree_state_manifest_static_dynamic_remove() {
    let producer = PoseTree::new(PoseTreeConfig::default());
    let consumer = PoseTree::new(PoseTreeConfig::default());

    let p_map = producer.find_or_create_frame("map").unwrap();
    let p_odom = producer.find_or_create_frame("odom").unwrap();
    let p_base = producer.find_or_create_frame("base_footprint").unwrap();
    let p_arm = producer.find_or_create_frame("arm_base").unwrap();
    let p_ee = producer.find_or_create_frame("ee_link").unwrap();
    let p_wrist = producer.find_or_create_frame("wrist_d405_link").unwrap();
    let p_opt = producer.find_or_create_frame("wrist_d405_optical").unwrap();
    let p_temp = producer.find_or_create_frame("temp_calib").unwrap();

    let pose_base_arm = Pose3::from_xyz_rpy([0.15, 0.0, 0.25], [0.0, 0.0, 0.0]).unwrap();
    let pose_ee_wrist_old = Pose3::from_xyz_rpy([0.04, 0.0, 0.06], [0.0, -0.1, 0.0]).unwrap();
    let pose_ee_wrist_new =
        Pose3::from_xyz_rpy([0.045, 0.005, 0.062], [0.02, -0.08, 0.01]).unwrap();
    let pose_temp = Pose3::from_xyz_rpy([0.5, 0.0, 0.1], [0.0, 0.0, 0.0]).unwrap();

    producer.set_static(p_base, p_arm, pose_base_arm).unwrap();
    producer
        .set_static(p_ee, p_wrist, pose_ee_wrist_old)
        .unwrap();
    producer
        .set_static(p_wrist, p_opt, Pose3::BODY_TO_OPTICAL)
        .unwrap();
    producer.set_static(p_base, p_temp, pose_temp).unwrap();

    let pose_map_odom_1 = Pose3::from_xyz_rpy([1.0, 0.5, 0.0], [0.0, 0.0, 0.2]).unwrap();
    let pose_map_odom_2 = Pose3::from_xyz_rpy([2.0, 1.5, 0.0], [0.0, 0.0, 0.6]).unwrap();
    let pose_odom_base = Pose3::from_xyz_rpy([0.3, -0.1, 0.0], [0.0, 0.0, -0.1]).unwrap();
    let pose_arm_ee_1 = Pose3::from_xyz_rpy([0.2, 0.1, 0.4], [0.1, -0.2, 0.3]).unwrap();
    let pose_arm_ee_2 = Pose3::from_xyz_rpy([0.4, 0.3, 0.6], [0.3, 0.0, 0.7]).unwrap();

    for (stamp, p_mo, p_ae) in [
        (1_000_i64, pose_map_odom_1, pose_arm_ee_1),
        (2_000_i64, pose_map_odom_2, pose_arm_ee_2),
    ] {
        producer.set(p_map, p_odom, stamp, p_mo).unwrap();
        producer.set(p_odom, p_base, stamp, pose_odom_base).unwrap();
        producer.set(p_arm, p_ee, stamp, p_ae).unwrap();
    }

    let mut buf = TfPublisherBuffer::default();

    // 1. Replicate FrameManifest collected directly from producer tree.
    let frame_count = buf.collect_manifest_from_tree(&producer).unwrap();
    assert_eq!(frame_count, 8);
    let mut man_sample = vec![0u8; buf.manifest_byte_len()];
    let man_written = buf.write_manifest_into(&mut man_sample).unwrap();
    apply_tf_bytes(&consumer, &man_sample[..man_written]).unwrap();

    // 2. Replicate StaticBatch via caller slice.
    buf.push_static(TfWireSample::new_static(
        FrameKey::from_name("base_footprint"),
        FrameKey::from_name("arm_base"),
        pose_base_arm,
    ));
    buf.push_static(TfWireSample::static_from_names(
        "ee_link",
        "wrist_d405_link",
        pose_ee_wrist_old,
    ));
    buf.push_static(TfWireSample::static_from_names(
        "wrist_d405_link",
        "wrist_d405_optical",
        Pose3::BODY_TO_OPTICAL,
    ));
    buf.push_static(TfWireSample::static_from_names(
        "base_footprint",
        "temp_calib",
        pose_temp,
    ));
    let mut stat_sample = vec![0u8; buf.static_byte_len()];
    let stat_written = buf.write_static_into(&mut stat_sample).unwrap();
    apply_tf_bytes(&consumer, &stat_sample[..stat_written]).unwrap();

    // 3. Replicate DynamicBatch via caller slice.
    buf.extend_dynamic(&[
        TfWireSample::from_names("map", "odom", 1_000, pose_map_odom_1),
        TfWireSample::from_names("map", "odom", 2_000, pose_map_odom_2),
        TfWireSample::from_names("odom", "base_footprint", 1_000, pose_odom_base),
        TfWireSample::from_names("odom", "base_footprint", 2_000, pose_odom_base),
        TfWireSample::from_names("arm_base", "ee_link", 1_000, pose_arm_ee_1),
        TfWireSample::from_names("arm_base", "ee_link", 2_000, pose_arm_ee_2),
    ]);
    let mut dyn_sample = vec![0u8; buf.dynamic_byte_len()];
    let dyn_written = buf.write_dynamic_into(&mut dyn_sample).unwrap();
    apply_tf_bytes(&consumer, &dyn_sample[..dyn_written]).unwrap();

    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };
    let c_map = consumer.find_frame("map").unwrap();
    let c_opt = consumer.find_frame("wrist_d405_optical").unwrap();
    let c_base = consumer.find_frame("base_footprint").unwrap();
    let c_temp = consumer.find_frame("temp_calib").unwrap();

    let expected_old = pose_map_odom_1
        .slerp(&pose_map_odom_2, 0.5)
        .compose(&pose_odom_base)
        .compose(&pose_base_arm)
        .compose(&pose_arm_ee_1.slerp(&pose_arm_ee_2, 0.5))
        .compose(&pose_ee_wrist_old)
        .compose(&Pose3::BODY_TO_OPTICAL);
    assert_pose_close(
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        1e-12,
    );
    assert_pose_close(
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        &producer.get(p_map, p_opt, 1_500, opts).unwrap(),
        1e-12,
    );
    assert_pose_close(
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        &expected_old,
        1e-12,
    );

    // 4. Static hot-reload + versioned snapshot preservation.
    let v_before_reload = consumer.current_version();
    buf.clear_static();
    buf.push_static(TfWireSample::static_from_names(
        "ee_link",
        "wrist_d405_link",
        pose_ee_wrist_new,
    ));
    let mut reload_sample = vec![0u8; buf.static_byte_len()];
    let reload_written = buf.write_static_into(&mut reload_sample).unwrap();
    apply_tf_bytes(&consumer, &reload_sample[..reload_written]).unwrap();

    assert_pose_close(
        &consumer
            .get_at_version(c_map, c_opt, 1_500, v_before_reload, opts)
            .unwrap(),
        &expected_old,
        1e-12,
    );
    let expected_new = pose_map_odom_1
        .slerp(&pose_map_odom_2, 0.5)
        .compose(&pose_odom_base)
        .compose(&pose_base_arm)
        .compose(&pose_arm_ee_1.slerp(&pose_arm_ee_2, 0.5))
        .compose(&pose_ee_wrist_new)
        .compose(&Pose3::BODY_TO_OPTICAL);
    assert_pose_close(
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        &expected_new,
        1e-12,
    );

    // 5. Replicate RemoveEdgeBatch.
    let v_before_remove = consumer.current_version();
    buf.push_remove(TfRemoveEdge::from_names("base_footprint", "temp_calib"));
    let mut rem_sample = vec![0u8; buf.remove_byte_len()];
    let rem_written = buf.write_remove_into(&mut rem_sample).unwrap();
    apply_tf_bytes(&consumer, &rem_sample[..rem_written]).unwrap();

    assert_eq!(
        consumer.get(c_base, c_temp, 1_500, opts),
        Err(PoseTreeError::DisconnectedFrames)
    );
    assert_pose_close(
        &consumer
            .get_at_version(c_base, c_temp, 1_500, v_before_remove, opts)
            .unwrap(),
        &pose_temp,
        1e-12,
    );
}
