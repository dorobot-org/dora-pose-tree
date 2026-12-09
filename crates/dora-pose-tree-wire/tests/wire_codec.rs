use core::mem::{align_of, size_of};

use bytemuck::Zeroable;
use dora_pose_tree::{
    FrameKey, Pose3, PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions,
    MAX_FRAME_NAME_LEN,
};
use dora_pose_tree_wire::{
    apply_wire_bytes, decode_dynamic_batch, decode_header, decode_manifest, decode_packet,
    decode_remove_batch, decode_static_batch, encode_dynamic_batch, encode_manifest,
    encode_remove_batch, encode_static_batch, encoded_size, ApplyReport, DecodedPacket, PacketKind,
    TfFrameEntry, TfPacketHeader, TfRemoveEdge, TfWireSample, WireError, DPT1_MAGIC, DPT1_VERSION,
};

#[repr(C, align(8))]
struct AlignedBuf<const N: usize>([u8; N]);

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
fn test_struct_sizes_and_alignment() {
    assert_eq!(DPT1_MAGIC, *b"DPT1");
    assert_eq!(DPT1_VERSION, 1);

    assert_eq!(size_of::<TfPacketHeader>(), 16);
    assert_eq!(align_of::<TfPacketHeader>(), 4);
    assert_eq!(size_of::<TfPacketHeader>() % 8, 0);

    assert_eq!(size_of::<TfWireSample>(), 80);
    assert_eq!(align_of::<TfWireSample>(), 8);

    assert_eq!(size_of::<TfFrameEntry>(), 80);
    assert_eq!(align_of::<TfFrameEntry>(), 8);

    assert_eq!(size_of::<TfRemoveEdge>(), 16);
    assert_eq!(align_of::<TfRemoveEdge>(), 8);

    assert_eq!(PacketKind::from_u16(1), Some(PacketKind::DynamicBatch));
    assert_eq!(PacketKind::from_u16(2), Some(PacketKind::StaticBatch));
    assert_eq!(PacketKind::from_u16(3), Some(PacketKind::FrameManifest));
    assert_eq!(PacketKind::from_u16(4), Some(PacketKind::RemoveEdgeBatch));
    assert_eq!(PacketKind::from_u16(0), None);
    assert_eq!(PacketKind::from_u16(5), None);

    assert_eq!(encoded_size(PacketKind::DynamicBatch, 0), 16);
    assert_eq!(encoded_size(PacketKind::DynamicBatch, 3), 16 + 3 * 80);
    assert_eq!(encoded_size(PacketKind::StaticBatch, 2), 16 + 2 * 80);
    assert_eq!(encoded_size(PacketKind::FrameManifest, 4), 16 + 4 * 80);
    assert_eq!(encoded_size(PacketKind::RemoveEdgeBatch, 5), 16 + 5 * 16);

    // Ensure bytemuck::Pod & Zeroable work cleanly on all wire structs.
    let hdr = TfPacketHeader::new(PacketKind::DynamicBatch, 2);
    assert_eq!(bytemuck::bytes_of(&hdr).len(), 16);
    assert_eq!(TfWireSample::zeroed().stamp_ns, 0);
    assert_eq!(TfFrameEntry::zeroed().name_len, 0);
    assert_eq!(TfRemoveEdge::zeroed().parent_key, 0);
}

#[test]
fn test_round_trip_all_four_packet_kinds() {
    let producer = PoseTree::new(PoseTreeConfig::default());
    let consumer = PoseTree::new(PoseTreeConfig::default());

    let frame_names = [
        "map",
        "odom",
        "base_footprint",
        "arm_base",
        "ee_link",
        "wrist_d405_optical",
        "temp_debug",
    ];
    for name in frame_names {
        producer.find_or_create_frame(name).unwrap();
    }

    let manifest_entries: Vec<TfFrameEntry> = frame_names
        .iter()
        .map(|name| TfFrameEntry::from_name(name).unwrap())
        .collect();
    let mut manifest_buf = AlignedBuf([0u8; 1024]);
    let manifest_len = encode_manifest(&manifest_entries, &mut manifest_buf.0).unwrap();
    assert_eq!(
        manifest_len,
        encoded_size(PacketKind::FrameManifest, manifest_entries.len())
    );

    let (hdr, payload) = decode_header(&manifest_buf.0[..manifest_len]).unwrap();
    assert_eq!(hdr.magic, DPT1_MAGIC);
    assert_eq!(hdr.version, DPT1_VERSION);
    assert_eq!(hdr.packet_kind().unwrap(), PacketKind::FrameManifest);
    assert_eq!(hdr.count, manifest_entries.len() as u32);
    assert_eq!(payload.len(), manifest_entries.len() * 80);

    let decoded_manifest = decode_manifest(&manifest_buf.0[..manifest_len]).unwrap();
    assert!(decoded_manifest.is_aligned());
    assert_eq!(decoded_manifest.len(), manifest_entries.len());
    assert_eq!(
        decoded_manifest.get(5).unwrap().name_str().unwrap(),
        "wrist_d405_optical"
    );

    let report = apply_wire_bytes(&consumer, &manifest_buf.0[..manifest_len]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::FrameManifest,
            applied: manifest_entries.len(),
        }
    );

    // Static mounts
    let p_base_arm = Pose3::from_xyz_rpy([0.15, 0.0, 0.25], [0.0, 0.0, 0.0]).unwrap();
    let p_ee_opt = Pose3::from_xyz_rpy([0.04, 0.0, 0.06], [0.0, -0.1, 0.0])
        .unwrap()
        .compose(&Pose3::BODY_TO_OPTICAL);
    let static_samples = [
        TfWireSample::static_from_names("base_footprint", "arm_base", p_base_arm),
        TfWireSample::static_from_names("ee_link", "wrist_d405_optical", p_ee_opt),
        TfWireSample::static_from_names("base_footprint", "temp_debug", Pose3::identity()),
    ];
    let mut static_buf = AlignedBuf([0u8; 512]);
    let static_len = encode_static_batch(&static_samples, &mut static_buf.0).unwrap();
    let decoded_static = decode_static_batch(&static_buf.0[..static_len]).unwrap();
    assert!(decoded_static.is_aligned());
    assert_eq!(decoded_static.len(), 3);

    let report = apply_wire_bytes(&consumer, &static_buf.0[..static_len]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::StaticBatch,
            applied: 3,
        }
    );

    // Dynamic transforms at t=1000 and t=2000
    let p_map_odom_1 = Pose3::from_xyz_rpy([1.0, 0.5, 0.0], [0.0, 0.0, 0.2]).unwrap();
    let p_map_odom_2 = Pose3::from_xyz_rpy([2.0, 1.5, 0.0], [0.0, 0.0, 0.6]).unwrap();
    let p_odom_base = Pose3::from_xyz_rpy([0.3, -0.1, 0.0], [0.0, 0.0, -0.1]).unwrap();
    let p_arm_ee_1 = Pose3::from_xyz_rpy([0.2, 0.1, 0.4], [0.1, -0.2, 0.3]).unwrap();
    let p_arm_ee_2 = Pose3::from_xyz_rpy([0.4, 0.3, 0.6], [0.3, 0.0, 0.7]).unwrap();

    let dyn_samples = [
        TfWireSample::from_names("map", "odom", 1_000, p_map_odom_1),
        TfWireSample::from_names("map", "odom", 2_000, p_map_odom_2),
        TfWireSample::from_names("odom", "base_footprint", 1_000, p_odom_base),
        TfWireSample::from_names("odom", "base_footprint", 2_000, p_odom_base),
        TfWireSample::from_names("arm_base", "ee_link", 1_000, p_arm_ee_1),
        TfWireSample::from_names("arm_base", "ee_link", 2_000, p_arm_ee_2),
    ];

    for s in &dyn_samples {
        let p = producer
            .find_or_create_frame_by_key(FrameKey(s.parent_key))
            .unwrap();
        let c = producer
            .find_or_create_frame_by_key(FrameKey(s.child_key))
            .unwrap();
        producer.set(p, c, s.stamp_ns, s.pose).unwrap();
    }
    producer
        .set_static(
            producer.find_frame("base_footprint").unwrap(),
            producer.find_frame("arm_base").unwrap(),
            p_base_arm,
        )
        .unwrap();
    producer
        .set_static(
            producer.find_frame("ee_link").unwrap(),
            producer.find_frame("wrist_d405_optical").unwrap(),
            p_ee_opt,
        )
        .unwrap();

    let mut dyn_buf = AlignedBuf([0u8; 1024]);
    let dyn_len = encode_dynamic_batch(&dyn_samples, &mut dyn_buf.0).unwrap();
    let decoded_dyn = decode_dynamic_batch(&dyn_buf.0[..dyn_len]).unwrap();
    assert!(decoded_dyn.is_aligned());
    assert_eq!(decoded_dyn.len(), dyn_samples.len());

    let report = apply_wire_bytes(&consumer, &dyn_buf.0[..dyn_len]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::DynamicBatch,
            applied: dyn_samples.len(),
        }
    );

    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };
    let p_pose = producer
        .get(
            producer.find_frame("map").unwrap(),
            producer.find_frame("wrist_d405_optical").unwrap(),
            1_500,
            opts,
        )
        .unwrap();
    let c_pose = consumer
        .get(
            consumer.find_frame("map").unwrap(),
            consumer.find_frame("wrist_d405_optical").unwrap(),
            1_500,
            opts,
        )
        .unwrap();
    assert_pose_close(&p_pose, &c_pose, 1e-12);

    let expected = p_map_odom_1
        .slerp(&p_map_odom_2, 0.5)
        .compose(&p_odom_base)
        .compose(&p_base_arm)
        .compose(&p_arm_ee_1.slerp(&p_arm_ee_2, 0.5))
        .compose(&p_ee_opt);
    assert_pose_close(&c_pose, &expected, 1e-12);

    // Snapshot version before static hot-reload & edge removal
    let ver_before_hot_reload = consumer.current_version();

    // Hot-reload wrist_d405_optical calibration via StaticBatch
    let p_ee_opt_reloaded = Pose3::from_xyz_rpy([0.045, 0.005, 0.062], [0.02, -0.08, 0.01])
        .unwrap()
        .compose(&Pose3::BODY_TO_OPTICAL);
    let reload_samples = [TfWireSample::static_from_names(
        "ee_link",
        "wrist_d405_optical",
        p_ee_opt_reloaded,
    )];
    let reload_len = encode_static_batch(&reload_samples, &mut static_buf.0).unwrap();
    let report = apply_wire_bytes(&consumer, &static_buf.0[..reload_len]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::StaticBatch,
            applied: 1,
        }
    );

    // Snapshot before hot-reload still yields original calibration; current version sees updated pose
    let c_map = consumer.find_frame("map").unwrap();
    let c_opt = consumer.find_frame("wrist_d405_optical").unwrap();
    assert_pose_close(
        &consumer
            .get_at_version(c_map, c_opt, 1_500, ver_before_hot_reload, opts)
            .unwrap(),
        &expected,
        1e-12,
    );
    let expected_reloaded = p_map_odom_1
        .slerp(&p_map_odom_2, 0.5)
        .compose(&p_odom_base)
        .compose(&p_base_arm)
        .compose(&p_arm_ee_1.slerp(&p_arm_ee_2, 0.5))
        .compose(&p_ee_opt_reloaded);
    assert_pose_close(
        &consumer.get(c_map, c_opt, 1_500, opts).unwrap(),
        &expected_reloaded,
        1e-12,
    );

    // Reversed dynamic sample (ee_link -> arm_base) inverts into canonical edge orientation
    let p_arm_ee_3 = Pose3::from_xyz_rpy([0.5, 0.2, 0.7], [0.0, 0.1, -0.2]).unwrap();
    let rev_samples = [TfWireSample::from_names(
        "ee_link",
        "arm_base",
        3_000,
        p_arm_ee_3.inverse(),
    )];
    let rev_len = encode_dynamic_batch(&rev_samples, &mut dyn_buf.0).unwrap();
    apply_wire_bytes(&consumer, &dyn_buf.0[..rev_len]).unwrap();
    let c_arm = consumer.find_frame("arm_base").unwrap();
    let c_ee = consumer.find_frame("ee_link").unwrap();
    assert_pose_close(
        &consumer.get(c_arm, c_ee, 3_000, opts).unwrap(),
        &p_arm_ee_3,
        1e-12,
    );

    // Snapshot version before edge removal
    let ver_before_remove = consumer.current_version();

    // Remove temp_debug edge via RemoveEdgeBatch
    let removals = [TfRemoveEdge::from_names("base_footprint", "temp_debug")];
    let mut rem_buf = AlignedBuf([0u8; 128]);
    let rem_len = encode_remove_batch(&removals, &mut rem_buf.0).unwrap();
    let decoded_rem = decode_remove_batch(&rem_buf.0[..rem_len]).unwrap();
    assert!(decoded_rem.is_aligned());
    assert_eq!(decoded_rem.len(), 1);

    let report = apply_wire_bytes(&consumer, &rem_buf.0[..rem_len]).unwrap();
    assert_eq!(
        report,
        ApplyReport {
            kind: PacketKind::RemoveEdgeBatch,
            applied: 1,
        }
    );

    let c_base = consumer.find_frame("base_footprint").unwrap();
    let c_temp = consumer.find_frame("temp_debug").unwrap();
    assert_eq!(
        consumer.get(c_base, c_temp, 1_500, opts),
        Err(PoseTreeError::DisconnectedFrames)
    );
    // Prior version snapshot still sees the edge
    assert!(consumer
        .get_at_version(c_base, c_temp, 1_500, ver_before_remove, opts)
        .is_ok());

    // Empty batches (0 records, 16-byte header) round-trip cleanly
    let mut empty_buf = AlignedBuf([0u8; 32]);
    let empty_len = encode_dynamic_batch(&[], &mut empty_buf.0).unwrap();
    assert_eq!(empty_len, 16);
    assert_eq!(
        apply_wire_bytes(&consumer, &empty_buf.0[..empty_len]).unwrap(),
        ApplyReport {
            kind: PacketKind::DynamicBatch,
            applied: 0,
        }
    );

    // Exact 64-byte frame name (boundary of MAX_FRAME_NAME_LEN) round-trips cleanly
    let max_name = "f".repeat(MAX_FRAME_NAME_LEN);
    let max_entry = TfFrameEntry::from_name(&max_name).unwrap();
    assert_eq!(max_entry.name_str().unwrap(), max_name);
    let max_len = encode_manifest(&[max_entry], &mut manifest_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&consumer, &manifest_buf.0[..max_len]).unwrap(),
        ApplyReport {
            kind: PacketKind::FrameManifest,
            applied: 1,
        }
    );
    assert!(consumer.find_frame(&max_name).is_some());
}

#[test]
fn test_late_manifest_names_placeholder_frames() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    let p_mount = Pose3::from_xyz_rpy([0.05, -0.02, 0.12], [0.0, 0.25, 0.0]).unwrap();
    let p_ee = Pose3::from_xyz_rpy([0.3, 0.1, 0.5], [0.0, 0.0, 0.4]).unwrap();

    let dyn_samples = [TfWireSample::from_names(
        "arm_base", "ee_link", 10_000, p_ee,
    )];
    let static_samples = [TfWireSample::static_from_names(
        "ee_link",
        "wrist_d405_optical",
        p_mount,
    )];

    let mut dyn_buf = AlignedBuf([0u8; 256]);
    let dyn_len = encode_dynamic_batch(&dyn_samples, &mut dyn_buf.0).unwrap();
    apply_wire_bytes(&tree, &dyn_buf.0[..dyn_len]).unwrap();

    let mut static_buf = AlignedBuf([0u8; 256]);
    let static_len = encode_static_batch(&static_samples, &mut static_buf.0).unwrap();
    apply_wire_bytes(&tree, &static_buf.0[..static_len]).unwrap();

    // Frames are still unnamed placeholders
    assert_eq!(tree.find_frame("arm_base"), None);
    assert_eq!(tree.find_frame("ee_link"), None);
    assert_eq!(tree.find_frame("wrist_d405_optical"), None);

    // Late FrameManifest names the placeholders in place
    let manifest = [
        TfFrameEntry::from_name("arm_base").unwrap(),
        TfFrameEntry::from_name("ee_link").unwrap(),
        TfFrameEntry::from_name("wrist_d405_optical").unwrap(),
    ];
    let mut man_buf = AlignedBuf([0u8; 512]);
    let man_len = encode_manifest(&manifest, &mut man_buf.0).unwrap();
    apply_wire_bytes(&tree, &man_buf.0[..man_len]).unwrap();

    let arm_id = tree.find_frame("arm_base").unwrap();
    let opt_id = tree.find_frame("wrist_d405_optical").unwrap();

    let mut name_buf = [0u8; MAX_FRAME_NAME_LEN];
    let n = tree.frame_name(opt_id, &mut name_buf).unwrap();
    assert_eq!(&name_buf[..n], b"wrist_d405_optical");

    let resolved = tree
        .get(arm_id, opt_id, 10_000, QueryOptions::default())
        .unwrap();
    assert_pose_close(&resolved, &p_ee.compose(&p_mount), 1e-12);
}

#[test]
fn test_unaligned_and_corrupt_buffers() {
    let p_a_b = Pose3::from_xyz_rpy([0.5, -0.2, 1.1], [0.1, -0.2, 0.3]).unwrap();
    let samples = [
        TfWireSample::from_names("frame_a", "frame_b", 5_000, p_a_b),
        TfWireSample::from_names("frame_b", "frame_c", 5_000, Pose3::BODY_TO_OPTICAL),
    ];

    let mut backing = AlignedBuf([0u8; 512]);
    // Test offsets +1 (1-byte unaligned), +3, +4 (header 4-aligned, payload unaligned), and +7
    for offset in [1usize, 3, 4, 7] {
        let len = encode_dynamic_batch(&samples, &mut backing.0[offset..]).unwrap();
        let unaligned_slice = &backing.0[offset..offset + len];

        let decoded = decode_packet(unaligned_slice).unwrap();
        match decoded {
            DecodedPacket::DynamicBatch(records) => {
                assert!(!records.is_aligned());
                assert_eq!(records.len(), 2);
                assert!(!records.is_empty());
                assert!(records.as_aligned().is_none());
                assert!(records.get(2).is_none());
                assert_eq!(records.iter().len(), 2);
                let rev_items: Vec<TfWireSample> = records.iter().rev().collect();
                assert_eq!(rev_items.len(), 2);
                assert_pose_close(&rev_items[0].pose, &Pose3::BODY_TO_OPTICAL, 1e-12);
                let items: Vec<TfWireSample> = (&records).into_iter().collect();
                assert_eq!(items.len(), 2);
                assert_eq!(items[0].parent_key, FrameKey::from_name("frame_a").0);
                assert_pose_close(&items[0].pose, &p_a_b, 1e-12);
                assert_pose_close(&items[1].pose, &Pose3::BODY_TO_OPTICAL, 1e-12);
            }
            other => panic!("unexpected packet kind: {:?}", other.kind()),
        }

        let tree = PoseTree::new(PoseTreeConfig::default());
        let man = [
            TfFrameEntry::from_name("frame_a").unwrap(),
            TfFrameEntry::from_name("frame_b").unwrap(),
            TfFrameEntry::from_name("frame_c").unwrap(),
        ];
        let mut man_buf = AlignedBuf([0u8; 512]);
        let man_len = encode_manifest(&man, &mut man_buf.0[offset..]).unwrap();
        apply_wire_bytes(&tree, &man_buf.0[offset..offset + man_len]).unwrap();

        let report = apply_wire_bytes(&tree, unaligned_slice).unwrap();
        assert_eq!(
            report,
            ApplyReport {
                kind: PacketKind::DynamicBatch,
                applied: 2,
            }
        );

        let a = tree.find_frame("frame_a").unwrap();
        let c = tree.find_frame("frame_c").unwrap();
        let got = tree.get(a, c, 5_000, QueryOptions::default()).unwrap();
        assert_pose_close(&got, &p_a_b.compose(&Pose3::BODY_TO_OPTICAL), 1e-12);
    }

    // Encode valid packet into aligned buffer for corruption tests
    let mut pkt = AlignedBuf([0u8; 512]);
    let pkt_len = encode_dynamic_batch(&samples, &mut pkt.0).unwrap();
    let tree = PoseTree::new(PoseTreeConfig::default());

    // 1. Undersized output buffer during encode
    let mut tiny = [0u8; 20];
    assert_eq!(
        encode_dynamic_batch(&samples, &mut tiny),
        Err(WireError::BufferTooSmall {
            required: encoded_size(PacketKind::DynamicBatch, 2),
            actual: 20,
        })
    );

    // 2. Truncated header (< 16 bytes)
    assert_eq!(
        apply_wire_bytes(&tree, &pkt.0[..0]),
        Err(WireError::TruncatedPacket {
            expected: 16,
            actual: 0,
        })
    );
    assert_eq!(
        apply_wire_bytes(&tree, &pkt.0[..15]),
        Err(WireError::TruncatedPacket {
            expected: 16,
            actual: 15,
        })
    );

    // 3. Truncated payload
    assert_eq!(
        apply_wire_bytes(&tree, &pkt.0[..pkt_len - 1]),
        Err(WireError::TruncatedPacket {
            expected: pkt_len,
            actual: pkt_len - 1,
        })
    );

    // 4. Trailing garbage bytes
    let mut trailing = pkt.0;
    trailing[pkt_len] = 0xAA;
    assert_eq!(
        apply_wire_bytes(&tree, &trailing[..pkt_len + 1]),
        Err(WireError::TrailingBytes {
            expected: pkt_len,
            actual: pkt_len + 1,
        })
    );

    // 5. Wrong magic
    let mut bad_magic = pkt.0;
    bad_magic[3] = b'9';
    assert_eq!(
        apply_wire_bytes(&tree, &bad_magic[..pkt_len]),
        Err(WireError::InvalidMagic(*b"DPT9"))
    );

    // 6. Wrong version
    let mut bad_ver = pkt.0;
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        apply_wire_bytes(&tree, &bad_ver[..pkt_len]),
        Err(WireError::UnsupportedVersion(2))
    );

    // 7. Unknown packet kind
    let mut bad_kind = pkt.0;
    bad_kind[6..8].copy_from_slice(&99u16.to_le_bytes());
    assert_eq!(
        apply_wire_bytes(&tree, &bad_kind[..pkt_len]),
        Err(WireError::UnknownPacketKind(99))
    );

    // 8. Unexpected packet kind on typed decoders
    assert_eq!(
        decode_static_batch(&pkt.0[..pkt_len]).unwrap_err(),
        WireError::UnexpectedPacketKind {
            expected: PacketKind::StaticBatch,
            actual: PacketKind::DynamicBatch,
        }
    );
    assert_eq!(
        decode_manifest(&pkt.0[..pkt_len]).unwrap_err(),
        WireError::UnexpectedPacketKind {
            expected: PacketKind::FrameManifest,
            actual: PacketKind::DynamicBatch,
        }
    );
    assert_eq!(
        decode_remove_batch(&pkt.0[..pkt_len]).unwrap_err(),
        WireError::UnexpectedPacketKind {
            expected: PacketKind::RemoveEdgeBatch,
            actual: PacketKind::DynamicBatch,
        }
    );
    let mut empty_stat_buf = AlignedBuf([0u8; 32]);
    let empty_stat_len = encode_static_batch(&[], &mut empty_stat_buf.0).unwrap();
    assert_eq!(
        decode_dynamic_batch(&empty_stat_buf.0[..empty_stat_len]).unwrap_err(),
        WireError::UnexpectedPacketKind {
            expected: PacketKind::DynamicBatch,
            actual: PacketKind::StaticBatch,
        }
    );

    // Ensure WireError Display & Error::source work cleanly without panicking
    let err_tree = WireError::Tree(PoseTreeError::InvalidPose);
    assert!(!err_tree.to_string().is_empty());
    assert!(std::error::Error::source(&err_tree).is_some());
    assert!(std::error::Error::source(&WireError::InvalidUtf8).is_none());

    // 9. TfFrameEntry validation: name_len > 64, invalid UTF-8, empty, NUL, key mismatch
    let mut bad_len_entry = TfFrameEntry::from_name("valid_frame").unwrap();
    bad_len_entry.name_len = (MAX_FRAME_NAME_LEN as u32) + 1;
    let mut bad_man_buf = AlignedBuf([0u8; 256]);
    let bad_man_len = encode_manifest(&[bad_len_entry], &mut bad_man_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_man_buf.0[..bad_man_len]),
        Err(WireError::InvalidNameLength(65))
    );

    let mut bad_utf8_entry = TfFrameEntry::from_name("valid_frame").unwrap();
    bad_utf8_entry.name_len = 4;
    bad_utf8_entry.name_utf8[0..4].copy_from_slice(&[0xff, 0xfe, 0x80, 0x81]);
    let bad_utf8_len = encode_manifest(&[bad_utf8_entry], &mut bad_man_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_man_buf.0[..bad_utf8_len]),
        Err(WireError::InvalidUtf8)
    );

    let empty_entry = TfFrameEntry::zeroed();
    let empty_man_len = encode_manifest(&[empty_entry], &mut bad_man_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_man_buf.0[..empty_man_len]),
        Err(WireError::Tree(PoseTreeError::InvalidFrameName))
    );

    let mut nul_entry = TfFrameEntry::from_name("ab").unwrap();
    nul_entry.name_utf8[1] = 0;
    nul_entry.key = FrameKey::from_name("a\0").0;
    let nul_man_len = encode_manifest(&[nul_entry], &mut bad_man_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_man_buf.0[..nul_man_len]),
        Err(WireError::Tree(PoseTreeError::InvalidFrameName))
    );

    let mut wrong_key_entry = TfFrameEntry::from_name("good_name").unwrap();
    wrong_key_entry.key ^= 1;
    let wrong_key_len = encode_manifest(&[wrong_key_entry], &mut bad_man_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_man_buf.0[..wrong_key_len]),
        Err(WireError::Tree(PoseTreeError::KeyCollision))
    );

    assert_eq!(
        TfFrameEntry::from_name(""),
        Err(WireError::Tree(PoseTreeError::InvalidFrameName))
    );
    assert_eq!(
        TfFrameEntry::from_name("bad\0name"),
        Err(WireError::Tree(PoseTreeError::InvalidFrameName))
    );
    assert_eq!(
        TfFrameEntry::from_name(&"x".repeat(65)),
        Err(WireError::InvalidNameLength(65))
    );

    // 10. Invalid Pose3 in sample does not partially mutate tree
    let ver_before = tree.current_version();
    let bad_samples = [
        TfWireSample::from_names("clean_a", "clean_b", 10, Pose3::identity()),
        TfWireSample::from_names(
            "clean_b",
            "clean_c",
            10,
            Pose3 {
                translation: [f64::NAN, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
        ),
    ];
    let mut bad_dyn_buf = AlignedBuf([0u8; 256]);
    let bad_dyn_len = encode_dynamic_batch(&bad_samples, &mut bad_dyn_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &bad_dyn_buf.0[..bad_dyn_len]),
        Err(WireError::Tree(PoseTreeError::InvalidPose))
    );
    assert_eq!(tree.current_version(), ver_before);

    // 11. RemoveEdgeBatch for unknown frames fails cleanly without allocating orphan frames
    let unknown_rem = [TfRemoveEdge::from_names("never_seen_a", "never_seen_b")];
    let mut rem_buf = AlignedBuf([0u8; 64]);
    let rem_len = encode_remove_batch(&unknown_rem, &mut rem_buf.0).unwrap();
    assert_eq!(
        apply_wire_bytes(&tree, &rem_buf.0[..rem_len]),
        Err(WireError::Tree(PoseTreeError::UnknownFrame))
    );
    let mut count = 0usize;
    tree.for_each_frame(|_, _, _| count += 1);
    assert_eq!(count, 0);
}
