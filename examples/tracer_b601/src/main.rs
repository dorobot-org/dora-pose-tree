//! End-to-end validation scenario for the Tracer Mini + ReBot B601 mobile manipulator
//! equipped with an elevated mast RealSense D415 and a dorsal wrist-mounted RealSense D405.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use dora_pose_tree::{
    load_dora_nav_robot_yaml_file, load_frames_yaml_file, FrameId, FrameKey, Pose3, PoseTree,
    PoseTreeConfig, QueryMode, QueryOptions, MAX_FRAME_NAME_LEN,
};
use dora_pose_tree_sync::TfPublisherBuffer;
use dora_pose_tree_wire::{apply_wire_bytes, PacketKind, TfFrameEntry, TfWireSample};

const T0_NS: i64 = 1_700_000_000_000_000_000;
const PERIOD_50HZ_NS: i64 = 20_000_000;
const PERIOD_100HZ_NS: i64 = 10_000_000;
const IMAGE_CAPTURE_OFFSET_NS: i64 = 1_013_500_000;

fn example_asset(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn default_opts() -> QueryOptions {
    QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    }
}

fn pose_map_odom(t_sec: f64) -> Pose3 {
    Pose3::from_xyz_rpy([0.05 * t_sec, -0.02 * t_sec, 0.0], [0.0, 0.0, 0.03 * t_sec])
        .expect("valid map->odom pose")
}

fn pose_odom_base(t_sec: f64) -> Pose3 {
    Pose3::from_xyz_rpy(
        [0.40 * t_sec, 0.15 * (0.5 * t_sec).sin(), 0.0],
        [0.0, 0.0, 0.25 * t_sec],
    )
    .expect("valid odom->base_footprint pose")
}

fn pose_arm_ee(t_sec: f64) -> Pose3 {
    Pose3::from_xyz_rpy(
        [
            0.35 + 0.06 * t_sec,
            -0.08 + 0.05 * (1.2 * t_sec).sin(),
            0.30 - 0.04 * t_sec,
        ],
        [0.05 * t_sec, 0.35 + 0.10 * t_sec, -0.20 + 0.15 * t_sec],
    )
    .expect("valid arm_base->ee_link pose")
}

fn max_vec3_error(actual: &[[f64; 3]], expected: &[[f64; 3]]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0_f64, f64::max)
}

fn max_pose_error(a: &Pose3, b: &Pose3) -> f64 {
    let t_err = (0..3)
        .map(|i| (a.translation[i] - b.translation[i]).abs())
        .fold(0.0_f64, f64::max);
    let dot: f64 = (0..4).map(|i| a.rotation[i] * b.rotation[i]).sum();
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    let q_err = (0..4)
        .map(|i| (a.rotation[i] - sign * b.rotation[i]).abs())
        .fold(0.0_f64, f64::max);
    t_err.max(q_err)
}

fn frame_name_string(tree: &PoseTree, id: FrameId) -> String {
    let mut buf = [0u8; MAX_FRAME_NAME_LEN];
    let len = tree.frame_name(id, &mut buf).expect("named frame");
    std::str::from_utf8(&buf[..len])
        .expect("valid UTF-8 frame name")
        .to_string()
}

fn load_producer_static_tree() -> (PoseTree, Vec<TfWireSample>) {
    let producer = PoseTree::new(PoseTreeConfig::default());
    producer
        .find_or_create_frame("map")
        .expect("register map frame");
    producer
        .find_or_create_frame("odom")
        .expect("register odom frame");

    let mut edges = load_dora_nav_robot_yaml_file(&producer, &example_asset("robot.yaml"))
        .expect("load Tracer Mini robot.yaml");
    edges.extend(
        load_frames_yaml_file(&producer, &example_asset("frames.yaml"))
            .expect("load B601 + D415 + D405 frames.yaml"),
    );

    // Deduplicate canonical static edges (e.g. base_footprint -> front_d415 appears in both
    // robot.yaml and frames.yaml) while preserving deterministic wire ordering.
    let mut seen = BTreeSet::new();
    let mut static_samples = Vec::new();
    for (parent_id, child_id) in edges {
        let pair = (parent_id.0, child_id.0);
        if !seen.insert(pair) {
            continue;
        }
        let parent_name = frame_name_string(&producer, parent_id);
        let child_name = frame_name_string(&producer, child_id);
        let pose = producer
            .get_latest(parent_id, child_id)
            .expect("query loaded static edge");
        static_samples.push(TfWireSample::static_from_names(
            &parent_name,
            &child_name,
            pose,
        ));
    }

    (producer, static_samples)
}

#[derive(Debug)]
struct E2eSummary {
    manifest_frames: usize,
    static_edges: usize,
    dynamic_packets: usize,
    wrist_to_arm_point_err_m: f64,
    front_to_map_point_err_m: f64,
    hot_reload_point_err_m: f64,
    v_before: u64,
    v_after: u64,
}

fn run_wire_e2e() -> E2eSummary {
    let (producer, static_samples) = load_producer_static_tree();
    let consumer = PoseTree::new(PoseTreeConfig::default());
    let mut pub_buf = TfPublisherBuffer::new();

    // 1. Replicate FrameManifest + StaticBatch via DPT1 wire packets.
    producer.for_each_frame(|_, key, maybe_name| {
        if let Some(name) = maybe_name {
            pub_buf.push_manifest(
                TfFrameEntry::from_key_and_name(key, name).expect("valid manifest entry"),
            );
        }
    });
    let mut manifest_wire = vec![0u8; pub_buf.manifest_byte_len()];
    pub_buf
        .write_manifest_into(&mut manifest_wire)
        .expect("encode manifest");
    let manifest_report = apply_wire_bytes(&consumer, &manifest_wire).expect("apply manifest");
    assert_eq!(manifest_report.kind, PacketKind::FrameManifest);
    assert_eq!(manifest_report.applied, 12);

    pub_buf.extend_static(&static_samples);
    let mut static_wire = vec![0u8; pub_buf.static_byte_len()];
    pub_buf
        .write_static_into(&mut static_wire)
        .expect("encode static batch");
    let static_report = apply_wire_bytes(&consumer, &static_wire).expect("apply static batch");
    assert_eq!(static_report.kind, PacketKind::StaticBatch);
    assert_eq!(static_report.applied, static_samples.len());

    // 2. Stream 50 Hz map -> odom -> base_footprint and 100 Hz arm_base -> ee_link over 2.0 s.
    let k_map = FrameKey::from_name("map");
    let k_odom = FrameKey::from_name("odom");
    let k_base = FrameKey::from_name("base_footprint");
    let k_arm = FrameKey::from_name("arm_base");
    let k_ee = FrameKey::from_name("ee_link");

    let mut dynamic_packets = 0usize;
    for step_100hz in 0..=200_i64 {
        let stamp_ns = T0_NS + step_100hz * PERIOD_100HZ_NS;
        let t_sec = (step_100hz as f64) * 0.01;
        pub_buf.clear_dynamic();
        pub_buf.push_dynamic(TfWireSample::new(k_arm, k_ee, stamp_ns, pose_arm_ee(t_sec)));
        if step_100hz % 2 == 0 {
            pub_buf.push_dynamic(TfWireSample::new(
                k_map,
                k_odom,
                stamp_ns,
                pose_map_odom(t_sec),
            ));
            pub_buf.push_dynamic(TfWireSample::new(
                k_odom,
                k_base,
                stamp_ns,
                pose_odom_base(t_sec),
            ));
        }
        let pkt = pub_buf.finish_dynamic().expect("encode dynamic batch");
        let rep = apply_wire_bytes(&consumer, pkt).expect("apply dynamic batch");
        assert_eq!(rep.kind, PacketKind::DynamicBatch);
        dynamic_packets += 1;
    }

    // 3. Query exact image_capture_ns between 50 Hz (1.00s..1.02s, alpha=0.675)
    //    and 100 Hz (1.01s..1.02s, alpha=0.35) samples.
    let image_capture_ns = T0_NS + IMAGE_CAPTURE_OFFSET_NS;
    let alpha_50 = 13_500_000.0 / (PERIOD_50HZ_NS as f64);
    let alpha_100 = 3_500_000.0 / (PERIOD_100HZ_NS as f64);

    let gt_map_odom = pose_map_odom(1.00).slerp(&pose_map_odom(1.02), alpha_50);
    let gt_odom_base = pose_odom_base(1.00).slerp(&pose_odom_base(1.02), alpha_50);
    let gt_arm_ee = pose_arm_ee(1.01).slerp(&pose_arm_ee(1.02), alpha_100);
    let gt_base_d415 =
        Pose3::from_xyz_rpy([0.22, 0.0, 0.72], [0.0, 0.4363, 0.0]).expect("valid D415 pose");
    let gt_ee_d405 =
        Pose3::from_xyz_rpy_deg([-0.10, 0.0, 0.05], [0.0, 20.0, 0.0]).expect("valid D405 pose");

    let gt_arm_to_wrist_opt = gt_arm_ee
        .compose(&gt_ee_d405)
        .compose(&Pose3::BODY_TO_OPTICAL);
    let gt_map_to_front_opt = gt_map_odom
        .compose(&gt_odom_base)
        .compose(&gt_base_d415)
        .compose(&Pose3::BODY_TO_OPTICAL);

    let c_map = consumer.find_frame("map").expect("map frame");
    let c_arm = consumer.find_frame("arm_base").expect("arm_base frame");
    let c_front_opt = consumer
        .find_frame("front_d415_optical")
        .expect("front_d415_optical frame");
    let c_wrist_opt = consumer
        .find_frame("wrist_d405_optical")
        .expect("wrist_d405_optical frame");

    let opts = default_opts();
    let queried_wrist_to_arm = consumer
        .get(c_arm, c_wrist_opt, image_capture_ns, opts)
        .expect("query wrist_d405_optical -> arm_base");
    let queried_front_to_map = consumer
        .get(c_map, c_front_opt, image_capture_ns, opts)
        .expect("query front_d415_optical -> map");

    assert!(
        max_pose_error(&queried_wrist_to_arm, &gt_arm_to_wrist_opt) < 1e-12,
        "wrist_d405_optical -> arm_base pose error exceeded 1e-12"
    );
    assert!(
        max_pose_error(&queried_front_to_map, &gt_map_to_front_opt) < 1e-12,
        "front_d415_optical -> map pose error exceeded 1e-12"
    );

    let synthetic_wrist_pts = [[0.04, -0.02, 0.32], [-0.03, 0.05, 0.45], [0.0, 0.0, 0.25]];
    let mut wrist_pts_out = synthetic_wrist_pts;
    consumer
        .transform_points_f64(
            c_arm,
            c_wrist_opt,
            image_capture_ns,
            opts,
            &mut wrist_pts_out,
        )
        .expect("transform wrist D405 grasp points into arm_base");
    let expected_wrist_pts: Vec<[f64; 3]> = synthetic_wrist_pts
        .iter()
        .map(|p| gt_arm_to_wrist_opt.transform_point(*p))
        .collect();
    let wrist_to_arm_point_err_m = max_vec3_error(&wrist_pts_out, &expected_wrist_pts);
    assert!(
        wrist_to_arm_point_err_m < 1e-9,
        "wrist_d405_optical -> arm_base point error {wrist_to_arm_point_err_m} >= 1e-9 m"
    );

    let synthetic_front_pts = [[0.12, -0.08, 1.35], [-0.15, 0.20, 0.90], [0.0, 0.0, 1.10]];
    let mut front_pts_out = synthetic_front_pts;
    consumer
        .transform_points_f64(
            c_map,
            c_front_opt,
            image_capture_ns,
            opts,
            &mut front_pts_out,
        )
        .expect("transform front D415 points into map");
    let expected_front_pts: Vec<[f64; 3]> = synthetic_front_pts
        .iter()
        .map(|p| gt_map_to_front_opt.transform_point(*p))
        .collect();
    let front_to_map_point_err_m = max_vec3_error(&front_pts_out, &expected_front_pts);
    assert!(
        front_to_map_point_err_m < 1e-9,
        "front_d415_optical -> map point error {front_to_map_point_err_m} >= 1e-9 m"
    );

    // 4. Hot-reload updated D405 hand-eye calibration via StaticBatch and verify snapshot v_before.
    let v_before = consumer.current_version();
    let t_ee_d405_cal = Pose3::from_xyz_rpy_deg([-0.094, -0.004, 0.053], [1.2, 21.5, -0.8])
        .expect("valid recalibrated D405 pose");
    let cal_pkt = pub_buf
        .encode_static(&[TfWireSample::static_from_names(
            "ee_link",
            "wrist_d405_link",
            t_ee_d405_cal,
        )])
        .expect("encode D405 calibration hot-reload");
    let cal_rep = apply_wire_bytes(&consumer, cal_pkt).expect("apply D405 calibration hot-reload");
    assert_eq!(cal_rep.kind, PacketKind::StaticBatch);
    assert_eq!(cal_rep.applied, 1);

    let v_after = consumer.current_version();
    assert!(v_after > v_before);

    // Snapshot v_before preserves old calibration while current_version() reflects new calibration.
    let snap_before_pose = consumer
        .get_at_version(c_arm, c_wrist_opt, image_capture_ns, v_before, opts)
        .expect("query snapshot at v_before");
    assert!(
        max_pose_error(&snap_before_pose, &gt_arm_to_wrist_opt) < 1e-12,
        "snapshot v_before did not preserve pre-calibration pose"
    );

    let gt_arm_to_wrist_cal = gt_arm_ee
        .compose(&t_ee_d405_cal)
        .compose(&Pose3::BODY_TO_OPTICAL);
    let current_cal_pose = consumer
        .get(c_arm, c_wrist_opt, image_capture_ns, opts)
        .expect("query updated calibration pose");
    assert!(max_pose_error(&current_cal_pose, &gt_arm_to_wrist_cal) < 1e-12);
    assert!(
        max_pose_error(&current_cal_pose, &snap_before_pose) > 1e-3,
        "hot-reload did not noticeably update wrist D405 pose"
    );

    let mut cal_pts_out = synthetic_wrist_pts;
    consumer
        .transform_points_f64(c_arm, c_wrist_opt, image_capture_ns, opts, &mut cal_pts_out)
        .expect("transform wrist points under updated calibration");
    let expected_cal_pts: Vec<[f64; 3]> = synthetic_wrist_pts
        .iter()
        .map(|p| gt_arm_to_wrist_cal.transform_point(*p))
        .collect();
    let hot_reload_point_err_m = max_vec3_error(&cal_pts_out, &expected_cal_pts);
    assert!(hot_reload_point_err_m < 1e-9);

    // Front D415 -> map remains unchanged by wrist calibration update.
    let front_after = consumer
        .get(c_map, c_front_opt, image_capture_ns, opts)
        .expect("query front_d415_optical -> map after wrist reload");
    assert!(max_pose_error(&front_after, &gt_map_to_front_opt) < 1e-12);

    E2eSummary {
        manifest_frames: manifest_report.applied,
        static_edges: static_report.applied,
        dynamic_packets,
        wrist_to_arm_point_err_m,
        front_to_map_point_err_m,
        hot_reload_point_err_m,
        v_before,
        v_after,
    }
}

#[cfg(feature = "zenoh")]
mod zenoh_e2e {
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::time::Duration;

    use dora_pose_tree::{Pose3, PoseTree, PoseTreeConfig, QueryMode, QueryOptions};
    use dora_pose_tree_sync::{ZenohTfConfig, ZenohTfPublisher, ZenohTfSubscriber};
    use dora_pose_tree_wire::TfWireSample;

    use super::{
        load_producer_static_tree, max_pose_error, pose_arm_ee, pose_map_odom, pose_odom_base,
        IMAGE_CAPTURE_OFFSET_NS, PERIOD_100HZ_NS, PERIOD_50HZ_NS, T0_NS,
    };

    fn free_loopback_endpoint() -> String {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind ephemeral loopback port");
        let port = listener.local_addr().expect("local_addr").port();
        drop(listener);
        format!("tcp/127.0.0.1:{port}")
    }

    async fn wait_until<F>(timeout: Duration, mut pred: F)
    where
        F: FnMut() -> bool,
    {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if pred() {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for Zenoh loopback sync after {timeout:?}"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }

    pub async fn run_zenoh_loopback_e2e() {
        let endpoint = free_loopback_endpoint();
        let robot_id = "tracer_b601_e2e".to_string();
        let (producer, static_samples) = load_producer_static_tree();

        let host_cfg = ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        };
        let host_pub = ZenohTfPublisher::builder(host_cfg)
            .listen(true)
            .accept_remote_static_updates(true)
            .build()
            .await
            .expect("start Zenoh host publisher");

        let manifest_count = host_pub
            .publish_manifest_from_tree(&producer)
            .await
            .expect("publish manifests");
        assert_eq!(manifest_count, 12);

        for sample in &static_samples {
            host_pub
                .publish_static(
                    dora_pose_tree::FrameKey(sample.parent_key),
                    dora_pose_tree::FrameKey(sample.child_key),
                    sample.pose,
                )
                .await
                .expect("publish static edge");
        }

        let sub_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
        let sub_cfg = ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        };
        let sub = ZenohTfSubscriber::new(sub_cfg, sub_tree.clone())
            .await
            .expect("start Zenoh subscriber");

        wait_until(Duration::from_secs(5), || {
            let Some(base) = sub_tree.find_frame("base_footprint") else {
                return false;
            };
            let Some(front_opt) = sub_tree.find_frame("front_d415_optical") else {
                return false;
            };
            let Some(ee) = sub_tree.find_frame("ee_link") else {
                return false;
            };
            let Some(wrist_opt) = sub_tree.find_frame("wrist_d405_optical") else {
                return false;
            };
            sub_tree.get_latest(base, front_opt).is_ok()
                && sub_tree.get_latest(ee, wrist_opt).is_ok()
        })
        .await;

        // Stream dynamic 50 Hz + 100 Hz samples around 1.00s..1.03s over Zenoh.
        let mut batch = Vec::new();
        for step_100hz in 98..=104_i64 {
            let stamp_ns = T0_NS + step_100hz * PERIOD_100HZ_NS;
            let t_sec = (step_100hz as f64) * 0.01;
            batch.push(TfWireSample::from_names(
                "arm_base",
                "ee_link",
                stamp_ns,
                pose_arm_ee(t_sec),
            ));
            if step_100hz % 2 == 0 {
                batch.push(TfWireSample::from_names(
                    "map",
                    "odom",
                    stamp_ns,
                    pose_map_odom(t_sec),
                ));
                batch.push(TfWireSample::from_names(
                    "odom",
                    "base_footprint",
                    stamp_ns,
                    pose_odom_base(t_sec),
                ));
            }
        }
        host_pub
            .publish_dynamic(&batch)
            .await
            .expect("publish dynamic batch over Zenoh");

        let image_capture_ns = T0_NS + IMAGE_CAPTURE_OFFSET_NS;
        let opts = QueryOptions {
            mode: QueryMode::Interpolate,
            max_extrapolation_ns: None,
        };
        wait_until(Duration::from_secs(5), || {
            let (Some(map), Some(arm), Some(front_opt), Some(wrist_opt)) = (
                sub_tree.find_frame("map"),
                sub_tree.find_frame("arm_base"),
                sub_tree.find_frame("front_d415_optical"),
                sub_tree.find_frame("wrist_d405_optical"),
            ) else {
                return false;
            };
            sub_tree.get(arm, wrist_opt, image_capture_ns, opts).is_ok()
                && sub_tree.get(map, front_opt, image_capture_ns, opts).is_ok()
        })
        .await;

        let alpha_50 = 13_500_000.0 / (PERIOD_50HZ_NS as f64);
        let alpha_100 = 3_500_000.0 / (PERIOD_100HZ_NS as f64);
        let gt_arm_ee = pose_arm_ee(1.01).slerp(&pose_arm_ee(1.02), alpha_100);
        let gt_ee_d405 =
            Pose3::from_xyz_rpy_deg([-0.10, 0.0, 0.05], [0.0, 20.0, 0.0]).expect("valid D405");
        let gt_arm_wrist = gt_arm_ee
            .compose(&gt_ee_d405)
            .compose(&Pose3::BODY_TO_OPTICAL);
        let gt_map_front = pose_map_odom(1.00)
            .slerp(&pose_map_odom(1.02), alpha_50)
            .compose(&pose_odom_base(1.00).slerp(&pose_odom_base(1.02), alpha_50))
            .compose(&Pose3::from_xyz_rpy([0.22, 0.0, 0.72], [0.0, 0.4363, 0.0]).unwrap())
            .compose(&Pose3::BODY_TO_OPTICAL);

        let z_arm = sub_tree.find_frame("arm_base").unwrap();
        let z_wrist = sub_tree.find_frame("wrist_d405_optical").unwrap();
        let z_map = sub_tree.find_frame("map").unwrap();
        let z_front = sub_tree.find_frame("front_d415_optical").unwrap();

        assert!(
            max_pose_error(
                &sub_tree
                    .get(z_arm, z_wrist, image_capture_ns, opts)
                    .unwrap(),
                &gt_arm_wrist
            ) < 1e-12
        );
        assert!(
            max_pose_error(
                &sub_tree
                    .get(z_map, z_front, image_capture_ns, opts)
                    .unwrap(),
                &gt_map_front
            ) < 1e-12
        );

        // Transient calibration tool hot-reloads ee_link -> wrist_d405_link over Zenoh.
        let v_before = sub_tree.current_version();
        let t_ee_d405_cal = Pose3::from_xyz_rpy_deg([-0.094, -0.004, 0.053], [1.2, 21.5, -0.8])
            .expect("valid cal pose");
        let cal_pub = ZenohTfPublisher::new(ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        })
        .await
        .expect("start calibration publisher");
        assert!(cal_pub.wait_for_peers(Duration::from_secs(3)).await);
        cal_pub
            .publish_static("ee_link", "wrist_d405_link", t_ee_d405_cal)
            .await
            .expect("publish calibration hot-reload");

        let gt_arm_wrist_cal = gt_arm_ee
            .compose(&t_ee_d405_cal)
            .compose(&Pose3::BODY_TO_OPTICAL);
        wait_until(Duration::from_secs(5), || {
            host_pub.mirrored_static_updates() >= 1
                && sub_tree
                    .get(z_arm, z_wrist, image_capture_ns, opts)
                    .is_ok_and(|p| max_pose_error(&p, &gt_arm_wrist_cal) < 1e-12)
        })
        .await;

        // Snapshot v_before stays isolated on the Zenoh-replicated consumer tree.
        let snap_before = sub_tree
            .get_at_version(z_arm, z_wrist, image_capture_ns, v_before, opts)
            .expect("query Zenoh snapshot v_before");
        assert!(max_pose_error(&snap_before, &gt_arm_wrist) < 1e-12);

        cal_pub.close().await.expect("close cal_pub");
        sub.close().await.expect("close subscriber");
        host_pub.close().await.expect("close host_pub");
    }
}

fn main() {
    let summary = run_wire_e2e();
    println!(
        "Tracer Mini + B601 Wire E2E PASS: manifests={} static_edges={} dynamic_packets={} \
         wrist_d405_optical->arm_base_err={:.3e} m front_d415_optical->map_err={:.3e} m \
         hot_reload_err={:.3e} m versions={}->{}",
        summary.manifest_frames,
        summary.static_edges,
        summary.dynamic_packets,
        summary.wrist_to_arm_point_err_m,
        summary.front_to_map_point_err_m,
        summary.hot_reload_point_err_m,
        summary.v_before,
        summary.v_after,
    );

    #[cfg(feature = "zenoh")]
    {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("build Tokio runtime");
        rt.block_on(zenoh_e2e::run_zenoh_loopback_e2e());
        println!("Tracer Mini + B601 Zenoh loopback E2E PASS");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tracer_b601_wire_e2e_and_calibration_hot_reload() {
        let summary = run_wire_e2e();
        assert_eq!(summary.manifest_frames, 12);
        assert_eq!(summary.static_edges, 8);
        assert!(summary.wrist_to_arm_point_err_m < 1e-9);
        assert!(summary.front_to_map_point_err_m < 1e-9);
        assert!(summary.hot_reload_point_err_m < 1e-9);
        assert!(summary.v_after > summary.v_before);
    }

    #[cfg(feature = "zenoh")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tracer_b601_zenoh_loopback_e2e() {
        zenoh_e2e::run_zenoh_loopback_e2e().await;
    }
}
