#![cfg(feature = "zenoh")]

use std::fs;
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dora_pose_tree::{
    FrameKey, Pose3, PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions,
};
use dora_pose_tree_sync::{
    dynamic_key_expr, manifest_key_expr, remove_key_expr, static_edge_key_expr, TfWireSample,
    WireError, ZenohTfConfig, ZenohTfError, ZenohTfPublisher, ZenohTfSubscriber,
};

fn free_tcp_endpoint() -> String {
    static NEXT_PORT: OnceLock<AtomicU16> = OnceLock::new();
    let counter = NEXT_PORT.get_or_init(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u16)
            .unwrap_or(0);
        let seed = 32_000_u16.wrapping_add((std::process::id() as u16 ^ nanos) % 16_000);
        AtomicU16::new(seed)
    });
    for _ in 0..1024 {
        let port = counter.fetch_add(1, Ordering::Relaxed);
        if port < 1024 {
            continue;
        }
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) {
            drop(listener);
            return format!("tcp/127.0.0.1:{port}");
        }
    }
    panic!("failed to allocate an unused loopback TCP port");
}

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
            "timed out waiting for Zenoh sync condition after {timeout:?}"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

#[test]
fn test_zenoh_key_expressions_format() {
    let robot = "tracer_b601";
    let p_key = FrameKey::from_name("ee_link");
    let c_key = FrameKey::from_name("wrist_d405_link");

    assert_eq!(dynamic_key_expr(robot), "dora/tf/tracer_b601/dynamic");
    assert_eq!(remove_key_expr(robot), "dora/tf/tracer_b601/remove");
    assert_eq!(
        static_edge_key_expr(robot, p_key, c_key),
        format!(
            "dora/tf/tracer_b601/static/{:016x}/{:016x}",
            p_key.0, c_key.0
        )
    );
    assert_eq!(
        manifest_key_expr(robot, p_key),
        format!("dora/tf/tracer_b601/manifest/{:016x}", p_key.0)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_zenoh_late_joiner_receives_static_and_calibration_hot_reload() {
    let endpoint = free_tcp_endpoint();
    let robot_id = "tracer_b601".to_string();

    let pose_base_arm = Pose3::from_xyz_rpy([0.15, 0.0, 0.25], [0.0, 0.0, 0.0]).unwrap();
    let pose_ee_wrist_old = Pose3::from_xyz_rpy([0.04, 0.0, 0.06], [0.0, -0.1, 0.0]).unwrap();
    let pose_ee_wrist_new =
        Pose3::from_xyz_rpy([0.048, -0.004, 0.064], [0.03, -0.07, 0.02]).unwrap();

    // Publisher A: persistent robot static host + authority (listens on loopback TCP, no multicast).
    let cfg_a = ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    };
    let pub_a = ZenohTfPublisher::builder(cfg_a)
        .listen(true)
        .accept_remote_static_updates(true)
        .build()
        .await
        .expect("start Publisher A");

    for name in ["base_footprint", "arm_base", "ee_link", "wrist_d405_link"] {
        pub_a
            .publish_manifest(FrameKey::from_name(name), name)
            .await
            .expect("publish manifest");
    }
    pub_a
        .publish_static("base_footprint", "arm_base", pose_base_arm)
        .await
        .expect("publish base_footprint -> arm_base");
    pub_a
        .publish_static("ee_link", "wrist_d405_link", pose_ee_wrist_old)
        .await
        .expect("publish initial ee_link -> wrist_d405_link");

    // Publisher B: transient calibration tool connects, hot-updates ee_link -> wrist_d405_link, and drops!
    let cfg_b = ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    };
    let pub_b = ZenohTfPublisher::new(cfg_b)
        .await
        .expect("start Publisher B");
    assert!(
        pub_b.wait_for_peers(Duration::from_secs(3)).await,
        "Publisher B failed to connect to Publisher A"
    );
    pub_b
        .publish_static("ee_link", "wrist_d405_link", pose_ee_wrist_new)
        .await
        .expect("hot-reload calibration");

    // Wait until Publisher A's static authority adopts Publisher B's updated calibration.
    wait_until(Duration::from_secs(5), || {
        pub_a.mirrored_static_updates() >= 1
    })
    .await;

    // Drop transient calibration tool BEFORE the late-joining subscriber starts.
    drop(pub_b);

    // Late-joining ZenohTfSubscriber connects after Publisher B has already dropped.
    let sub_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let cfg_sub = ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    };
    let sub = ZenohTfSubscriber::new(cfg_sub, sub_tree.clone())
        .await
        .expect("start late-joining subscriber");

    let opts = QueryOptions {
        mode: QueryMode::Interpolate,
        max_extrapolation_ns: None,
    };

    wait_until(Duration::from_secs(5), || {
        let Some(base) = sub_tree.find_frame("base_footprint") else {
            return false;
        };
        let Some(arm) = sub_tree.find_frame("arm_base") else {
            return false;
        };
        let Some(ee) = sub_tree.find_frame("ee_link") else {
            return false;
        };
        let Some(wrist) = sub_tree.find_frame("wrist_d405_link") else {
            return false;
        };
        sub_tree.get_latest(base, arm).is_ok() && sub_tree.get_latest(ee, wrist).is_ok()
    })
    .await;

    let s_base = sub_tree.find_frame("base_footprint").unwrap();
    let s_arm = sub_tree.find_frame("arm_base").unwrap();
    let s_ee = sub_tree.find_frame("ee_link").unwrap();
    let s_wrist = sub_tree.find_frame("wrist_d405_link").unwrap();

    // Must preserve Publisher A's untouched mount AND reflect Publisher B's updated calibration!
    assert_pose_close(
        &sub_tree.get_latest(s_base, s_arm).unwrap(),
        &pose_base_arm,
        1e-12,
    );
    assert_pose_close(
        &sub_tree.get_latest(s_ee, s_wrist).unwrap(),
        &pose_ee_wrist_new,
        1e-12,
    );

    // Live dynamic stream arm_base -> ee_link joins the static mounts cleanly.
    let pose_arm_ee_1 = Pose3::from_xyz_rpy([0.2, 0.1, 0.4], [0.1, -0.2, 0.3]).unwrap();
    let pose_arm_ee_2 = Pose3::from_xyz_rpy([0.4, 0.3, 0.6], [0.3, 0.0, 0.7]).unwrap();

    pub_a
        .publish_dynamic(&[
            TfWireSample::from_names("arm_base", "ee_link", 1_000_000, pose_arm_ee_1),
            TfWireSample::from_names("arm_base", "ee_link", 2_000_000, pose_arm_ee_2),
        ])
        .await
        .expect("publish dynamic stream");

    wait_until(Duration::from_secs(5), || {
        sub_tree.get(s_base, s_wrist, 1_500_000, opts).is_ok()
    })
    .await;

    let got_chain = sub_tree.get(s_base, s_wrist, 1_500_000, opts).unwrap();
    let expected_chain = pose_base_arm
        .compose(&pose_arm_ee_1.slerp(&pose_arm_ee_2, 0.5))
        .compose(&pose_ee_wrist_new);
    assert_pose_close(&got_chain, &expected_chain, 1e-12);

    sub.close().await.expect("close subscriber");
    pub_a.close().await.expect("close publisher A");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_zenoh_remove_edge_evicts_static_cache_and_notifies_live_subscriber() {
    let endpoint = free_tcp_endpoint();
    let robot_id = "tracer_remove".to_string();

    let pub_a = ZenohTfPublisher::builder(ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    })
    .listen(true)
    .accept_remote_static_updates(true)
    .build()
    .await
    .expect("start pub A");

    pub_a
        .publish_manifest("base_footprint", "base_footprint")
        .await
        .unwrap();
    pub_a
        .publish_manifest("temp_sensor", "temp_sensor")
        .await
        .unwrap();
    pub_a
        .publish_static("base_footprint", "temp_sensor", Pose3::identity())
        .await
        .unwrap();

    let live_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let live_sub = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        },
        live_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        let Some(b) = live_tree.find_frame("base_footprint") else {
            return false;
        };
        let Some(t) = live_tree.find_frame("temp_sensor") else {
            return false;
        };
        live_tree.get_latest(b, t).is_ok()
    })
    .await;

    // Remove edge via pub_a -> live subscriber disconnects, and authority cache drops it.
    pub_a
        .publish_remove("base_footprint", "temp_sensor")
        .await
        .unwrap();

    let l_base = live_tree.find_frame("base_footprint").unwrap();
    let l_temp = live_tree.find_frame("temp_sensor").unwrap();
    wait_until(Duration::from_secs(5), || {
        live_tree.get_latest(l_base, l_temp) == Err(PoseTreeError::DisconnectedFrames)
    })
    .await;

    // A late subscriber joining after publish_remove must NOT resurrect the deleted edge.
    let late_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let late_sub = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint],
            multicast: false,
        },
        late_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        late_tree.find_frame("base_footprint").is_some()
            && late_tree.find_frame("temp_sensor").is_some()
    })
    .await;

    // Give a brief grace window to confirm no stale static sample arrives after manifests.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let late_base = late_tree.find_frame("base_footprint").unwrap();
    let late_temp = late_tree.find_frame("temp_sensor").unwrap();
    assert_eq!(
        late_tree.get_latest(late_base, late_temp),
        Err(PoseTreeError::DisconnectedFrames)
    );

    late_sub.close().await.unwrap();
    live_sub.close().await.unwrap();
    pub_a.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_zenoh_authority_adopts_new_frame_and_reversed_hot_reload() {
    let endpoint = free_tcp_endpoint();
    let robot_id = "tracer_rev".to_string();

    let pub_a = ZenohTfPublisher::builder(ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    })
    .listen(true)
    .accept_remote_static_updates(true)
    .build()
    .await
    .unwrap();

    pub_a.publish_manifest("ee_link", "ee_link").await.unwrap();
    pub_a
        .publish_manifest("wrist_d405_link", "wrist_d405_link")
        .await
        .unwrap();
    let p_old = Pose3::from_xyz_rpy([0.04, 0.0, 0.06], [0.0, 0.0, 0.0]).unwrap();
    pub_a
        .publish_static("ee_link", "wrist_d405_link", p_old)
        .await
        .unwrap();

    // Transient tool B introduces a brand-new frame + reversed edge update, then drops.
    let pub_b = ZenohTfPublisher::new(ZenohTfConfig {
        robot_id: robot_id.clone(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    })
    .await
    .unwrap();
    assert!(pub_b.wait_for_peers(Duration::from_secs(3)).await);

    let p_new = Pose3::from_xyz_rpy([0.05, 0.01, 0.07], [0.05, -0.05, 0.1]).unwrap();
    pub_b
        .publish_manifest("wrist_d405_optical", "wrist_d405_optical")
        .await
        .unwrap();
    pub_b
        .publish_static("wrist_d405_link", "ee_link", p_new.inverse())
        .await
        .unwrap();
    pub_b
        .publish_static(
            "wrist_d405_link",
            "wrist_d405_optical",
            Pose3::BODY_TO_OPTICAL,
        )
        .await
        .unwrap();

    wait_until(Duration::from_secs(5), || {
        pub_a.mirrored_static_updates() >= 2
    })
    .await;
    drop(pub_b);

    let late_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let late_sub = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id,
            endpoints: vec![endpoint],
            multicast: false,
        },
        late_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        let Some(ee) = late_tree.find_frame("ee_link") else {
            return false;
        };
        let Some(opt) = late_tree.find_frame("wrist_d405_optical") else {
            return false;
        };
        late_tree.get_latest(ee, opt).is_ok()
    })
    .await;

    let ee = late_tree.find_frame("ee_link").unwrap();
    let opt = late_tree.find_frame("wrist_d405_optical").unwrap();
    assert_pose_close(
        &late_tree.get_latest(ee, opt).unwrap(),
        &p_new.compose(&Pose3::BODY_TO_OPTICAL),
        1e-12,
    );

    late_sub.close().await.unwrap();
    pub_a.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn test_zenoh_validates_inputs_and_single_worker_runtime() {
    let endpoint = free_tcp_endpoint();
    let bad_cfg = ZenohTfConfig {
        robot_id: "bad/id".to_string(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    };
    assert!(matches!(
        ZenohTfPublisher::new(bad_cfg).await,
        Err(ZenohTfError::Config(_))
    ));

    let bad_ep_cfg = ZenohTfConfig {
        robot_id: "valid_bot".to_string(),
        endpoints: vec!["not_an_endpoint".to_string()],
        multicast: false,
    };
    assert!(matches!(
        ZenohTfPublisher::new(bad_ep_cfg).await,
        Err(ZenohTfError::Config(_))
    ));

    let pub_a = ZenohTfPublisher::builder(ZenohTfConfig {
        robot_id: "single_thread_bot".to_string(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    })
    .listen(true)
    .build()
    .await
    .unwrap();

    // Reject self-loop, NaN pose, and mismatched manifest key/name.
    assert!(matches!(
        pub_a.publish_static("a", "a", Pose3::identity()).await,
        Err(ZenohTfError::Wire(WireError::Tree(
            PoseTreeError::CycleDetected
        )))
    ));
    assert!(matches!(
        pub_a
            .publish_static(
                "a",
                "b",
                Pose3 {
                    translation: [f64::NAN, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                }
            )
            .await,
        Err(ZenohTfError::Wire(WireError::Tree(
            PoseTreeError::InvalidPose
        )))
    ));
    assert!(matches!(
        pub_a
            .publish_manifest(FrameKey::from_name("other"), "a")
            .await,
        Err(ZenohTfError::Wire(WireError::Tree(
            PoseTreeError::KeyCollision
        )))
    ));

    pub_a.publish_manifest("a", "a").await.unwrap();
    pub_a.publish_manifest("b", "b").await.unwrap();
    pub_a
        .publish_static("a", "b", Pose3::identity())
        .await
        .unwrap();

    let tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: "single_thread_bot".to_string(),
            endpoints: vec![endpoint],
            multicast: false,
        },
        tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        let Some(a) = tree.find_frame("a") else {
            return false;
        };
        let Some(b) = tree.find_frame("b") else {
            return false;
        };
        tree.get_latest(a, b).is_ok()
    })
    .await;

    // On current_thread runtime, explicit async close() avoids sync Drop block_in_place.
    sub.close().await.unwrap();
    pub_a.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_dora_tf_zenoh_bridge_cli_e2e() {
    let Some(bin_path) = option_env!("CARGO_BIN_EXE_dora-tf-zenoh-bridge") else {
        return;
    };

    let help_out = Command::new(bin_path).arg("--help").output().unwrap();
    assert!(help_out.status.success());
    assert!(String::from_utf8_lossy(&help_out.stdout).contains("dora-tf-zenoh-bridge"));

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let robot_yaml = std::env::temp_dir().join(format!("dpt_bridge_robot_{nanos}.yaml"));
    let frames_yaml = std::env::temp_dir().join(format!("dpt_bridge_frames_{nanos}.yaml"));
    fs::write(
        &robot_yaml,
        "base:\n  base_link:\n    xyz: [0.0, 0.0, 0.12]\n    rpy: [0.0, 0.0, 0.0]\n",
    )
    .unwrap();
    fs::write(
        &frames_yaml,
        "- parent: base_footprint\n  child: arm_base\n  xyz: [0.15, 0.0, 0.25]\n- parent: ee_link\n  child: wrist_d405\n  xyz: [0.04, 0.0, 0.06]\n  optical: true\n",
    )
    .unwrap();

    let endpoint = free_tcp_endpoint();
    let robot_id = "bridge_e2e";
    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let child = ChildGuard(
        Command::new(bin_path)
            .args([
                "--robot-id",
                robot_id,
                "--robot-yaml",
                robot_yaml.to_str().unwrap(),
                "--frames-yaml",
                frames_yaml.to_str().unwrap(),
                "--listen",
                &endpoint,
                "--no-multicast",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn dora-tf-zenoh-bridge"),
    );

    // Transient calibration tool hot-reloads ee_link -> wrist_d405 through the bridge.
    let calib_pub = ZenohTfPublisher::new(ZenohTfConfig {
        robot_id: robot_id.to_string(),
        endpoints: vec![endpoint.clone()],
        multicast: false,
    })
    .await
    .unwrap();
    assert!(calib_pub.wait_for_peers(Duration::from_secs(5)).await);

    // First subscriber receives initial mounts + hot-reload.
    let sub1_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub1 = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.to_string(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        },
        sub1_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        let Some(base) = sub1_tree.find_frame("base_footprint") else {
            return false;
        };
        let Some(arm) = sub1_tree.find_frame("arm_base") else {
            return false;
        };
        let Some(ee) = sub1_tree.find_frame("ee_link") else {
            return false;
        };
        let Some(opt) = sub1_tree.find_frame("wrist_d405_optical") else {
            return false;
        };
        sub1_tree.get_latest(base, arm).is_ok() && sub1_tree.get_latest(ee, opt).is_ok()
    })
    .await;

    let updated_wrist = Pose3::from_xyz_rpy([0.055, -0.005, 0.075], [0.01, -0.02, 0.03]).unwrap();
    calib_pub
        .publish_static("ee_link", "wrist_d405", updated_wrist)
        .await
        .unwrap();

    let s1_ee = sub1_tree.find_frame("ee_link").unwrap();
    let s1_wrist = sub1_tree.find_frame("wrist_d405").unwrap();
    wait_until(Duration::from_secs(5), || {
        sub1_tree
            .get_latest(s1_ee, s1_wrist)
            .is_ok_and(|p| (p.translation[0] - 0.055).abs() < 1e-12)
    })
    .await;
    // Allow bridge authority loop to commit the mirrored update before closing calib_pub.
    tokio::time::sleep(Duration::from_millis(50)).await;
    calib_pub.close().await.unwrap();

    // Late-joining subscriber after calibration tool dropped receives bridge's updated cache.
    let sub2_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub2 = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.to_string(),
            endpoints: vec![endpoint],
            multicast: false,
        },
        sub2_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        let Some(base) = sub2_tree.find_frame("base_footprint") else {
            return false;
        };
        let Some(arm) = sub2_tree.find_frame("arm_base") else {
            return false;
        };
        let Some(ee) = sub2_tree.find_frame("ee_link") else {
            return false;
        };
        let Some(opt) = sub2_tree.find_frame("wrist_d405_optical") else {
            return false;
        };
        sub2_tree.get_latest(base, arm).is_ok()
            && sub2_tree
                .get_latest(ee, opt)
                .is_ok_and(|p| (p.translation[0] - 0.055).abs() < 1e-12)
    })
    .await;

    let s2_ee = sub2_tree.find_frame("ee_link").unwrap();
    let s2_opt = sub2_tree.find_frame("wrist_d405_optical").unwrap();
    assert_pose_close(
        &sub2_tree.get_latest(s2_ee, s2_opt).unwrap(),
        &updated_wrist.compose(&Pose3::BODY_TO_OPTICAL),
        1e-12,
    );

    sub2.close().await.unwrap();
    sub1.close().await.unwrap();
    drop(child);
    let _ = fs::remove_file(&robot_yaml);
    let _ = fs::remove_file(&frames_yaml);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_zenoh_concurrent_static_and_remove_same_edge_no_stale_cache() {
    let endpoint = free_tcp_endpoint();
    let robot_id = "concurrent_static".to_string();

    let pub_a = Arc::new(
        ZenohTfPublisher::builder(ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        })
        .listen(true)
        .accept_remote_static_updates(true)
        .build()
        .await
        .unwrap(),
    );

    pub_a.publish_manifest("ee_link", "ee_link").await.unwrap();
    pub_a
        .publish_manifest("wrist_d405_link", "wrist_d405_link")
        .await
        .unwrap();

    // Storm 1: race concurrent forward/reversed publish_static, publish_manifest, and
    // publish_remove on the exact same edge without any trailing fixup call.
    let mut handles = Vec::new();
    for worker in 0..8usize {
        let p = pub_a.clone();
        handles.push(tokio::spawn(async move {
            for iter in 0..12usize {
                let x = 0.01 * ((worker * 12 + iter + 1) as f64);
                let pose = Pose3::from_xyz_rpy([x, -0.02, 0.05], [0.0, 0.05, 0.1]).unwrap();
                match (worker + iter) % 4 {
                    0 | 1 => p
                        .publish_static("ee_link", "wrist_d405_link", pose)
                        .await
                        .unwrap(),
                    2 => p
                        .publish_static("wrist_d405_link", "ee_link", pose.inverse())
                        .await
                        .unwrap(),
                    _ => {
                        p.publish_manifest("ee_link", "ee_link").await.unwrap();
                        p.publish_remove("ee_link", "wrist_d405_link")
                            .await
                            .unwrap();
                    }
                }
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }

    // Verify internal slot state matches what a brand-new late-joining subscriber observes.
    let cached_after_storm = pub_a.cached_static_pose("ee_link", "wrist_d405_link").await;
    let sub1_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub1 = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        },
        sub1_tree.clone(),
    )
    .await
    .unwrap();

    wait_until(Duration::from_secs(5), || {
        sub1_tree.find_frame("ee_link").is_some()
            && sub1_tree.find_frame("wrist_d405_link").is_some()
    })
    .await;
    let s1_ee = sub1_tree.find_frame("ee_link").unwrap();
    let s1_wrist = sub1_tree.find_frame("wrist_d405_link").unwrap();

    match cached_after_storm {
        Some(expected) => {
            wait_until(Duration::from_secs(5), || {
                sub1_tree.get_latest(s1_ee, s1_wrist).is_ok()
            })
            .await;
            assert_pose_close(
                &sub1_tree.get_latest(s1_ee, s1_wrist).unwrap(),
                &expected,
                1e-12,
            );
        }
        None => {
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(
                sub1_tree.get_latest(s1_ee, s1_wrist),
                Err(PoseTreeError::DisconnectedFrames)
            );
        }
    }
    sub1.close().await.unwrap();

    // Storm 2: concurrent updates followed by an explicit publish_remove must never resurrect.
    let mut handles = Vec::new();
    for worker in 0..4usize {
        let p = pub_a.clone();
        handles.push(tokio::spawn(async move {
            for iter in 0..8usize {
                let pose =
                    Pose3::from_xyz_rpy([0.2 + 0.01 * (iter as f64), 0.0, 0.0], [0.0, 0.0, 0.0])
                        .unwrap();
                if (worker + iter) % 2 == 0 {
                    p.publish_static("ee_link", "wrist_d405_link", pose)
                        .await
                        .unwrap();
                } else {
                    p.publish_remove("ee_link", "wrist_d405_link")
                        .await
                        .unwrap();
                }
            }
        }));
    }
    for h in handles {
        h.await.unwrap();
    }
    pub_a
        .publish_remove("ee_link", "wrist_d405_link")
        .await
        .unwrap();
    assert_eq!(pub_a.cached_static_edge_count().await, 0);

    let sub2_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub2 = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id: robot_id.clone(),
            endpoints: vec![endpoint.clone()],
            multicast: false,
        },
        sub2_tree.clone(),
    )
    .await
    .unwrap();
    wait_until(Duration::from_secs(5), || {
        sub2_tree.find_frame("ee_link").is_some()
            && sub2_tree.find_frame("wrist_d405_link").is_some()
    })
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let s2_ee = sub2_tree.find_frame("ee_link").unwrap();
    let s2_wrist = sub2_tree.find_frame("wrist_d405_link").unwrap();
    assert_eq!(
        sub2_tree.get_latest(s2_ee, s2_wrist),
        Err(PoseTreeError::DisconnectedFrames)
    );
    sub2.close().await.unwrap();

    // Storm 3: concurrent updates ending with a definitive final_pose must serve final_pose.
    let final_pose = Pose3::from_xyz_rpy([0.99, 0.11, -0.22], [0.1, -0.2, 0.3]).unwrap();
    pub_a
        .publish_static("ee_link", "wrist_d405_link", final_pose)
        .await
        .unwrap();
    assert_eq!(pub_a.cached_static_edge_count().await, 1);

    let sub3_tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let sub3 = ZenohTfSubscriber::new(
        ZenohTfConfig {
            robot_id,
            endpoints: vec![endpoint],
            multicast: false,
        },
        sub3_tree.clone(),
    )
    .await
    .unwrap();
    wait_until(Duration::from_secs(5), || {
        let Some(ee) = sub3_tree.find_frame("ee_link") else {
            return false;
        };
        let Some(w) = sub3_tree.find_frame("wrist_d405_link") else {
            return false;
        };
        sub3_tree.get_latest(ee, w).is_ok()
    })
    .await;
    let s3_ee = sub3_tree.find_frame("ee_link").unwrap();
    let s3_wrist = sub3_tree.find_frame("wrist_d405_link").unwrap();
    assert_pose_close(
        &sub3_tree.get_latest(s3_ee, s3_wrist).unwrap(),
        &final_pose,
        1e-12,
    );
    sub3.close().await.unwrap();

    Arc::try_unwrap(pub_a)
        .expect("no lingering pub_a arcs")
        .close()
        .await
        .unwrap();
}
