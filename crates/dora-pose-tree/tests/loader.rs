#![cfg(feature = "yaml")]

use core::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use dora_pose_tree::loader::{
    load_dora_nav_robot_yaml_file, load_dora_nav_robot_yaml_str, load_frames_yaml_file,
    load_frames_yaml_str, LoaderError, StaticTransformSpec,
};
use dora_pose_tree::{Pose3, PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions};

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
            "vec3 mismatch at index {i}: {} vs {} (tol {tol})",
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
            "quat mismatch at index {i}: {:?} vs {:?} (tol {tol})",
            a.rotation,
            b.rotation
        );
    }
}

fn temp_yaml_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "dora_pose_tree_{name}_{}_{nanos}.yaml",
        std::process::id()
    ))
}

#[test]
fn test_load_frames_yaml_rpy_rad_deg_quat_and_optical() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    // Sequence-style frames.yaml covering rpy_rad, rpy_deg, quat_xyzw, identity default, and optical: true.
    let yaml_list = r#"
- parent: base_footprint
  child: arm_base
  xyz: [0.15, 0.0, 0.35]
  rpy_rad: [0.0, 0.0, 1.5707963267948966]
- parent: base_footprint
  child: front_d415
  xyz: [0.22, 0.0, 0.68]
  rpy_deg: [0.0, 15.0, 0.0]
  optical: true
- parent: ee_link
  child: wrist_d405
  xyz: [0.03, 0.0, 0.05]
  quat_xyzw: [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]
  optical: true
- parent: base_footprint
  child: deck_mount
  xyz: [0.0, 0.0, 0.25]
"#;

    let edges = load_frames_yaml_str(&tree, yaml_list).expect("valid frames.yaml list should load");
    // 4 primary edges + 2 optical edges
    assert_eq!(edges.len(), 6);

    let base = tree.find_frame("base_footprint").unwrap();
    let arm_base = tree.find_frame("arm_base").unwrap();
    let front_d415 = tree.find_frame("front_d415").unwrap();
    let front_d415_opt = tree.find_frame("front_d415_optical").unwrap();
    let ee = tree.find_frame("ee_link").unwrap();
    let wrist_d405 = tree.find_frame("wrist_d405").unwrap();
    let wrist_d405_opt = tree.find_frame("wrist_d405_optical").unwrap();
    let deck = tree.find_frame("deck_mount").unwrap();

    assert!(edges.contains(&(base, arm_base)));
    assert!(edges.contains(&(base, front_d415)));
    assert!(edges.contains(&(front_d415, front_d415_opt)));
    assert!(edges.contains(&(ee, wrist_d405)));
    assert!(edges.contains(&(wrist_d405, wrist_d405_opt)));
    assert!(edges.contains(&(base, deck)));

    let p_arm = tree.get(base, arm_base, 0, default_opts()).unwrap();
    let expected_arm = Pose3::from_xyz_rpy([0.15, 0.0, 0.35], [0.0, 0.0, FRAC_PI_2]).unwrap();
    assert_pose_close(&p_arm, &expected_arm, 1e-12);

    let p_d415 = tree.get(base, front_d415, 0, default_opts()).unwrap();
    let expected_d415 = Pose3::from_xyz_rpy_deg([0.22, 0.0, 0.68], [0.0, 15.0, 0.0]).unwrap();
    assert_pose_close(&p_d415, &expected_d415, 1e-12);

    let p_d415_opt = tree
        .get(front_d415, front_d415_opt, 0, default_opts())
        .unwrap();
    assert_pose_close(&p_d415_opt, &Pose3::BODY_TO_OPTICAL, 1e-12);

    let p_front_opt = tree.get(base, front_d415_opt, 0, default_opts()).unwrap();
    assert_pose_close(
        &p_front_opt,
        &expected_d415.compose(&Pose3::BODY_TO_OPTICAL),
        1e-12,
    );

    let p_wrist = tree.get(ee, wrist_d405, 0, default_opts()).unwrap();
    let expected_wrist = Pose3::from_xyz_rpy([0.03, 0.0, 0.05], [0.0, 0.0, FRAC_PI_2]).unwrap();
    assert_pose_close(&p_wrist, &expected_wrist, 1e-12);

    let p_deck = tree.get(base, deck, 0, default_opts()).unwrap();
    assert_pose_close(
        &p_deck,
        &Pose3::new([0.0, 0.0, 0.25], [0.0, 0.0, 0.0, 1.0]).unwrap(),
        1e-12,
    );

    // Also verify top-level `transforms:` mapping style via file loader.
    let tree2 = PoseTree::new(PoseTreeConfig::default());
    let yaml_map = r#"
transforms:
  - parent: map
    child: odom_anchor
    xyz: [1.0, -2.0, 0.0]
    rpy_deg: [0.0, 0.0, 90.0]
"#;
    let path = temp_yaml_path("frames_map");
    fs::write(&path, yaml_map).unwrap();
    let map_edges = load_frames_yaml_file(&tree2, &path).expect("transforms: mapping should load");
    let _ = fs::remove_file(&path);
    assert_eq!(map_edges.len(), 1);
    let p_anchor = tree2
        .get(
            tree2.find_frame("map").unwrap(),
            tree2.find_frame("odom_anchor").unwrap(),
            0,
            default_opts(),
        )
        .unwrap();
    assert_pose_close(
        &p_anchor,
        &Pose3::from_xyz_rpy_deg([1.0, -2.0, 0.0], [0.0, 0.0, 90.0]).unwrap(),
        1e-12,
    );

    // Reject ambiguous entries supplying both rpy_rad and quat_xyzw without mutating tree.
    let tree_ambig = PoseTree::new(PoseTreeConfig::default());
    let ambiguous_yaml = r#"
transforms:
  - parent: base_footprint
    child: valid_first
    xyz: [0.0, 0.0, 0.1]
  - parent: base_footprint
    child: bad_sensor
    xyz: [0.1, 0.2, 0.3]
    rpy_rad: [0.0, 0.0, 0.5]
    quat_xyzw: [0.0, 0.0, 0.0, 1.0]
"#;
    let err = load_frames_yaml_str(&tree_ambig, ambiguous_yaml).unwrap_err();
    assert!(
        matches!(err, LoaderError::AmbiguousRotation { .. }),
        "expected AmbiguousRotation, got {err:?}"
    );
    assert!(
        tree_ambig.find_frame("valid_first").is_none(),
        "ambiguous YAML must fail before mutating the tree"
    );

    // Verify StaticTransformSpec public fields compile cleanly.
    let spec = StaticTransformSpec {
        parent: "a".to_string(),
        child: "b".to_string(),
        pose: Pose3::identity(),
        optical: false,
    };
    assert_eq!(spec.parent, "a");
    assert_eq!(spec.child, "b");
    assert!(!spec.optical);
}

#[test]
fn test_load_dora_nav_robot_yaml() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    let robot_yaml = r#"
robot:
  name: tracer_mini
  footprint_radius: 0.35

base:
  wheel_base: 0.40
  base_link:
    xyz: [0.0, 0.0, 0.12]
    rpy: [0.0, 0.0, 0.0]

kinematics:
  max_linear_vel: 1.5

sensors:
  lidar:
    driver: rslidar_airy
    params:
      ip: "192.0.2.10"
      port: 6699
    mount:
      xyz: [0.18, 0.0, 0.30]
      rpy: [0.0, 0.05, 0.25]
    imu_in_lidar:
      xyz: [0.0, 0.0, -0.02]
      rpy: [0.1, -0.05, 1.5707963267948966]
  front_d415:
    driver: realsense_d415
    network:
      topic: /camera/front
    mount:
      xyz: [0.22, -0.01, 0.65]
      rpy: [-0.02, 0.26, 0.0]
  wheel_encoder:
    driver: can_odom

pipeline:
  slam: fast_lio2
obstacles:
  inflation_radius: 0.4
modules:
  planner: nav2_smac
"#;

    let path = temp_yaml_path("robot");
    fs::write(&path, robot_yaml).unwrap();
    let edges = load_dora_nav_robot_yaml_file(&tree, &path)
        .expect("realistic dora-nav robot.yaml should load");
    let _ = fs::remove_file(&path);

    // base_footprint -> base_link, base_footprint -> lidar, base_footprint -> front_d415, lidar -> imu
    assert_eq!(edges.len(), 4);

    let footprint = tree.find_frame("base_footprint").unwrap();
    let base_link = tree.find_frame("base_link").unwrap();
    let lidar = tree.find_frame("lidar").unwrap();
    let imu = tree.find_frame("imu").unwrap();
    let front_d415 = tree.find_frame("front_d415").unwrap();
    assert!(tree.find_frame("wheel_encoder").is_none());

    let p_base_link = tree.get(footprint, base_link, 0, default_opts()).unwrap();
    assert_pose_close(
        &p_base_link,
        &Pose3::from_xyz_rpy([0.0, 0.0, 0.12], [0.0, 0.0, 0.0]).unwrap(),
        1e-12,
    );

    let expected_lidar = Pose3::from_xyz_rpy([0.18, 0.0, 0.30], [0.0, 0.05, 0.25]).unwrap();
    let p_lidar = tree.get(footprint, lidar, 0, default_opts()).unwrap();
    assert_pose_close(&p_lidar, &expected_lidar, 1e-12);

    let expected_imu_in_lidar =
        Pose3::from_xyz_rpy([0.0, 0.0, -0.02], [0.1, -0.05, FRAC_PI_2]).unwrap();
    let p_lidar_imu = tree.get(lidar, imu, 0, default_opts()).unwrap();
    assert_pose_close(&p_lidar_imu, &expected_imu_in_lidar, 1e-12);

    let p_footprint_imu = tree.get(footprint, imu, 0, default_opts()).unwrap();
    assert_pose_close(
        &p_footprint_imu,
        &expected_lidar.compose(&expected_imu_in_lidar),
        1e-12,
    );

    let expected_d415 = Pose3::from_xyz_rpy([0.22, -0.01, 0.65], [-0.02, 0.26, 0.0]).unwrap();
    let p_d415 = tree.get(footprint, front_d415, 0, default_opts()).unwrap();
    assert_pose_close(&p_d415, &expected_d415, 1e-12);

    // Optional base.base_link defaults to identity.
    let tree_default_base = PoseTree::new(PoseTreeConfig::default());
    let minimal_yaml = r#"
sensors:
  imu:
    mount:
      xyz: [0.05, 0.0, 0.1]
      rpy: [0.0, 0.0, 0.0]
"#;
    let min_edges = load_dora_nav_robot_yaml_str(&tree_default_base, minimal_yaml).unwrap();
    assert_eq!(min_edges.len(), 2);
    let p_def_base = tree_default_base
        .get(
            tree_default_base.find_frame("base_footprint").unwrap(),
            tree_default_base.find_frame("base_link").unwrap(),
            0,
            default_opts(),
        )
        .unwrap();
    assert_pose_close(&p_def_base, &Pose3::identity(), 1e-12);

    // Error when BOTH sensors.imu and sensors.lidar.imu_in_lidar are present (ROBOT_PROFILE.md:59).
    let tree_conflict = PoseTree::new(PoseTreeConfig::default());
    let conflict_yaml = r#"
sensors:
  lidar:
    mount:
      xyz: [0.1, 0.0, 0.3]
      rpy: [0.0, 0.0, 0.0]
    imu_in_lidar:
      xyz: [0.0, 0.0, -0.02]
      rpy: [0.0, 0.0, 0.0]
  imu:
    mount:
      xyz: [0.0, 0.0, 0.15]
      rpy: [0.0, 0.0, 0.0]
"#;
    let err = load_dora_nav_robot_yaml_str(&tree_conflict, conflict_yaml).unwrap_err();
    assert!(
        matches!(err, LoaderError::ImuSourceConflict),
        "expected ImuSourceConflict, got {err:?}"
    );
    assert!(
        tree_conflict.find_frame("base_footprint").is_none(),
        "conflict must reject before mutating tree"
    );
}

#[test]
fn test_static_hot_reload_from_frames_yaml() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    let v1_yaml = r#"
transforms:
  - parent: ee_link
    child: wrist_d405_link
    xyz: [0.03, 0.0, 0.05]
    rpy_deg: [0.0, -10.0, 0.0]
    optical: true
"#;
    load_frames_yaml_str(&tree, v1_yaml).unwrap();
    let v1 = tree.current_version();

    let ee = tree.find_frame("ee_link").unwrap();
    let d405 = tree.find_frame("wrist_d405_link").unwrap();
    let d405_opt = tree.find_frame("wrist_d405_link_optical").unwrap();

    let p_v1 = tree.get(ee, d405, 0, default_opts()).unwrap();
    let expected_v1 = Pose3::from_xyz_rpy_deg([0.03, 0.0, 0.05], [0.0, -10.0, 0.0]).unwrap();
    assert_pose_close(&p_v1, &expected_v1, 1e-12);

    // Hot-reload updated calibration from a second frames.yaml.
    let v2_yaml = r#"
transforms:
  - parent: ee_link
    child: wrist_d405_link
    xyz: [0.032, -0.004, 0.051]
    rpy_deg: [1.5, -12.0, 0.5]
    optical: true
"#;
    load_frames_yaml_str(&tree, v2_yaml).unwrap();
    let v2 = tree.current_version();
    assert!(v2 > v1, "hot reload must bump current_version()");

    let expected_v2 = Pose3::from_xyz_rpy_deg([0.032, -0.004, 0.051], [1.5, -12.0, 0.5]).unwrap();
    let p_v2 = tree.get(ee, d405, 0, default_opts()).unwrap();
    assert_pose_close(&p_v2, &expected_v2, 1e-12);

    // Versioned snapshot isolation: v1 still sees the original calibration.
    let p_snap_v1 = tree
        .get_at_version(ee, d405, 0, v1, default_opts())
        .unwrap();
    assert_pose_close(&p_snap_v1, &expected_v1, 1e-12);

    // Optical frame remains valid and composes with updated mount.
    let p_opt_v2 = tree.get(ee, d405_opt, 0, default_opts()).unwrap();
    assert_pose_close(
        &p_opt_v2,
        &expected_v2.compose(&Pose3::BODY_TO_OPTICAL),
        1e-12,
    );
}

#[test]
fn test_loader_error_cases() {
    let tree = PoseTree::new(PoseTreeConfig::default());

    // Zero quaternion -> InvalidPose
    let bad_quat_yaml = r#"
- parent: a
  child: b
  xyz: [0.0, 0.0, 0.0]
  quat_xyzw: [0.0, 0.0, 0.0, 0.0]
"#;
    let err = load_frames_yaml_str(&tree, bad_quat_yaml).unwrap_err();
    assert!(matches!(err, LoaderError::Tree(PoseTreeError::InvalidPose)));

    // Cycle in frames.yaml -> CycleDetected
    let cycle_yaml = r#"
- parent: a
  child: b
  xyz: [1.0, 0.0, 0.0]
- parent: b
  child: c
  xyz: [0.0, 1.0, 0.0]
- parent: c
  child: a
  xyz: [0.0, 0.0, 1.0]
"#;
    let err = load_frames_yaml_str(&tree, cycle_yaml).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::CycleDetected)
    ));
    assert!(tree.find_frame("a").is_none());
    assert!(tree.find_frame("b").is_none());
    assert!(tree.find_frame("c").is_none());
    assert_eq!(tree.current_version(), 0);

    // Missing file -> Io
    let missing = temp_yaml_path("does_not_exist");
    let err = load_frames_yaml_file(&tree, &missing).unwrap_err();
    assert!(matches!(err, LoaderError::Io(_)));

    // Unknown field in frames.yaml entry -> Yaml
    let typo_yaml = r#"
- parent: a
  child: b
  xyz: [0.0, 0.0, 0.0]
  rpy: [0.0, 0.0, 0.0]
"#;
    let err = load_frames_yaml_str(&tree, typo_yaml).unwrap_err();
    assert!(matches!(err, LoaderError::Yaml(_)));

    // `<child>_optical` exceeding MAX_FRAME_NAME_LEN rejects before mutating tree.
    let tree_name_check = PoseTree::new(PoseTreeConfig::default());
    let long_child = "c".repeat(60);
    let long_opt_yaml = format!(
        "- parent: ok_parent\n  child: ok_child\n  xyz: [0.0, 0.0, 0.0]\n- parent: ok_parent\n  child: {long_child}\n  xyz: [0.0, 0.0, 0.0]\n  optical: true\n"
    );
    let err = load_frames_yaml_str(&tree_name_check, &long_opt_yaml).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::InvalidFrameName)
    ));
    assert!(tree_name_check.find_frame("ok_parent").is_none());
}

#[test]
fn test_loader_batch_atomicity_on_cycle_capacity_and_kind_mismatch() {
    // 1. Cycle after prior valid edges leaves existing tree completely untouched.
    let tree = PoseTree::new(PoseTreeConfig::default());
    let map = tree.find_or_create_frame("map").unwrap();
    let odom = tree.find_or_create_frame("odom").unwrap();
    let initial_pose = Pose3::from_xyz_rpy([1.0, 2.0, 0.0], [0.0, 0.0, 0.25]).unwrap();
    tree.set_static(map, odom, initial_pose).unwrap();
    let v_before = tree.current_version();

    let cyclic_batch = r#"
transforms:
  - parent: odom
    child: new_mount
    xyz: [0.2, 0.0, 0.1]
    optical: true
  - parent: new_mount
    child: leaf_sensor
    xyz: [0.0, 0.1, 0.0]
  - parent: leaf_sensor
    child: odom
    xyz: [0.0, 0.0, 0.0]
"#;
    let err = load_frames_yaml_str(&tree, cyclic_batch).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::CycleDetected)
    ));
    assert_eq!(tree.current_version(), v_before);
    assert!(tree.find_frame("new_mount").is_none());
    assert!(tree.find_frame("new_mount_optical").is_none());
    assert!(tree.find_frame("leaf_sensor").is_none());
    assert_pose_close(
        &tree.get(map, odom, 0, default_opts()).unwrap(),
        &initial_pose,
        1e-12,
    );

    // 2. Static edge capacity overflow (including optical: true extra edge) is atomic.
    let small_edge_tree = PoseTree::new(PoseTreeConfig {
        max_frames: 16,
        max_static_edges: 2,
        max_static_history: 4,
        max_dynamic_edges: 2,
        max_samples_per_edge: 8,
        default_max_extrapolation_ns: 0,
    });
    let r0 = small_edge_tree.find_or_create_frame("root").unwrap();
    let c0 = small_edge_tree.find_or_create_frame("existing").unwrap();
    small_edge_tree
        .set_static(r0, c0, Pose3::identity())
        .unwrap();
    let v_small = small_edge_tree.current_version();

    let overflow_edges_yaml = r#"
- parent: root
  child: cam
  xyz: [0.1, 0.0, 0.2]
  optical: true
"#;
    let err = load_frames_yaml_str(&small_edge_tree, overflow_edges_yaml).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::CapacityExceeded)
    ));
    assert_eq!(small_edge_tree.current_version(), v_small);
    assert!(small_edge_tree.find_frame("cam").is_none());
    assert!(small_edge_tree.find_frame("cam_optical").is_none());

    // 3. Frame capacity overflow in dora-nav robot.yaml is atomic.
    let small_frame_tree = PoseTree::new(PoseTreeConfig {
        max_frames: 3,
        max_static_edges: 8,
        max_static_history: 4,
        max_dynamic_edges: 1,
        max_samples_per_edge: 8,
        default_max_extrapolation_ns: 0,
    });
    let base_a = small_frame_tree.find_or_create_frame("anchor").unwrap();
    let base_b = small_frame_tree
        .find_or_create_frame("anchor_child")
        .unwrap();
    small_frame_tree
        .set_static(base_a, base_b, Pose3::identity())
        .unwrap();
    let v_frame = small_frame_tree.current_version();

    let robot_overflow = r#"
sensors:
  lidar:
    mount:
      xyz: [0.1, 0.0, 0.3]
      rpy: [0.0, 0.0, 0.0]
"#;
    let err = load_dora_nav_robot_yaml_str(&small_frame_tree, robot_overflow).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::CapacityExceeded)
    ));
    assert_eq!(small_frame_tree.current_version(), v_frame);
    assert!(small_frame_tree.find_frame("base_footprint").is_none());
    assert!(small_frame_tree.find_frame("base_link").is_none());
    assert!(small_frame_tree.find_frame("lidar").is_none());

    // 4. EdgeKindMismatch mid-batch leaves earlier batch frames/edges uncommitted and dynamic edge intact.
    let dyn_tree = PoseTree::new(PoseTreeConfig::default());
    let f_base = dyn_tree.find_or_create_frame("base").unwrap();
    let f_arm = dyn_tree.find_or_create_frame("arm").unwrap();
    let dyn_pose = Pose3::from_xyz_rpy([0.5, -0.1, 0.2], [0.0, 0.0, 0.4]).unwrap();
    dyn_tree.set(f_base, f_arm, 1_000, dyn_pose).unwrap();
    let v_dyn = dyn_tree.current_version();

    let kind_mismatch_yaml = r#"
- parent: base
  child: new_mast
  xyz: [0.0, 0.0, 0.8]
- parent: base
  child: arm
  xyz: [0.0, 0.0, 0.0]
"#;
    let err = load_frames_yaml_str(&dyn_tree, kind_mismatch_yaml).unwrap_err();
    assert!(matches!(
        err,
        LoaderError::Tree(PoseTreeError::EdgeKindMismatch)
    ));
    assert_eq!(dyn_tree.current_version(), v_dyn);
    assert!(dyn_tree.find_frame("new_mast").is_none());
    assert_pose_close(
        &dyn_tree.get(f_base, f_arm, 1_000, default_opts()).unwrap(),
        &dyn_pose,
        1e-12,
    );
}
