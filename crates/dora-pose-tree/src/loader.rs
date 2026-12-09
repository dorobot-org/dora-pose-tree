//! Cold-path YAML static transform loaders for `frames.yaml` and `dora-nav` `robot.yaml`.
//!
//! This module is gated behind the default `yaml` Cargo feature so builds with
//! `--no-default-features` remain completely free of `serde` and `serde_yaml`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::PoseTreeError;
use crate::frame::FrameId;
use crate::math::Pose3;
use crate::storage::PoseTreeArena;
use crate::tree::PoseTree;

/// A validated static transform entry parsed from a configuration file.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticTransformSpec {
    pub parent: String,
    pub child: String,
    pub pose: Pose3,
    pub optical: bool,
}

/// Errors returned while reading, parsing, or applying YAML static transforms.
#[derive(Debug)]
pub enum LoaderError {
    /// Failed to read a YAML file from disk.
    Io(std::io::Error),
    /// Failed to parse or deserialize YAML content.
    Yaml(serde_yaml::Error),
    /// Underlying pose-tree validation, capacity, or topology error.
    Tree(PoseTreeError),
    /// Entry specified more than one of `rpy_rad`, `rpy_deg`, or `quat_xyzw`.
    AmbiguousRotation { parent: String, child: String },
    /// `dora-nav` `robot.yaml` specified both `sensors.lidar.imu_in_lidar` and standalone `sensors.imu`.
    ImuSourceConflict,
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read YAML file: {err}"),
            Self::Yaml(err) => write!(f, "failed to parse YAML: {err}"),
            Self::Tree(err) => write!(f, "pose tree error: {err}"),
            Self::AmbiguousRotation { parent, child } => write!(
                f,
                "ambiguous rotation for static transform {parent} -> {child}: specify at most one of rpy_rad, rpy_deg, or quat_xyzw"
            ),
            Self::ImuSourceConflict => write!(
                f,
                "dora-nav robot.yaml cannot define both sensors.lidar.imu_in_lidar and standalone sensors.imu"
            ),
        }
    }
}

impl std::error::Error for LoaderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Yaml(err) => Some(err),
            Self::Tree(err) => Some(err),
            Self::AmbiguousRotation { .. } | Self::ImuSourceConflict => None,
        }
    }
}

impl From<std::io::Error> for LoaderError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_yaml::Error> for LoaderError {
    fn from(err: serde_yaml::Error) -> Self {
        Self::Yaml(err)
    }
}

impl From<PoseTreeError> for LoaderError {
    fn from(err: PoseTreeError) -> Self {
        Self::Tree(err)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum FramesYamlDoc {
    List(Vec<RawFrameEntry>),
    Wrapped(FramesYamlWrapped),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FramesYamlWrapped {
    transforms: Vec<RawFrameEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFrameEntry {
    parent: String,
    child: String,
    xyz: [f64; 3],
    #[serde(default)]
    rpy_rad: Option<[f64; 3]>,
    #[serde(default)]
    rpy_deg: Option<[f64; 3]>,
    #[serde(default)]
    quat_xyzw: Option<[f64; 4]>,
    #[serde(default)]
    optical: bool,
}

impl RawFrameEntry {
    fn into_spec(self) -> Result<StaticTransformSpec, LoaderError> {
        let pose = match (self.rpy_rad, self.rpy_deg, self.quat_xyzw) {
            (None, None, None) => Pose3::new(self.xyz, [0.0, 0.0, 0.0, 1.0])?,
            (Some(rpy), None, None) => Pose3::from_xyz_rpy(self.xyz, rpy)?,
            (None, Some(rpy_deg), None) => Pose3::from_xyz_rpy_deg(self.xyz, rpy_deg)?,
            (None, None, Some(quat)) => Pose3::new(self.xyz, quat)?,
            _ => {
                return Err(LoaderError::AmbiguousRotation {
                    parent: self.parent,
                    child: self.child,
                });
            }
        };

        Ok(StaticTransformSpec {
            parent: self.parent,
            child: self.child,
            pose,
            optical: self.optical,
        })
    }
}

#[derive(Debug, Default, Deserialize)]
struct RobotYaml {
    #[serde(default)]
    base: Option<BaseSection>,
    #[serde(default)]
    sensors: Option<BTreeMap<String, Option<SensorSection>>>,
}

#[derive(Debug, Default, Deserialize)]
struct BaseSection {
    #[serde(default)]
    base_link: Option<MountSpec>,
}

#[derive(Debug, Default, Deserialize)]
struct SensorSection {
    #[serde(default)]
    mount: Option<MountSpec>,
    #[serde(default)]
    imu_in_lidar: Option<MountSpec>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct MountSpec {
    #[serde(default)]
    xyz: [f64; 3],
    #[serde(default)]
    rpy: [f64; 3],
}

impl MountSpec {
    fn to_pose(&self) -> Result<Pose3, LoaderError> {
        Ok(Pose3::from_xyz_rpy(self.xyz, self.rpy)?)
    }
}

/// Parses a `frames.yaml` string into validated [`StaticTransformSpec`] entries without mutating a tree.
///
/// Accepts either a top-level YAML sequence of transform entries or a top-level mapping with a
/// `transforms:` key. Each item accepts `{parent, child, xyz, rpy_rad | rpy_deg | quat_xyzw, optical?}`.
pub fn parse_frames_yaml_str(yaml: &str) -> Result<Vec<StaticTransformSpec>, LoaderError> {
    let doc: Option<FramesYamlDoc> = serde_yaml::from_str(yaml)?;
    let entries = match doc {
        None => Vec::new(),
        Some(FramesYamlDoc::List(list)) => list,
        Some(FramesYamlDoc::Wrapped(wrapped)) => wrapped.transforms,
    };

    entries.into_iter().map(RawFrameEntry::into_spec).collect()
}

/// Registers validated [`StaticTransformSpec`] entries as static edges in `tree`.
///
/// When `spec.optical` is `true`, also registers `<child>_optical` under `<child>` with
/// [`Pose3::BODY_TO_OPTICAL`] and appends that `(child_id, optical_id)` pair to the returned list.
pub fn apply_static_specs(
    tree: &PoseTree,
    specs: &[StaticTransformSpec],
) -> Result<Vec<(FrameId, FrameId)>, LoaderError> {
    for spec in specs {
        PoseTreeArena::validate_frame_name(&spec.parent)?;
        PoseTreeArena::validate_frame_name(&spec.child)?;
        if spec.optical {
            let optical_name = format!("{}_optical", spec.child);
            PoseTreeArena::validate_frame_name(&optical_name)?;
        }
    }

    let mut registered = Vec::with_capacity(specs.len());
    for spec in specs {
        let parent_id = tree.find_or_create_frame(&spec.parent)?;
        let child_id = tree.find_or_create_frame(&spec.child)?;
        tree.set_static(parent_id, child_id, spec.pose)?;
        registered.push((parent_id, child_id));

        if spec.optical {
            let optical_name = format!("{}_optical", spec.child);
            let optical_id = tree.find_or_create_frame(&optical_name)?;
            tree.set_static(child_id, optical_id, Pose3::BODY_TO_OPTICAL)?;
            registered.push((child_id, optical_id));
        }
    }
    Ok(registered)
}

/// Parses and registers static mounts from a `frames.yaml` string into `tree`.
///
/// Supports both top-level sequences and `transforms:`-wrapped mappings.
/// Each entry has `{parent, child, xyz: [x, y, z]}` plus at most one of `rpy_rad`, `rpy_deg`, or
/// `quat_xyzw` (defaulting to identity rotation if omitted), and optional `optical: bool` (default
/// `false`). When `optical: true`, `<child>_optical` is registered under `<child>` with
/// [`Pose3::BODY_TO_OPTICAL`].
pub fn load_frames_yaml_str(
    tree: &PoseTree,
    yaml: &str,
) -> Result<Vec<(FrameId, FrameId)>, LoaderError> {
    let specs = parse_frames_yaml_str(yaml)?;
    apply_static_specs(tree, &specs)
}

/// Reads and loads static mounts from a `frames.yaml` file on disk into `tree`.
pub fn load_frames_yaml_file(
    tree: &PoseTree,
    path: &Path,
) -> Result<Vec<(FrameId, FrameId)>, LoaderError> {
    let content = fs::read_to_string(path)?;
    load_frames_yaml_str(tree, &content)
}

/// Parses and registers static mounts from a `dora-nav` `robot.yaml` string into `tree`.
///
/// Conventions (per `dora-nav` `ROBOT_PROFILE.md`):
/// - All angles are radians (`{xyz: [x, y, z], rpy: [roll, pitch, yaw]}` using `Rz(yaw) * Ry(pitch) * Rx(roll)`).
/// - Registers `base_footprint -> base_link` from `base.base_link` (defaulting to identity if omitted).
/// - Registers `base_footprint -> <sensor_name>` for every `sensors.<sensor_name>.mount`.
/// - Registers `lidar -> imu` from `sensors.lidar.imu_in_lidar`, returning
///   [`LoaderError::ImuSourceConflict`] if standalone `sensors.imu` is also present.
/// - Ignores unrelated `dora-nav` configuration fields (`driver`, `params`, `kinematics`, etc.).
pub fn load_dora_nav_robot_yaml_str(
    tree: &PoseTree,
    yaml: &str,
) -> Result<Vec<(FrameId, FrameId)>, LoaderError> {
    let doc: RobotYaml = serde_yaml::from_str::<Option<RobotYaml>>(yaml)?.unwrap_or_default();
    let mut specs = Vec::new();

    let base_pose = match doc.base.and_then(|b| b.base_link) {
        Some(spec) => spec.to_pose()?,
        None => Pose3::identity(),
    };
    specs.push(StaticTransformSpec {
        parent: "base_footprint".to_string(),
        child: "base_link".to_string(),
        pose: base_pose,
        optical: false,
    });

    if let Some(sensors) = doc.sensors {
        let imu_in_lidar = sensors
            .get("lidar")
            .and_then(|s| s.as_ref())
            .and_then(|s| s.imu_in_lidar.as_ref());

        if imu_in_lidar.is_some() && sensors.contains_key("imu") {
            return Err(LoaderError::ImuSourceConflict);
        }

        for (sensor_name, maybe_sensor) in &sensors {
            if let Some(sensor) = maybe_sensor {
                if let Some(mount) = &sensor.mount {
                    specs.push(StaticTransformSpec {
                        parent: "base_footprint".to_string(),
                        child: sensor_name.clone(),
                        pose: mount.to_pose()?,
                        optical: false,
                    });
                }
            }
        }

        if let Some(imu_mount) = imu_in_lidar {
            specs.push(StaticTransformSpec {
                parent: "lidar".to_string(),
                child: "imu".to_string(),
                pose: imu_mount.to_pose()?,
                optical: false,
            });
        }
    }

    apply_static_specs(tree, &specs)
}

/// Reads and loads static mounts from a `dora-nav` `robot.yaml` file on disk into `tree`.
pub fn load_dora_nav_robot_yaml_file(
    tree: &PoseTree,
    path: &Path,
) -> Result<Vec<(FrameId, FrameId)>, LoaderError> {
    let content = fs::read_to_string(path)?;
    load_dora_nav_robot_yaml_str(tree, &content)
}
