//! Standalone Zenoh `1.x` static-TF host, authority bridge, and monitor for `dora-pose-tree`.
//!
//! Loads `dora-nav` `robot.yaml` and/or `frames.yaml` static transforms into a local [`PoseTree`],
//! publishes per-edge `static/{parent_key}/{child_key}` and `manifest/{key}` entries via Zenoh
//! `AdvancedPublisher`, optionally acts as a persistent static-TF authority mirroring remote
//! calibration hot-reloads, and keeps the local [`PoseTree`] synchronized with live dynamic,
//! static, manifest, and edge-removal updates.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use dora_pose_tree::{
    load_dora_nav_robot_yaml_file, load_frames_yaml_file, FrameId, FrameKey, Pose3, PoseTree,
    PoseTreeConfig,
};
use dora_pose_tree_sync::zenoh_sync::{
    open_zenoh_session, validate_robot_id, ZenohTfError, ZenohTfMode, ZenohTfPublisher,
    ZenohTfSubscriber,
};
use zenoh::sample::Locality;

#[derive(Debug, Clone, PartialEq, Eq)]
struct BridgeArgs {
    robot_id: String,
    frames_yamls: Vec<PathBuf>,
    robot_yaml: Option<PathBuf>,
    listen: Vec<String>,
    connect: Vec<String>,
    mode: ZenohTfMode,
    multicast: bool,
    static_authority: bool,
    monitor_interval_ms: u64,
    show_help: bool,
}

impl Default for BridgeArgs {
    fn default() -> Self {
        Self {
            robot_id: "robot".to_string(),
            frames_yamls: Vec::new(),
            robot_yaml: None,
            listen: Vec::new(),
            connect: Vec::new(),
            mode: ZenohTfMode::Peer,
            multicast: true,
            static_authority: true,
            monitor_interval_ms: 0,
            show_help: false,
        }
    }
}

fn usage_text() -> &'static str {
    "Usage: dora-tf-zenoh-bridge [OPTIONS]

Options:
  --robot-id <ID>              Robot namespace in dora/tf/<ID>/... (default: robot)
  --frames-yaml <PATH>         Load static mounts from frames.yaml (repeatable)
  --robot-yaml <PATH>          Load static mounts from dora-nav robot.yaml
  --listen <ENDPOINT>          Zenoh listen endpoint, e.g. tcp/0.0.0.0:7447 (repeatable)
  --connect <ENDPOINT>         Zenoh connect endpoint, e.g. tcp/127.0.0.1:7447 (repeatable)
  --mode <peer|client|router>  Zenoh session mode (default: peer)
  --no-multicast               Disable Zenoh UDP multicast scouting
  --no-static-authority        Do not mirror remote static/manifest updates
  --monitor-interval-ms <MS>   Log tree version and packet stats every MS ms (0 disables)
  -h, --help                   Show this help message"
}

fn parse_mode(raw: &str) -> Result<ZenohTfMode, String> {
    match raw {
        "peer" => Ok(ZenohTfMode::Peer),
        "client" => Ok(ZenohTfMode::Client),
        "router" => Ok(ZenohTfMode::Router),
        other => Err(format!(
            "invalid --mode '{other}': expected one of peer, client, router"
        )),
    }
}

fn next_arg<I>(args: &mut I, flag: &str) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args<I>(iter: I) -> Result<BridgeArgs, String>
where
    I: IntoIterator<Item = String>,
{
    let mut out = BridgeArgs::default();
    let mut args = iter.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                out.show_help = true;
                return Ok(out);
            }
            "--robot-id" => out.robot_id = next_arg(&mut args, "--robot-id")?,
            "--frames-yaml" => {
                out.frames_yamls
                    .push(PathBuf::from(next_arg(&mut args, "--frames-yaml")?));
            }
            "--robot-yaml" => {
                out.robot_yaml = Some(PathBuf::from(next_arg(&mut args, "--robot-yaml")?));
            }
            "--listen" => out.listen.push(next_arg(&mut args, "--listen")?),
            "--connect" => out.connect.push(next_arg(&mut args, "--connect")?),
            "--mode" => out.mode = parse_mode(&next_arg(&mut args, "--mode")?)?,
            "--no-multicast" => out.multicast = false,
            "--no-static-authority" => out.static_authority = false,
            "--monitor-interval-ms" => {
                let raw = next_arg(&mut args, "--monitor-interval-ms")?;
                out.monitor_interval_ms = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --monitor-interval-ms '{raw}': {e}"))?;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    validate_robot_id(&out.robot_id).map_err(|e| e.to_string())?;
    Ok(out)
}

fn load_static_edges(
    tree: &PoseTree,
    args: &BridgeArgs,
) -> Result<Vec<(FrameKey, FrameKey, Pose3)>, String> {
    let mut edge_ids: Vec<(FrameId, FrameId)> = Vec::new();
    if let Some(robot_yaml) = &args.robot_yaml {
        let loaded = load_dora_nav_robot_yaml_file(tree, robot_yaml)
            .map_err(|e| format!("failed to load robot.yaml {}: {e}", robot_yaml.display()))?;
        edge_ids.extend(loaded);
    }
    for frames_yaml in &args.frames_yamls {
        let loaded = load_frames_yaml_file(tree, frames_yaml)
            .map_err(|e| format!("failed to load frames.yaml {}: {e}", frames_yaml.display()))?;
        edge_ids.extend(loaded);
    }

    let mut edges = Vec::with_capacity(edge_ids.len());
    for (parent_id, child_id) in edge_ids {
        let parent_key = tree
            .frame_key(parent_id)
            .ok_or_else(|| "missing FrameKey for loaded parent frame".to_string())?;
        let child_key = tree
            .frame_key(child_id)
            .ok_or_else(|| "missing FrameKey for loaded child frame".to_string())?;
        let pose = tree
            .get_latest(parent_id, child_id)
            .map_err(|e| format!("failed to query loaded static edge: {e}"))?;
        edges.push((parent_key, child_key, pose));
    }
    Ok(edges)
}

async fn run_bridge(args: BridgeArgs) -> Result<(), ZenohTfError> {
    let tree = Arc::new(PoseTree::new(PoseTreeConfig::default()));
    let static_edges = load_static_edges(&tree, &args).map_err(ZenohTfError::Config)?;

    let session =
        open_zenoh_session(args.mode, &args.listen, &args.connect, args.multicast).await?;
    let publisher = ZenohTfPublisher::from_session(
        session.clone(),
        args.robot_id.clone(),
        args.static_authority,
    )
    .await?;

    let manifest_count = publisher.publish_manifest_from_tree(&tree).await?;
    for (parent_key, child_key, pose) in &static_edges {
        publisher
            .publish_static(*parent_key, *child_key, *pose)
            .await?;
    }

    let subscriber = ZenohTfSubscriber::from_session_with_origin(
        session.clone(),
        args.robot_id.clone(),
        tree.clone(),
        Locality::Remote,
    )
    .await?;

    eprintln!(
        "dora-tf-zenoh-bridge ready: robot_id={} zid={} manifests={} static_edges={} static_authority={}",
        args.robot_id,
        session.zid(),
        manifest_count,
        static_edges.len(),
        args.static_authority
    );

    if args.monitor_interval_ms > 0 {
        let mut ticker = tokio::time::interval(Duration::from_millis(args.monitor_interval_ms));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                res = tokio::signal::ctrl_c() => {
                    let _ = res;
                    break;
                }
                _ = ticker.tick() => {
                    let mut frame_count = 0usize;
                    tree.for_each_frame(|_, _, _| frame_count += 1);
                    eprintln!(
                        "dora-tf-zenoh-bridge status: version={} frames={} applied_packets={} errors={} mirrored_static={}",
                        tree.current_version(),
                        frame_count,
                        subscriber.applied_packets(),
                        subscriber.error_count(),
                        publisher.mirrored_static_updates(),
                    );
                }
            }
        }
    } else {
        let _ = tokio::signal::ctrl_c().await;
    }

    subscriber.close().await?;
    publisher.close().await?;
    session.close().await?;
    Ok(())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> ExitCode {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err}\n\n{}", usage_text());
            return ExitCode::from(2);
        }
    };

    if args.show_help {
        println!("{}", usage_text());
        return ExitCode::SUCCESS;
    }

    if let Err(err) = run_bridge(args).await {
        eprintln!("dora-tf-zenoh-bridge error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(suffix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "dora_tf_zenoh_bridge_{}_{}_{}",
            std::process::id(),
            nanos,
            suffix
        ))
    }

    #[test]
    fn test_parse_bridge_args() {
        let parsed = parse_args(
            [
                "--robot-id",
                "tracer_01",
                "--frames-yaml",
                "/tmp/a.yaml",
                "--frames-yaml",
                "/tmp/b.yaml",
                "--robot-yaml",
                "/tmp/robot.yaml",
                "--listen",
                "tcp/127.0.0.1:7447",
                "--connect",
                "tcp/127.0.0.1:7448",
                "--mode",
                "router",
                "--no-multicast",
                "--no-static-authority",
                "--monitor-interval-ms",
                "500",
            ]
            .into_iter()
            .map(str::to_string),
        )
        .unwrap();

        assert_eq!(parsed.robot_id, "tracer_01");
        assert_eq!(
            parsed.frames_yamls,
            vec![PathBuf::from("/tmp/a.yaml"), PathBuf::from("/tmp/b.yaml")]
        );
        assert_eq!(parsed.robot_yaml, Some(PathBuf::from("/tmp/robot.yaml")));
        assert_eq!(parsed.listen, vec!["tcp/127.0.0.1:7447"]);
        assert_eq!(parsed.connect, vec!["tcp/127.0.0.1:7448"]);
        assert_eq!(parsed.mode, ZenohTfMode::Router);
        assert!(!parsed.multicast);
        assert!(!parsed.static_authority);
        assert_eq!(parsed.monitor_interval_ms, 500);
        assert!(!parsed.show_help);
    }

    #[test]
    fn test_parse_bridge_args_rejects_invalid_inputs() {
        assert!(parse_args(["--unknown"].into_iter().map(str::to_string)).is_err());
        assert!(parse_args(["--robot-id", "bad/id"].into_iter().map(str::to_string)).is_err());
        assert!(parse_args(["--mode", "invalid"].into_iter().map(str::to_string)).is_err());
        assert!(parse_args(
            ["--monitor-interval-ms", "abc"]
                .into_iter()
                .map(str::to_string)
        )
        .is_err());
    }

    #[test]
    fn test_load_static_edges_from_robot_and_frames_yaml() {
        let robot_path = unique_temp_path("robot.yaml");
        let frames_path = unique_temp_path("frames.yaml");

        fs::write(
            &robot_path,
            "base:\n  base_link:\n    xyz: [0.0, 0.0, 0.1]\n    rpy: [0.0, 0.0, 0.0]\nsensors:\n  lidar:\n    mount:\n      xyz: [0.2, 0.0, 0.3]\n      rpy: [0.0, 0.0, 0.0]\n",
        )
        .unwrap();
        fs::write(
            &frames_path,
            "- parent: base_footprint\n  child: arm_base\n  xyz: [0.15, 0.0, 0.25]\n  optical: false\n- parent: ee_link\n  child: wrist_d405\n  xyz: [0.04, 0.0, 0.06]\n  optical: true\n",
        )
        .unwrap();

        let args = BridgeArgs {
            robot_yaml: Some(robot_path.clone()),
            frames_yamls: vec![frames_path.clone()],
            ..BridgeArgs::default()
        };
        let tree = PoseTree::new(PoseTreeConfig::default());
        let edges = load_static_edges(&tree, &args).unwrap();

        let _ = fs::remove_file(&robot_path);
        let _ = fs::remove_file(&frames_path);

        // base_footprint->base_link, base_footprint->lidar, base_footprint->arm_base,
        // ee_link->wrist_d405_link, wrist_d405_link->wrist_d405_optical
        assert_eq!(edges.len(), 5);
        assert!(tree.find_frame("wrist_d405_optical").is_some());
    }
}
