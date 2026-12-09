//! Optional Zenoh `1.x` per-edge TF replicator (`feature = "zenoh"`).
//!
//! # Key Expressions
//! - Dynamic transforms: `dora/tf/{robot_id}/dynamic`
//! - Static edges: `dora/tf/{robot_id}/static/{parent_key:016x}/{child_key:016x}`
//! - Frame manifests: `dora/tf/{robot_id}/manifest/{key:016x}`
//! - Edge removals: `dora/tf/{robot_id}/remove`
//!
//! # Per-Edge Static Caching & Calibration Hot-Reload Authority
//!
//! Each static edge and frame manifest entry is published via its own `zenoh-ext`
//! [`zenoh_ext::AdvancedPublisher`] with `CacheConfig::default().max_samples(1)`
//! and `publisher_detection()`. Because a Zenoh `AdvancedPublisher`'s cache lives with that
//! publisher instance, a transient tool (such as a hand-eye calibration updater that connects,
//! publishes one updated `ee_link -> wrist_d405_link` pose, and exits) would lose its cache when
//! dropped unless a persistent host adopts the update.
//!
//! Enabling [`ZenohTfPublisherBuilder::accept_remote_static_updates`] (or
//! [`ZenohTfPublisher::with_static_authority`]) turns the long-lived host/bridge into a
//! static-TF authority: it subscribes to remote `static/**`, `manifest/**`, and `remove`
//! updates (`Locality::Remote`) via `AdvancedSubscriber`, adopts incoming edge updates into its
//! own persistent per-edge `AdvancedPublisher` cache, and evicts removed edges so late joiners
//! continue receiving the latest calibration even after transient tools disconnect.
//!
//! Note: Zenoh `1.x` requires a multi-thread Tokio runtime (`#[tokio::main(flavor = "multi_thread")]`).

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use dora_pose_tree::{FrameKey, Pose3, PoseTree, PoseTreeError};
use dora_pose_tree_wire::{
    apply_wire_bytes, decode_manifest, decode_remove_batch, decode_static_batch,
    encode_dynamic_batch, encode_manifest, encode_remove_batch, encode_static_batch, encoded_size,
    PacketKind, TfFrameEntry, TfRemoveEdge, TfWireSample, WireError,
};
use tokio::sync::{watch, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use zenoh::config::EndPoint;
use zenoh::key_expr::KeyExpr;
use zenoh::pubsub::{Publisher, Subscriber};
use zenoh::qos::CongestionControl;
use zenoh::sample::{Locality, Sample, SampleKind};
use zenoh::{Session, Wait};
use zenoh_ext::{
    AdvancedPublisher, AdvancedPublisherBuilderExt, AdvancedSubscriber,
    AdvancedSubscriberBuilderExt, CacheConfig, HistoryConfig, MissDetectionConfig,
};

const AUTHORITY_MIRROR_ATTACHMENT: &[u8] = b"dpt-authority-mirror-v1";
const SINGLE_SAMPLE_PACKET_BYTES: usize = encoded_size(PacketKind::StaticBatch, 1);
const SINGLE_MANIFEST_PACKET_BYTES: usize = encoded_size(PacketKind::FrameManifest, 1);
const SINGLE_REMOVE_PACKET_BYTES: usize = encoded_size(PacketKind::RemoveEdgeBatch, 1);

/// Zenoh session role used when opening a TF replicator session from [`ZenohTfConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZenohTfMode {
    #[default]
    Peer,
    Client,
    Router,
}

impl ZenohTfMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Peer => "peer",
            Self::Client => "client",
            Self::Router => "router",
        }
    }
}

/// Configuration for [`ZenohTfPublisher`] and [`ZenohTfSubscriber`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZenohTfConfig {
    /// Robot namespace used in `dora/tf/{robot_id}/...` key expressions.
    pub robot_id: String,
    /// Zenoh endpoints (e.g. `tcp/127.0.0.1:7447`).
    pub endpoints: Vec<String>,
    /// Enables or disables Zenoh UDP multicast scouting.
    pub multicast: bool,
}

impl Default for ZenohTfConfig {
    fn default() -> Self {
        Self {
            robot_id: "robot".to_string(),
            endpoints: Vec::new(),
            multicast: true,
        }
    }
}

/// Errors returned by Zenoh TF replication setup and operations.
#[derive(Debug)]
pub enum ZenohTfError {
    /// Underlying `DPT1` wire codec or `PoseTree` error.
    Wire(WireError),
    /// Underlying Zenoh transport, session, or key-expression error.
    Zenoh(zenoh::Error),
    /// Invalid configuration (e.g., malformed `robot_id` or endpoint).
    Config(String),
}

impl fmt::Display for ZenohTfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(err) => write!(f, "wire/tree error: {err}"),
            Self::Zenoh(err) => write!(f, "zenoh error: {err}"),
            Self::Config(msg) => write!(f, "zenoh config error: {msg}"),
        }
    }
}

impl std::error::Error for ZenohTfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Wire(err) => Some(err),
            Self::Zenoh(err) => Some(err.as_ref()),
            Self::Config(_) => None,
        }
    }
}

impl From<WireError> for ZenohTfError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<PoseTreeError> for ZenohTfError {
    fn from(err: PoseTreeError) -> Self {
        Self::Wire(WireError::Tree(err))
    }
}

impl From<zenoh::Error> for ZenohTfError {
    fn from(err: zenoh::Error) -> Self {
        Self::Zenoh(err)
    }
}

/// Conversion trait allowing Zenoh sync helpers to accept either [`FrameKey`] or UTF-8 frame names.
pub trait IntoFrameKey {
    /// Converts `self` into its canonical 64-bit FNV-1a [`FrameKey`].
    fn into_frame_key(self) -> FrameKey;
}

impl IntoFrameKey for FrameKey {
    fn into_frame_key(self) -> FrameKey {
        self
    }
}

impl IntoFrameKey for &FrameKey {
    fn into_frame_key(self) -> FrameKey {
        *self
    }
}

impl IntoFrameKey for &str {
    fn into_frame_key(self) -> FrameKey {
        FrameKey::from_name(self)
    }
}

impl IntoFrameKey for &String {
    fn into_frame_key(self) -> FrameKey {
        FrameKey::from_name(self.as_str())
    }
}

impl IntoFrameKey for String {
    fn into_frame_key(self) -> FrameKey {
        FrameKey::from_name(self.as_str())
    }
}

/// Validates that `robot_id` is a single canonical Zenoh key-expression chunk.
pub fn validate_robot_id(robot_id: &str) -> Result<(), ZenohTfError> {
    if robot_id.is_empty()
        || robot_id.contains('/')
        || robot_id.contains('*')
        || robot_id.contains('?')
        || robot_id.contains('$')
        || robot_id.contains('#')
        || robot_id.chars().any(char::is_whitespace)
    {
        return Err(ZenohTfError::Config(format!(
            "invalid robot_id '{robot_id}': must be a non-empty single key-expression chunk"
        )));
    }
    Ok(())
}

/// Returns the Zenoh key expression for dynamic TF batches: `dora/tf/{robot_id}/dynamic`.
pub fn dynamic_key_expr(robot_id: &str) -> String {
    format!("dora/tf/{robot_id}/dynamic")
}

/// Returns the per-edge Zenoh key expression for a static transform:
/// `dora/tf/{robot_id}/static/{parent_key:016x}/{child_key:016x}`.
pub fn static_edge_key_expr(robot_id: &str, parent_key: FrameKey, child_key: FrameKey) -> String {
    format!(
        "dora/tf/{robot_id}/static/{:016x}/{:016x}",
        parent_key.0, child_key.0
    )
}

/// Returns the wildcard Zenoh key expression matching all static edges for `robot_id`.
pub fn static_wildcard_key_expr(robot_id: &str) -> String {
    format!("dora/tf/{robot_id}/static/**")
}

/// Returns the per-frame Zenoh key expression for a manifest entry:
/// `dora/tf/{robot_id}/manifest/{key:016x}`.
pub fn manifest_key_expr(robot_id: &str, key: FrameKey) -> String {
    format!("dora/tf/{robot_id}/manifest/{:016x}", key.0)
}

/// Returns the wildcard Zenoh key expression matching all manifest entries for `robot_id`.
pub fn manifest_wildcard_key_expr(robot_id: &str) -> String {
    format!("dora/tf/{robot_id}/manifest/**")
}

/// Returns the Zenoh key expression for edge removal notifications: `dora/tf/{robot_id}/remove`.
pub fn remove_key_expr(robot_id: &str) -> String {
    format!("dora/tf/{robot_id}/remove")
}

/// Opens a configured Zenoh [`Session`] from explicit listen/connect endpoints and multicast flags.
pub async fn open_zenoh_session(
    mode: ZenohTfMode,
    listen_endpoints: &[String],
    connect_endpoints: &[String],
    multicast: bool,
) -> Result<Session, ZenohTfError> {
    let mut cfg = zenoh::Config::default();
    cfg.insert_json5("mode", &format!("\"{}\"", mode.as_str()))
        .map_err(|e| ZenohTfError::Config(format!("failed to set Zenoh mode: {e}")))?;
    cfg.insert_json5(
        "scouting/multicast/enabled",
        if multicast { "true" } else { "false" },
    )
    .map_err(|e| ZenohTfError::Config(format!("failed to set multicast flag: {e}")))?;

    if !listen_endpoints.is_empty() {
        let json_list = encode_endpoint_json_array(listen_endpoints)?;
        cfg.insert_json5("listen/endpoints", &json_list)
            .map_err(|e| ZenohTfError::Config(format!("failed to set listen endpoints: {e}")))?;
    } else if !multicast && mode == ZenohTfMode::Peer {
        cfg.insert_json5("listen/endpoints", "[]")
            .map_err(|e| ZenohTfError::Config(format!("failed to clear listen endpoints: {e}")))?;
    }

    if !connect_endpoints.is_empty() {
        let json_list = encode_endpoint_json_array(connect_endpoints)?;
        cfg.insert_json5("connect/endpoints", &json_list)
            .map_err(|e| ZenohTfError::Config(format!("failed to set connect endpoints: {e}")))?;
    }

    Ok(zenoh::open(cfg).await?)
}

async fn open_configured_session(
    config: &ZenohTfConfig,
    mode: ZenohTfMode,
    listen: bool,
    extra_listen_endpoints: &[String],
) -> Result<Session, ZenohTfError> {
    validate_robot_id(&config.robot_id)?;
    let (listen_eps, connect_eps) = if listen {
        let mut combined = config.endpoints.clone();
        combined.extend(extra_listen_endpoints.iter().cloned());
        (combined, Vec::new())
    } else {
        (extra_listen_endpoints.to_vec(), config.endpoints.clone())
    };
    open_zenoh_session(mode, &listen_eps, &connect_eps, config.multicast).await
}

fn encode_endpoint_json_array(raw: &[String]) -> Result<String, ZenohTfError> {
    let mut out = String::from("[");
    for (idx, s) in raw.iter().enumerate() {
        let parsed = s
            .parse::<EndPoint>()
            .map_err(|e| ZenohTfError::Config(format!("invalid Zenoh endpoint '{s}': {e}")))?;
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        for ch in parsed.to_string().chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push(']');
    Ok(out)
}

fn owned_ke(raw: String) -> Result<KeyExpr<'static>, ZenohTfError> {
    Ok(KeyExpr::try_from(raw)?.into_owned())
}

async fn declare_cached_advanced_publisher(
    session: &Session,
    key_expr_str: String,
) -> Result<Arc<AdvancedPublisher<'static>>, ZenohTfError> {
    let session = session.clone();
    let ke = owned_ke(key_expr_str)?;
    let publisher = tokio::task::spawn_blocking(move || {
        session
            .declare_publisher(ke)
            .cache(CacheConfig::default().max_samples(1))
            .sample_miss_detection(MissDetectionConfig::default())
            .publisher_detection()
            .wait()
    })
    .await
    .map_err(|e| ZenohTfError::Config(format!("join error declaring AdvancedPublisher: {e}")))??;
    Ok(Arc::new(publisher))
}

async fn declare_history_advanced_subscriber(
    session: &Session,
    key_expr_str: String,
    origin: Locality,
) -> Result<AdvancedSubscriber<zenoh::handlers::FifoChannelHandler<Sample>>, ZenohTfError> {
    let session = session.clone();
    let ke = owned_ke(key_expr_str)?;
    let subscriber = tokio::task::spawn_blocking(move || {
        session
            .declare_subscriber(ke)
            .history(
                HistoryConfig::default()
                    .detect_late_publishers()
                    .max_samples(1),
            )
            .allowed_origin(origin)
            .wait()
    })
    .await
    .map_err(|e| ZenohTfError::Config(format!("join error declaring AdvancedSubscriber: {e}")))??;
    Ok(subscriber)
}

fn encode_single_static_packet(
    parent_key: FrameKey,
    child_key: FrameKey,
    pose: Pose3,
) -> Result<[u8; SINGLE_SAMPLE_PACKET_BYTES], ZenohTfError> {
    let sample = TfWireSample::new_static(parent_key, child_key, pose);
    let mut buf = [0u8; SINGLE_SAMPLE_PACKET_BYTES];
    let n = encode_static_batch(&[sample], &mut buf)?;
    debug_assert_eq!(n, SINGLE_SAMPLE_PACKET_BYTES);
    Ok(buf)
}

fn encode_single_manifest_packet(
    entry: TfFrameEntry,
) -> Result<[u8; SINGLE_MANIFEST_PACKET_BYTES], ZenohTfError> {
    let mut buf = [0u8; SINGLE_MANIFEST_PACKET_BYTES];
    let n = encode_manifest(&[entry], &mut buf)?;
    debug_assert_eq!(n, SINGLE_MANIFEST_PACKET_BYTES);
    Ok(buf)
}

fn poses_bit_equal(a: &Pose3, b: &Pose3) -> bool {
    a.translation
        .iter()
        .zip(b.translation.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.rotation
            .iter()
            .zip(b.rotation.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn is_authority_mirror_sample(sample: &Sample) -> bool {
    sample
        .attachment()
        .is_some_and(|att| att.to_bytes().as_ref() == AUTHORITY_MIRROR_ATTACHMENT)
}

struct CachedStaticEntry {
    directed_key: (u64, u64),
    publisher: Arc<AdvancedPublisher<'static>>,
    pose: Pose3,
}

struct CachedManifestEntry {
    publisher: Arc<AdvancedPublisher<'static>>,
    name: String,
}

type StaticEdgeSlot = Arc<AsyncMutex<Option<CachedStaticEntry>>>;
type StaticEdgesMap = Arc<AsyncMutex<HashMap<(u64, u64), StaticEdgeSlot>>>;
type ManifestSlot = Arc<AsyncMutex<Option<CachedManifestEntry>>>;
type ManifestEntriesMap = Arc<AsyncMutex<HashMap<u64, ManifestSlot>>>;

const fn canonical_edge_key(a: u64, b: u64) -> (u64, u64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

async fn get_or_create_static_slot(
    static_entries: &StaticEdgesMap,
    a: FrameKey,
    b: FrameKey,
) -> StaticEdgeSlot {
    let key = canonical_edge_key(a.0, b.0);
    let mut map = static_entries.lock().await;
    map.entry(key)
        .or_insert_with(|| Arc::new(AsyncMutex::new(None)))
        .clone()
}

async fn get_or_create_manifest_slot(
    manifest_entries: &ManifestEntriesMap,
    key: FrameKey,
) -> ManifestSlot {
    let mut map = manifest_entries.lock().await;
    map.entry(key.0)
        .or_insert_with(|| Arc::new(AsyncMutex::new(None)))
        .clone()
}

#[derive(Clone, Copy)]
enum PublishOrigin {
    Direct,
    AuthorityMirror,
}

impl PublishOrigin {
    const fn skip_if_unchanged(self) -> bool {
        matches!(self, Self::AuthorityMirror)
    }

    const fn attachment(self) -> Option<&'static [u8]> {
        match self {
            Self::Direct => None,
            Self::AuthorityMirror => Some(AUTHORITY_MIRROR_ATTACHMENT),
        }
    }
}

async fn publish_static_serialized(
    session: &Session,
    robot_id: &str,
    static_entries: &StaticEdgesMap,
    parent_key: FrameKey,
    child_key: FrameKey,
    pose: Pose3,
    origin: PublishOrigin,
) -> Result<bool, ZenohTfError> {
    let buf = encode_single_static_packet(parent_key, child_key, pose)?;
    let slot = get_or_create_static_slot(static_entries, parent_key, child_key).await;
    let mut guard = slot.lock().await;

    let directed = (parent_key.0, child_key.0);
    if origin.skip_if_unchanged() {
        if let Some(existing) = guard.as_ref() {
            if (existing.directed_key == directed && poses_bit_equal(&existing.pose, &pose))
                || (existing.directed_key == (child_key.0, parent_key.0)
                    && poses_bit_equal(&existing.pose, &pose.inverse()))
            {
                return Ok(false);
            }
        }
    }

    let publisher = match guard.as_ref() {
        Some(existing) if existing.directed_key == directed => existing.publisher.clone(),
        _ => {
            // Drop any reversed-direction AdvancedPublisher before declaring the new keyexpr.
            *guard = None;
            let ke = static_edge_key_expr(robot_id, parent_key, child_key);
            declare_cached_advanced_publisher(session, ke).await?
        }
    };

    let mut put = publisher.put(buf.as_slice());
    if let Some(att) = origin.attachment() {
        put = put.attachment(att);
    }
    put.await?;

    *guard = Some(CachedStaticEntry {
        directed_key: directed,
        publisher,
        pose,
    });
    Ok(true)
}

async fn publish_manifest_serialized(
    session: &Session,
    robot_id: &str,
    manifest_entries: &ManifestEntriesMap,
    key: FrameKey,
    name: &str,
    entry: TfFrameEntry,
    origin: PublishOrigin,
) -> Result<bool, ZenohTfError> {
    let buf = encode_single_manifest_packet(entry)?;
    let slot = get_or_create_manifest_slot(manifest_entries, key).await;
    let mut guard = slot.lock().await;

    if origin.skip_if_unchanged() {
        if let Some(existing) = guard.as_ref() {
            if existing.name == name {
                return Ok(false);
            }
        }
    }

    let publisher = match guard.as_ref() {
        Some(existing) => existing.publisher.clone(),
        None => {
            let ke = manifest_key_expr(robot_id, key);
            declare_cached_advanced_publisher(session, ke).await?
        }
    };

    let mut put = publisher.put(buf.as_slice());
    if let Some(att) = origin.attachment() {
        put = put.attachment(att);
    }
    put.await?;

    *guard = Some(CachedManifestEntry {
        publisher,
        name: name.to_string(),
    });
    Ok(true)
}

/// Builder for [`ZenohTfPublisher`].
#[derive(Debug, Clone)]
pub struct ZenohTfPublisherBuilder {
    config: ZenohTfConfig,
    mode: ZenohTfMode,
    listen: bool,
    extra_listen_endpoints: Vec<String>,
    accept_remote_static_updates: bool,
}

impl ZenohTfPublisherBuilder {
    /// Creates a new builder from `config` (defaults to connector `Peer` mode with static
    /// mirroring disabled).
    pub fn new(config: ZenohTfConfig) -> Self {
        Self {
            config,
            mode: ZenohTfMode::Peer,
            listen: false,
            extra_listen_endpoints: Vec::new(),
            accept_remote_static_updates: false,
        }
    }

    /// Sets the Zenoh session mode (`Peer`, `Client`, or `Router`).
    pub fn mode(mut self, mode: ZenohTfMode) -> Self {
        self.mode = mode;
        self
    }

    /// When `true`, binds `config.endpoints` as listener endpoints instead of connect endpoints.
    pub fn listen(mut self, listen: bool) -> Self {
        self.listen = listen;
        self
    }

    /// Adds explicit listener endpoints while keeping `config.endpoints` as connect endpoints.
    pub fn listen_endpoints(mut self, endpoints: impl IntoIterator<Item = String>) -> Self {
        self.extra_listen_endpoints.extend(endpoints);
        self
    }

    /// Enables or disables static-TF authority mode (`true` subscribes to remote `static/**`,
    /// `manifest/**`, and `remove` updates and mirrors/caches them for late joiners).
    pub fn accept_remote_static_updates(mut self, enable: bool) -> Self {
        self.accept_remote_static_updates = enable;
        self
    }

    /// Opens the Zenoh session and constructs [`ZenohTfPublisher`].
    pub async fn build(self) -> Result<ZenohTfPublisher, ZenohTfError> {
        let session = open_configured_session(
            &self.config,
            self.mode,
            self.listen,
            &self.extra_listen_endpoints,
        )
        .await?;
        ZenohTfPublisher::init_with_session(
            session,
            self.config.robot_id,
            self.accept_remote_static_updates,
            true,
        )
        .await
    }
}

/// Zenoh `1.x` TF publisher with per-edge cached static & manifest `AdvancedPublisher`s and
/// optional persistent static-authority mirroring.
pub struct ZenohTfPublisher {
    session: Session,
    robot_id: String,
    owns_session: bool,
    dynamic_pub: Publisher<'static>,
    remove_pub: Publisher<'static>,
    dynamic_scratch: AsyncMutex<Vec<u8>>,
    static_entries: StaticEdgesMap,
    manifest_entries: ManifestEntriesMap,
    mirrored_static_updates: Arc<AtomicU64>,
    shutdown_tx: Option<watch::Sender<bool>>,
    authority_task: Option<JoinHandle<()>>,
}

impl fmt::Debug for ZenohTfPublisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZenohTfPublisher")
            .field("robot_id", &self.robot_id)
            .field("zid", &self.session.zid())
            .field(
                "mirrored_static_updates",
                &self.mirrored_static_updates.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl ZenohTfPublisher {
    /// Starts a builder for configuring [`ZenohTfPublisher`].
    pub fn builder(config: ZenohTfConfig) -> ZenohTfPublisherBuilder {
        ZenohTfPublisherBuilder::new(config)
    }

    /// Creates a [`ZenohTfPublisher`] in default connector peer mode.
    pub async fn new(config: ZenohTfConfig) -> Result<Self, ZenohTfError> {
        Self::builder(config).build().await
    }

    /// Creates a [`ZenohTfPublisher`] with `accept_remote_static_updates = true` (persistent
    /// static-TF authority mode).
    pub async fn with_static_authority(config: ZenohTfConfig) -> Result<Self, ZenohTfError> {
        Self::builder(config)
            .accept_remote_static_updates(true)
            .build()
            .await
    }

    /// Creates a [`ZenohTfPublisher`] over an existing caller-managed Zenoh [`Session`].
    pub async fn from_session(
        session: Session,
        robot_id: impl Into<String>,
        accept_remote_static_updates: bool,
    ) -> Result<Self, ZenohTfError> {
        let robot_id = robot_id.into();
        validate_robot_id(&robot_id)?;
        Self::init_with_session(session, robot_id, accept_remote_static_updates, false).await
    }

    async fn init_with_session(
        session: Session,
        robot_id: String,
        accept_remote_static_updates: bool,
        owns_session: bool,
    ) -> Result<Self, ZenohTfError> {
        let dynamic_ke = owned_ke(dynamic_key_expr(&robot_id))?;
        let remove_ke = owned_ke(remove_key_expr(&robot_id))?;

        let dynamic_pub = session
            .declare_publisher(dynamic_ke)
            .congestion_control(CongestionControl::Drop)
            .await?;
        let remove_pub = session
            .declare_publisher(remove_ke)
            .congestion_control(CongestionControl::Block)
            .await?;

        let static_entries = Arc::new(AsyncMutex::new(HashMap::new()));
        let manifest_entries = Arc::new(AsyncMutex::new(HashMap::new()));
        let mirrored_static_updates = Arc::new(AtomicU64::new(0));

        let (shutdown_tx, authority_task) = if accept_remote_static_updates {
            let static_sub = declare_history_advanced_subscriber(
                &session,
                static_wildcard_key_expr(&robot_id),
                Locality::Remote,
            )
            .await?;
            let manifest_sub = declare_history_advanced_subscriber(
                &session,
                manifest_wildcard_key_expr(&robot_id),
                Locality::Remote,
            )
            .await?;
            let remove_sub = session
                .declare_subscriber(owned_ke(remove_key_expr(&robot_id))?)
                .allowed_origin(Locality::Remote)
                .await?;

            let (tx, rx) = watch::channel(false);
            let task = tokio::spawn(run_static_authority_loop(
                session.clone(),
                robot_id.clone(),
                static_entries.clone(),
                manifest_entries.clone(),
                mirrored_static_updates.clone(),
                static_sub,
                manifest_sub,
                remove_sub,
                rx,
            ));
            (Some(tx), Some(task))
        } else {
            (None, None)
        };

        Ok(Self {
            session,
            robot_id,
            owns_session,
            dynamic_pub,
            remove_pub,
            dynamic_scratch: AsyncMutex::new(vec![0u8; encoded_size(PacketKind::DynamicBatch, 32)]),
            static_entries,
            manifest_entries,
            mirrored_static_updates,
            shutdown_tx,
            authority_task,
        })
    }

    /// Returns the robot namespace ID configured for this publisher.
    pub fn robot_id(&self) -> &str {
        &self.robot_id
    }

    /// Returns a reference to the underlying Zenoh [`Session`].
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Number of remote static updates adopted by this publisher when running as a static-TF
    /// authority.
    pub fn mirrored_static_updates(&self) -> u64 {
        self.mirrored_static_updates.load(Ordering::Acquire)
    }

    /// Number of static edge caches currently hosted by this publisher.
    pub async fn cached_static_edge_count(&self) -> usize {
        let slots: Vec<StaticEdgeSlot> =
            self.static_entries.lock().await.values().cloned().collect();
        let mut count = 0usize;
        for slot in slots {
            if slot.lock().await.is_some() {
                count += 1;
            }
        }
        count
    }

    /// Returns the currently cached static pose `T_parent_child` hosted by this publisher,
    /// automatically inverting if the edge is cached in reverse direction.
    pub async fn cached_static_pose(
        &self,
        parent: impl IntoFrameKey,
        child: impl IntoFrameKey,
    ) -> Option<Pose3> {
        let parent_key = parent.into_frame_key();
        let child_key = child.into_frame_key();
        let key = canonical_edge_key(parent_key.0, child_key.0);
        let slot = self.static_entries.lock().await.get(&key).cloned()?;
        let guard = slot.lock().await;
        let entry = guard.as_ref()?;
        if entry.directed_key == (parent_key.0, child_key.0) {
            Some(entry.pose)
        } else {
            Some(entry.pose.inverse())
        }
    }

    /// Waits up to `timeout` until this session observes at least one connected peer or router.
    pub async fn wait_for_peers(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let has_peer = self.session.info().peers_zid().await.next().is_some()
                || self.session.info().routers_zid().await.next().is_some();
            if has_peer {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Publishes a batch of dynamic transforms on `dora/tf/{robot_id}/dynamic`.
    pub async fn publish_dynamic(&self, samples: &[TfWireSample]) -> Result<(), ZenohTfError> {
        for sample in samples {
            Pose3::new(sample.pose.translation, sample.pose.rotation)?;
            if sample.parent_key == sample.child_key {
                return Err(ZenohTfError::Wire(WireError::Tree(
                    PoseTreeError::CycleDetected,
                )));
            }
        }
        let required = encoded_size(PacketKind::DynamicBatch, samples.len());
        let payload_vec = {
            let mut scratch = self.dynamic_scratch.lock().await;
            if scratch.len() < required {
                scratch.resize(required, 0);
            }
            let written = encode_dynamic_batch(samples, &mut scratch[..required])?;
            scratch[..written].to_vec()
        };
        self.dynamic_pub.put(payload_vec).await?;
        Ok(())
    }

    /// Publishes (or hot-reloads) a static transform on
    /// `dora/tf/{robot_id}/static/{parent_key:016x}/{child_key:016x}` via a per-edge
    /// `AdvancedPublisher` (`history = 1`).
    pub async fn publish_static(
        &self,
        parent: impl IntoFrameKey,
        child: impl IntoFrameKey,
        pose: Pose3,
    ) -> Result<(), ZenohTfError> {
        let pose = Pose3::new(pose.translation, pose.rotation)?;
        let parent_key = parent.into_frame_key();
        let child_key = child.into_frame_key();
        if parent_key == child_key {
            return Err(ZenohTfError::Wire(WireError::Tree(
                PoseTreeError::CycleDetected,
            )));
        }

        publish_static_serialized(
            &self.session,
            &self.robot_id,
            &self.static_entries,
            parent_key,
            child_key,
            pose,
            PublishOrigin::Direct,
        )
        .await?;
        Ok(())
    }

    /// Publishes a frame manifest entry on `dora/tf/{robot_id}/manifest/{key:016x}` via a
    /// per-frame `AdvancedPublisher` (`history = 1`).
    pub async fn publish_manifest(
        &self,
        key: impl IntoFrameKey,
        name: &str,
    ) -> Result<(), ZenohTfError> {
        let key = key.into_frame_key();
        let entry = TfFrameEntry::from_key_and_name(key, name)?;

        publish_manifest_serialized(
            &self.session,
            &self.robot_id,
            &self.manifest_entries,
            key,
            name,
            entry,
            PublishOrigin::Direct,
        )
        .await?;
        Ok(())
    }

    /// Publishes manifest entries for every named frame currently registered in `tree`, returning
    /// the number of frames published.
    pub async fn publish_manifest_from_tree(&self, tree: &PoseTree) -> Result<usize, ZenohTfError> {
        let mut pairs = Vec::new();
        tree.for_each_frame(|_, key, maybe_name| {
            if let Some(name) = maybe_name {
                pairs.push((key, name.to_string()));
            }
        });
        let count = pairs.len();
        for (key, name) in pairs {
            self.publish_manifest(key, &name).await?;
        }
        Ok(count)
    }

    /// Publishes an edge removal packet on `dora/tf/{robot_id}/remove` and evicts any matching
    /// cached static edge publisher on this node so late joiners do not resurrect the edge.
    pub async fn publish_remove(
        &self,
        parent: impl IntoFrameKey,
        child: impl IntoFrameKey,
    ) -> Result<(), ZenohTfError> {
        let parent_key = parent.into_frame_key();
        let child_key = child.into_frame_key();
        let removal = TfRemoveEdge::new(parent_key, child_key);
        let mut buf = [0u8; SINGLE_REMOVE_PACKET_BYTES];
        let written = encode_remove_batch(&[removal], &mut buf)?;
        debug_assert_eq!(written, SINGLE_REMOVE_PACKET_BYTES);

        let slot = get_or_create_static_slot(&self.static_entries, parent_key, child_key).await;
        let mut guard = slot.lock().await;
        *guard = None;
        self.remove_pub.put(&buf[..written]).await?;
        Ok(())
    }

    /// Gracefully shuts down any authority mirroring task and closes the owned Zenoh session.
    pub async fn close(mut self) -> Result<(), ZenohTfError> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = self.authority_task.take() {
            let _ = task.await;
        }
        self.static_entries.lock().await.clear();
        self.manifest_entries.lock().await.clear();
        if self.owns_session {
            self.session.close().await?;
        }
        Ok(())
    }
}

impl Drop for ZenohTfPublisher {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = self.authority_task.take() {
            task.abort();
        }
    }
}

async fn handle_remote_manifest_sample(
    session: &Session,
    robot_id: &str,
    manifest_entries: &ManifestEntriesMap,
    sample: Sample,
) {
    if sample.kind() != SampleKind::Put || is_authority_mirror_sample(&sample) {
        return;
    }
    let raw = sample.payload().to_bytes();
    let Ok(entries) = decode_manifest(&raw) else {
        return;
    };
    for entry in entries.iter() {
        let Ok(name) = entry.name_str() else {
            continue;
        };
        let key = FrameKey(entry.key);
        if FrameKey::from_name(name) != key || name.is_empty() || name.as_bytes().contains(&0) {
            continue;
        }
        let _ = publish_manifest_serialized(
            session,
            robot_id,
            manifest_entries,
            key,
            name,
            entry,
            PublishOrigin::AuthorityMirror,
        )
        .await;
    }
}

async fn handle_remote_static_sample(
    session: &Session,
    robot_id: &str,
    static_entries: &StaticEdgesMap,
    mirrored_static_updates: &AtomicU64,
    sample: Sample,
) {
    if sample.kind() != SampleKind::Put || is_authority_mirror_sample(&sample) {
        return;
    }
    let raw = sample.payload().to_bytes();
    let Ok(samples) = decode_static_batch(&raw) else {
        return;
    };
    for s in samples.iter() {
        if s.parent_key == s.child_key {
            continue;
        }
        let Ok(pose) = Pose3::new(s.pose.translation, s.pose.rotation) else {
            continue;
        };
        let parent_key = FrameKey(s.parent_key);
        let child_key = FrameKey(s.child_key);
        if let Ok(true) = publish_static_serialized(
            session,
            robot_id,
            static_entries,
            parent_key,
            child_key,
            pose,
            PublishOrigin::AuthorityMirror,
        )
        .await
        {
            mirrored_static_updates.fetch_add(1, Ordering::Release);
        }
    }
}

async fn handle_remote_remove_sample(static_entries: &StaticEdgesMap, sample: Sample) {
    if sample.kind() != SampleKind::Put {
        return;
    }
    let raw = sample.payload().to_bytes();
    let Ok(removals) = decode_remove_batch(&raw) else {
        return;
    };
    for rem in removals.iter() {
        let key = canonical_edge_key(rem.parent_key, rem.child_key);
        let slot = {
            let map = static_entries.lock().await;
            map.get(&key).cloned()
        };
        if let Some(slot) = slot {
            *slot.lock().await = None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_static_authority_loop(
    session: Session,
    robot_id: String,
    static_entries: StaticEdgesMap,
    manifest_entries: ManifestEntriesMap,
    mirrored_static_updates: Arc<AtomicU64>,
    static_sub: AdvancedSubscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    manifest_sub: AdvancedSubscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    remove_sub: Subscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            res = manifest_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                handle_remote_manifest_sample(&session, &robot_id, &manifest_entries, sample).await;
            }
            res = static_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                handle_remote_static_sample(
                    &session,
                    &robot_id,
                    &static_entries,
                    &mirrored_static_updates,
                    sample,
                )
                .await;
            }
            res = remove_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                handle_remote_remove_sample(&static_entries, sample).await;
            }
        }
    }
}

/// Builder for [`ZenohTfSubscriber`].
pub struct ZenohTfSubscriberBuilder {
    config: ZenohTfConfig,
    tree: Arc<PoseTree>,
    mode: ZenohTfMode,
    listen: bool,
    extra_listen_endpoints: Vec<String>,
    origin: Locality,
}

impl ZenohTfSubscriberBuilder {
    /// Creates a new builder for `config` writing received `DPT1` updates into `tree`.
    pub fn new(config: ZenohTfConfig, tree: Arc<PoseTree>) -> Self {
        Self {
            config,
            tree,
            mode: ZenohTfMode::Peer,
            listen: false,
            extra_listen_endpoints: Vec::new(),
            origin: Locality::Any,
        }
    }

    /// Sets the Zenoh session mode (`Peer`, `Client`, or `Router`).
    pub fn mode(mut self, mode: ZenohTfMode) -> Self {
        self.mode = mode;
        self
    }

    /// When `true`, binds `config.endpoints` as listener endpoints instead of connect endpoints.
    pub fn listen(mut self, listen: bool) -> Self {
        self.listen = listen;
        self
    }

    /// Adds explicit listener endpoints while keeping `config.endpoints` as connect endpoints.
    pub fn listen_endpoints(mut self, endpoints: impl IntoIterator<Item = String>) -> Self {
        self.extra_listen_endpoints.extend(endpoints);
        self
    }

    /// Restricts accepted Zenoh publications/queries by sample [`Locality`].
    pub fn allowed_origin(mut self, origin: Locality) -> Self {
        self.origin = origin;
        self
    }

    /// Opens the Zenoh session, fetches cached static/manifest entries, and spawns the
    /// background subscriber loop.
    pub async fn build(self) -> Result<ZenohTfSubscriber, ZenohTfError> {
        let session = open_configured_session(
            &self.config,
            self.mode,
            self.listen,
            &self.extra_listen_endpoints,
        )
        .await?;
        ZenohTfSubscriber::init_with_session(
            session,
            self.config.robot_id,
            self.tree,
            self.origin,
            true,
        )
        .await
    }
}

/// Asynchronous Zenoh `1.x` TF subscriber applying incoming `dynamic`, `static/**`, `manifest/**`,
/// and `remove` `DPT1` packets into a shared [`PoseTree`].
pub struct ZenohTfSubscriber {
    session: Session,
    robot_id: String,
    tree: Arc<PoseTree>,
    owns_session: bool,
    applied_packets: Arc<AtomicU64>,
    error_count: Arc<AtomicU64>,
    shutdown_tx: Option<watch::Sender<bool>>,
    task: Option<JoinHandle<()>>,
}

impl fmt::Debug for ZenohTfSubscriber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZenohTfSubscriber")
            .field("robot_id", &self.robot_id)
            .field("zid", &self.session.zid())
            .field("applied_packets", &self.applied_packets())
            .field("error_count", &self.error_count())
            .finish()
    }
}

impl ZenohTfSubscriber {
    /// Starts a builder for configuring [`ZenohTfSubscriber`].
    pub fn builder(config: ZenohTfConfig, tree: Arc<PoseTree>) -> ZenohTfSubscriberBuilder {
        ZenohTfSubscriberBuilder::new(config, tree)
    }

    /// Opens a Zenoh session, retrieves cached static/manifest state for late joiners via
    /// `AdvancedSubscriber`, and spawns a background task applying all incoming `DPT1` updates
    /// to `tree`.
    pub async fn new(config: ZenohTfConfig, tree: Arc<PoseTree>) -> Result<Self, ZenohTfError> {
        Self::builder(config, tree).build().await
    }

    /// Attaches a [`ZenohTfSubscriber`] to an existing caller-managed Zenoh [`Session`].
    pub async fn from_session(
        session: Session,
        robot_id: impl Into<String>,
        tree: Arc<PoseTree>,
    ) -> Result<Self, ZenohTfError> {
        Self::from_session_with_origin(session, robot_id, tree, Locality::Any).await
    }

    /// Attaches a [`ZenohTfSubscriber`] to an existing caller-managed Zenoh [`Session`] with an
    /// explicit [`Locality`] filter (`Locality::Remote` avoids re-applying local publications).
    pub async fn from_session_with_origin(
        session: Session,
        robot_id: impl Into<String>,
        tree: Arc<PoseTree>,
        origin: Locality,
    ) -> Result<Self, ZenohTfError> {
        let robot_id = robot_id.into();
        validate_robot_id(&robot_id)?;
        Self::init_with_session(session, robot_id, tree, origin, false).await
    }

    async fn init_with_session(
        session: Session,
        robot_id: String,
        tree: Arc<PoseTree>,
        origin: Locality,
        owns_session: bool,
    ) -> Result<Self, ZenohTfError> {
        let manifest_sub = declare_history_advanced_subscriber(
            &session,
            manifest_wildcard_key_expr(&robot_id),
            origin,
        )
        .await?;
        let static_sub = declare_history_advanced_subscriber(
            &session,
            static_wildcard_key_expr(&robot_id),
            origin,
        )
        .await?;
        let dynamic_sub = session
            .declare_subscriber(owned_ke(dynamic_key_expr(&robot_id))?)
            .allowed_origin(origin)
            .await?;
        let remove_sub = session
            .declare_subscriber(owned_ke(remove_key_expr(&robot_id))?)
            .allowed_origin(origin)
            .await?;

        let applied_packets = Arc::new(AtomicU64::new(0));
        let error_count = Arc::new(AtomicU64::new(0));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let task = tokio::spawn(run_subscriber_loop(
            tree.clone(),
            applied_packets.clone(),
            error_count.clone(),
            manifest_sub,
            static_sub,
            dynamic_sub,
            remove_sub,
            shutdown_rx,
        ));

        Ok(Self {
            session,
            robot_id,
            tree,
            owns_session,
            applied_packets,
            error_count,
            shutdown_tx: Some(shutdown_tx),
            task: Some(task),
        })
    }

    /// Returns the shared [`PoseTree`] updated by this subscriber.
    pub fn tree(&self) -> &Arc<PoseTree> {
        &self.tree
    }

    /// Returns the robot namespace ID configured for this subscriber.
    pub fn robot_id(&self) -> &str {
        &self.robot_id
    }

    /// Returns a reference to the underlying Zenoh [`Session`].
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Total number of `DPT1` packets successfully applied to [`Self::tree`].
    pub fn applied_packets(&self) -> u64 {
        self.applied_packets.load(Ordering::Acquire)
    }

    /// Total number of received packets rejected by `apply_wire_bytes`.
    pub fn error_count(&self) -> u64 {
        self.error_count.load(Ordering::Acquire)
    }

    /// Stops the subscriber background task and closes the owned Zenoh session.
    pub async fn close(mut self) -> Result<(), ZenohTfError> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        if self.owns_session {
            self.session.close().await?;
        }
        Ok(())
    }
}

impl Drop for ZenohTfSubscriber {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_subscriber_loop(
    tree: Arc<PoseTree>,
    applied_packets: Arc<AtomicU64>,
    error_count: Arc<AtomicU64>,
    manifest_sub: AdvancedSubscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    static_sub: AdvancedSubscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    dynamic_sub: Subscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    remove_sub: Subscriber<zenoh::handlers::FifoChannelHandler<Sample>>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let apply_sample = |sample: Sample| {
        if sample.kind() != SampleKind::Put {
            return;
        }
        let raw = sample.payload().to_bytes();
        match apply_wire_bytes(&tree, &raw) {
            Ok(_) => {
                applied_packets.fetch_add(1, Ordering::Release);
            }
            Err(_) => {
                error_count.fetch_add(1, Ordering::Release);
            }
        }
    };

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        tokio::select! {
            res = shutdown_rx.changed() => {
                if res.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            res = manifest_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                apply_sample(sample);
            }
            res = static_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                apply_sample(sample);
            }
            res = remove_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                apply_sample(sample);
            }
            res = dynamic_sub.recv_async() => {
                let Ok(sample) = res else { break; };
                apply_sample(sample);
            }
        }
    }
}
