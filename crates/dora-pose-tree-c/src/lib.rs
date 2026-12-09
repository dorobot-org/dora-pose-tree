//! C11 ABI bindings for [`dora_pose_tree`] and [`dora_pose_tree_wire`].
//!
//! Every `extern "C"` entry point validates pointers, UTF-8 C strings, non-zero array counts,
//! and output buffer sizes, maps Rust errors to explicit [`DptStatus`] codes, and wraps its
//! body in [`std::panic::catch_unwind`] so Rust never unwinds across the FFI boundary.

use std::ffi::{c_char, CStr};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::slice;

use dora_pose_tree::{
    load_dora_nav_robot_yaml_file, load_frames_yaml_file, FrameId, FrameKey, LoaderError, Pose3,
    PoseTree, PoseTreeConfig, PoseTreeError, QueryMode, QueryOptions, MAX_FRAME_NAME_LEN,
};
use dora_pose_tree_wire::{
    apply_wire_bytes, PacketKind, TfFrameEntry, TfPacketHeader, TfRemoveEdge, TfWireSample,
    WireError,
};

/// Sentinel passed as `max_extrapolation_ns` to use the tree's configured default tolerance.
pub const DPT_DEFAULT_EXTRAPOLATION: i64 = -1;

/// Status code returned by all `dora-pose-tree-c` functions.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DptStatus(pub i32);

/// Operation completed successfully.
pub const DPT_OK: i32 = 0;
/// Required pointer argument (or non-zero-count array element) was `NULL`.
pub const DPT_ERR_NULL_POINTER: i32 = 1;
/// Input C string contained invalid UTF-8 bytes.
pub const DPT_ERR_INVALID_UTF8: i32 = 2;
/// Argument value or configuration parameter was out of valid bounds.
pub const DPT_ERR_INVALID_ARGUMENT: i32 = 3;
/// Caller-supplied output buffer was smaller than the required byte capacity.
pub const DPT_ERR_BUFFER_TOO_SMALL: i32 = 4;
/// Internal Rust panic was caught at the FFI boundary.
pub const DPT_ERR_PANIC: i32 = 5;

/// Referenced frame name or ID is not registered in the tree.
pub const DPT_ERR_UNKNOWN_FRAME: i32 = 10;
/// No path connects the target and source frames at the requested version.
pub const DPT_ERR_DISCONNECTED_FRAMES: i32 = 11;
/// Adding the requested edge would introduce a cycle into the forest.
pub const DPT_ERR_CYCLE_DETECTED: i32 = 12;
/// Pose contains non-finite values or a degenerate/near-zero quaternion.
pub const DPT_ERR_INVALID_POSE: i32 = 13;
/// Frame name is empty, exceeds `64` bytes, or contains invalid characters.
pub const DPT_ERR_INVALID_FRAME_NAME: i32 = 14;
/// Two distinct frame names produced the same 64-bit `FrameKey` hash.
pub const DPT_ERR_KEY_COLLISION: i32 = 15;
/// Attempted to write a dynamic sample to a static edge or vice versa.
pub const DPT_ERR_EDGE_KIND_MISMATCH: i32 = 16;
/// Query timestamp precedes the oldest buffered sample beyond allowed extrapolation.
pub const DPT_ERR_EXTRAPOLATION_PAST: i32 = 17;
/// Query timestamp follows the newest buffered sample beyond allowed extrapolation.
pub const DPT_ERR_EXTRAPOLATION_FUTURE: i32 = 18;
/// Edge exists but holds no samples at the queried version.
pub const DPT_ERR_EMPTY_EDGE: i32 = 19;
/// Sample timestamp predates the oldest entry in a full dynamic ring buffer.
pub const DPT_ERR_TIMESTAMP_TOO_OLD: i32 = 20;
/// Preallocated arena capacity for frames, edges, or samples has been exhausted.
pub const DPT_ERR_CAPACITY_EXCEEDED: i32 = 21;
/// Transform path between target and source frames exceeds `MAX_CHAIN_DEPTH`.
pub const DPT_ERR_CHAIN_TOO_DEEP: i32 = 22;

/// Wire record count exceeds `u32::MAX` or byte size overflows `usize`.
pub const DPT_ERR_WIRE_COUNT_OVERFLOW: i32 = 30;
/// Wire packet ended before the declared header or payload byte length.
pub const DPT_ERR_WIRE_TRUNCATED_PACKET: i32 = 31;
/// Wire buffer contained unexpected trailing bytes beyond the declared packet length.
pub const DPT_ERR_WIRE_TRAILING_BYTES: i32 = 32;
/// Wire packet header magic bytes did not equal `DPT1`.
pub const DPT_ERR_WIRE_INVALID_MAGIC: i32 = 33;
/// Wire packet protocol version is not supported.
pub const DPT_ERR_WIRE_UNSUPPORTED_VERSION: i32 = 34;
/// Wire packet header kind discriminant is unrecognized.
pub const DPT_ERR_WIRE_UNKNOWN_PACKET_KIND: i32 = 35;
/// Wire packet kind did not match the requested decoder.
pub const DPT_ERR_WIRE_UNEXPECTED_PACKET_KIND: i32 = 36;
/// Wire manifest entry `name_len` exceeds `64` bytes.
pub const DPT_ERR_WIRE_INVALID_NAME_LENGTH: i32 = 37;

/// Filesystem I/O error while reading a YAML file.
pub const DPT_ERR_IO: i32 = 40;
/// YAML syntax or schema deserialization failure.
pub const DPT_ERR_YAML: i32 = 41;
/// YAML static transform entry specified more than one rotation representation.
pub const DPT_ERR_AMBIGUOUS_ROTATION: i32 = 42;
/// `dora-nav` `robot.yaml` defined both `sensors.lidar.imu_in_lidar` and `sensors.imu`.
pub const DPT_ERR_IMU_SOURCE_CONFLICT: i32 = 43;

/// cbindgen:ignore
impl DptStatus {
    pub const DPT_OK: Self = Self(DPT_OK);
    pub const DPT_ERR_NULL_POINTER: Self = Self(DPT_ERR_NULL_POINTER);
    pub const DPT_ERR_INVALID_UTF8: Self = Self(DPT_ERR_INVALID_UTF8);
    pub const DPT_ERR_INVALID_ARGUMENT: Self = Self(DPT_ERR_INVALID_ARGUMENT);
    pub const DPT_ERR_BUFFER_TOO_SMALL: Self = Self(DPT_ERR_BUFFER_TOO_SMALL);
    pub const DPT_ERR_PANIC: Self = Self(DPT_ERR_PANIC);
    pub const DPT_ERR_UNKNOWN_FRAME: Self = Self(DPT_ERR_UNKNOWN_FRAME);
    pub const DPT_ERR_DISCONNECTED_FRAMES: Self = Self(DPT_ERR_DISCONNECTED_FRAMES);
    pub const DPT_ERR_CYCLE_DETECTED: Self = Self(DPT_ERR_CYCLE_DETECTED);
    pub const DPT_ERR_INVALID_POSE: Self = Self(DPT_ERR_INVALID_POSE);
    pub const DPT_ERR_INVALID_FRAME_NAME: Self = Self(DPT_ERR_INVALID_FRAME_NAME);
    pub const DPT_ERR_KEY_COLLISION: Self = Self(DPT_ERR_KEY_COLLISION);
    pub const DPT_ERR_EDGE_KIND_MISMATCH: Self = Self(DPT_ERR_EDGE_KIND_MISMATCH);
    pub const DPT_ERR_EXTRAPOLATION_PAST: Self = Self(DPT_ERR_EXTRAPOLATION_PAST);
    pub const DPT_ERR_EXTRAPOLATION_FUTURE: Self = Self(DPT_ERR_EXTRAPOLATION_FUTURE);
    pub const DPT_ERR_EMPTY_EDGE: Self = Self(DPT_ERR_EMPTY_EDGE);
    pub const DPT_ERR_TIMESTAMP_TOO_OLD: Self = Self(DPT_ERR_TIMESTAMP_TOO_OLD);
    pub const DPT_ERR_CAPACITY_EXCEEDED: Self = Self(DPT_ERR_CAPACITY_EXCEEDED);
    pub const DPT_ERR_CHAIN_TOO_DEEP: Self = Self(DPT_ERR_CHAIN_TOO_DEEP);
    pub const DPT_ERR_WIRE_COUNT_OVERFLOW: Self = Self(DPT_ERR_WIRE_COUNT_OVERFLOW);
    pub const DPT_ERR_WIRE_TRUNCATED_PACKET: Self = Self(DPT_ERR_WIRE_TRUNCATED_PACKET);
    pub const DPT_ERR_WIRE_TRAILING_BYTES: Self = Self(DPT_ERR_WIRE_TRAILING_BYTES);
    pub const DPT_ERR_WIRE_INVALID_MAGIC: Self = Self(DPT_ERR_WIRE_INVALID_MAGIC);
    pub const DPT_ERR_WIRE_UNSUPPORTED_VERSION: Self = Self(DPT_ERR_WIRE_UNSUPPORTED_VERSION);
    pub const DPT_ERR_WIRE_UNKNOWN_PACKET_KIND: Self = Self(DPT_ERR_WIRE_UNKNOWN_PACKET_KIND);
    pub const DPT_ERR_WIRE_UNEXPECTED_PACKET_KIND: Self = Self(DPT_ERR_WIRE_UNEXPECTED_PACKET_KIND);
    pub const DPT_ERR_WIRE_INVALID_NAME_LENGTH: Self = Self(DPT_ERR_WIRE_INVALID_NAME_LENGTH);
    pub const DPT_ERR_IO: Self = Self(DPT_ERR_IO);
    pub const DPT_ERR_YAML: Self = Self(DPT_ERR_YAML);
    pub const DPT_ERR_AMBIGUOUS_ROTATION: Self = Self(DPT_ERR_AMBIGUOUS_ROTATION);
    pub const DPT_ERR_IMU_SOURCE_CONFLICT: Self = Self(DPT_ERR_IMU_SOURCE_CONFLICT);
}

/// Temporal sampling policy applied when querying dynamic edges.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DptQueryMode(pub u32);

/// Linearly interpolate translation and SLERP rotation between bracketing samples.
pub const DPT_QUERY_INTERPOLATE: u32 = 0;
/// Pick the sample whose timestamp is closest to `stamp_ns`.
pub const DPT_QUERY_NEAREST: u32 = 1;
/// Pick the newest sample with timestamp `<= stamp_ns`.
pub const DPT_QUERY_PREVIOUS: u32 = 2;
/// Pick the newest available sample regardless of `stamp_ns`.
pub const DPT_QUERY_LATEST: u32 = 3;

/// cbindgen:ignore
impl DptQueryMode {
    pub const DPT_QUERY_INTERPOLATE: Self = Self(DPT_QUERY_INTERPOLATE);
    pub const DPT_QUERY_NEAREST: Self = Self(DPT_QUERY_NEAREST);
    pub const DPT_QUERY_PREVIOUS: Self = Self(DPT_QUERY_PREVIOUS);
    pub const DPT_QUERY_LATEST: Self = Self(DPT_QUERY_LATEST);
}

/// `DPT1` binary wire packet kind.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DptPacketKind(pub u32);

/// Dynamic transform batch (`TfWireSample` records).
pub const DPT_PACKET_DYNAMIC_BATCH: u32 = 1;
/// Static transform batch (`TfWireSample` records).
pub const DPT_PACKET_STATIC_BATCH: u32 = 2;
/// Frame key-to-name manifest (`TfFrameEntry` records).
pub const DPT_PACKET_FRAME_MANIFEST: u32 = 3;
/// Edge removal batch (`TfRemoveEdge` records).
pub const DPT_PACKET_REMOVE_EDGE_BATCH: u32 = 4;

/// cbindgen:ignore
impl DptPacketKind {
    pub const DPT_PACKET_DYNAMIC_BATCH: Self = Self(DPT_PACKET_DYNAMIC_BATCH);
    pub const DPT_PACKET_STATIC_BATCH: Self = Self(DPT_PACKET_STATIC_BATCH);
    pub const DPT_PACKET_FRAME_MANIFEST: Self = Self(DPT_PACKET_FRAME_MANIFEST);
    pub const DPT_PACKET_REMOVE_EDGE_BATCH: Self = Self(DPT_PACKET_REMOVE_EDGE_BATCH);
}

/// Preallocation configuration for a [`DptTree`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DptConfig {
    /// Maximum number of registered frames.
    pub max_frames: usize,
    /// Maximum number of active or retained tombstoned static edges.
    pub max_static_edges: usize,
    /// Number of versioned historical poses retained per static edge.
    pub max_static_history: usize,
    /// Maximum number of active or retained tombstoned dynamic edges.
    pub max_dynamic_edges: usize,
    /// Ring buffer sample capacity per dynamic edge.
    pub max_samples_per_edge: usize,
    /// Default temporal extrapolation tolerance in nanoseconds (`0` fails closed).
    pub default_max_extrapolation_ns: i64,
}

/// Rigid-body SE(3) transform with `[x, y, z]` meters and `[x, y, z, w]` unit quaternion.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DptPose3 {
    /// Translation `[x, y, z]` in meters.
    pub translation: [f64; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub rotation: [f64; 4],
}

/// C representation of a `DPT1` dynamic or static transform record (80 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DptWireSample {
    /// 64-bit FNV-1a key of the parent frame.
    pub parent_key: u64,
    /// 64-bit FNV-1a key of the child frame.
    pub child_key: u64,
    /// Nanosecond timestamp (`0` for static transforms).
    pub stamp_ns: i64,
    /// Transform `T_parent_child`.
    pub pose: DptPose3,
}

/// C representation of a `DPT1` edge-removal record (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DptRemoveEdge {
    /// 64-bit FNV-1a key of the first endpoint frame.
    pub parent_key: u64,
    /// 64-bit FNV-1a key of the second endpoint frame.
    pub child_key: u64,
}

/// Opaque handle to a thread-safe, preallocated `PoseTree`.
pub struct DptTree {
    inner: PoseTree,
}

const _: () = assert!(size_of::<DptPose3>() == size_of::<Pose3>());
const _: () = assert!(size_of::<DptWireSample>() == TfWireSample::SIZE);
const _: () = assert!(size_of::<DptRemoveEdge>() == TfRemoveEdge::SIZE);

impl From<Pose3> for DptPose3 {
    #[inline]
    fn from(pose: Pose3) -> Self {
        Self {
            translation: pose.translation,
            rotation: pose.rotation,
        }
    }
}

impl From<DptPose3> for Pose3 {
    #[inline]
    fn from(pose: DptPose3) -> Self {
        Self {
            translation: pose.translation,
            rotation: pose.rotation,
        }
    }
}

fn parse_query_mode(mode: DptQueryMode) -> Result<QueryMode, DptStatus> {
    match mode.0 {
        DPT_QUERY_INTERPOLATE => Ok(QueryMode::Interpolate),
        DPT_QUERY_NEAREST => Ok(QueryMode::Nearest),
        DPT_QUERY_PREVIOUS => Ok(QueryMode::Previous),
        DPT_QUERY_LATEST => Ok(QueryMode::Latest),
        _ => Err(DptStatus::DPT_ERR_INVALID_ARGUMENT),
    }
}

fn parse_packet_kind(kind: DptPacketKind) -> Result<PacketKind, DptStatus> {
    match kind.0 {
        DPT_PACKET_DYNAMIC_BATCH => Ok(PacketKind::DynamicBatch),
        DPT_PACKET_STATIC_BATCH => Ok(PacketKind::StaticBatch),
        DPT_PACKET_FRAME_MANIFEST => Ok(PacketKind::FrameManifest),
        DPT_PACKET_REMOVE_EDGE_BATCH => Ok(PacketKind::RemoveEdgeBatch),
        _ => Err(DptStatus::DPT_ERR_INVALID_ARGUMENT),
    }
}

#[inline]
fn ffi_try<F: FnOnce() -> Result<(), DptStatus>>(f: F) -> DptStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => DptStatus::DPT_OK,
        Ok(Err(status)) => status,
        Err(_) => DptStatus::DPT_ERR_PANIC,
    }
}

#[inline]
fn map_pose_tree_err(err: PoseTreeError) -> DptStatus {
    match err {
        PoseTreeError::UnknownFrame => DptStatus::DPT_ERR_UNKNOWN_FRAME,
        PoseTreeError::DisconnectedFrames => DptStatus::DPT_ERR_DISCONNECTED_FRAMES,
        PoseTreeError::CycleDetected => DptStatus::DPT_ERR_CYCLE_DETECTED,
        PoseTreeError::InvalidPose => DptStatus::DPT_ERR_INVALID_POSE,
        PoseTreeError::InvalidFrameName => DptStatus::DPT_ERR_INVALID_FRAME_NAME,
        PoseTreeError::KeyCollision => DptStatus::DPT_ERR_KEY_COLLISION,
        PoseTreeError::EdgeKindMismatch => DptStatus::DPT_ERR_EDGE_KIND_MISMATCH,
        PoseTreeError::ExtrapolationPast { .. } => DptStatus::DPT_ERR_EXTRAPOLATION_PAST,
        PoseTreeError::ExtrapolationFuture { .. } => DptStatus::DPT_ERR_EXTRAPOLATION_FUTURE,
        PoseTreeError::EmptyEdge => DptStatus::DPT_ERR_EMPTY_EDGE,
        PoseTreeError::TimestampTooOld => DptStatus::DPT_ERR_TIMESTAMP_TOO_OLD,
        PoseTreeError::CapacityExceeded => DptStatus::DPT_ERR_CAPACITY_EXCEEDED,
        PoseTreeError::ChainTooDeep => DptStatus::DPT_ERR_CHAIN_TOO_DEEP,
    }
}

#[inline]
fn map_wire_err(err: WireError) -> DptStatus {
    match err {
        WireError::BufferTooSmall { .. } => DptStatus::DPT_ERR_BUFFER_TOO_SMALL,
        WireError::CountOverflow { .. } => DptStatus::DPT_ERR_WIRE_COUNT_OVERFLOW,
        WireError::TruncatedPacket { .. } => DptStatus::DPT_ERR_WIRE_TRUNCATED_PACKET,
        WireError::TrailingBytes { .. } => DptStatus::DPT_ERR_WIRE_TRAILING_BYTES,
        WireError::InvalidMagic(_) => DptStatus::DPT_ERR_WIRE_INVALID_MAGIC,
        WireError::UnsupportedVersion(_) => DptStatus::DPT_ERR_WIRE_UNSUPPORTED_VERSION,
        WireError::UnknownPacketKind(_) => DptStatus::DPT_ERR_WIRE_UNKNOWN_PACKET_KIND,
        WireError::UnexpectedPacketKind { .. } => DptStatus::DPT_ERR_WIRE_UNEXPECTED_PACKET_KIND,
        WireError::InvalidNameLength(_) => DptStatus::DPT_ERR_WIRE_INVALID_NAME_LENGTH,
        WireError::InvalidUtf8 => DptStatus::DPT_ERR_INVALID_UTF8,
        WireError::Tree(e) => map_pose_tree_err(e),
    }
}

#[inline]
fn map_loader_err(err: LoaderError) -> DptStatus {
    match err {
        LoaderError::Io(_) => DptStatus::DPT_ERR_IO,
        LoaderError::Yaml(_) => DptStatus::DPT_ERR_YAML,
        LoaderError::Tree(e) => map_pose_tree_err(e),
        LoaderError::AmbiguousRotation { .. } => DptStatus::DPT_ERR_AMBIGUOUS_ROTATION,
        LoaderError::ImuSourceConflict => DptStatus::DPT_ERR_IMU_SOURCE_CONFLICT,
    }
}

#[inline]
unsafe fn tree_ref<'a>(tree: *const DptTree) -> Result<&'a PoseTree, DptStatus> {
    if tree.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    Ok(&(*tree).inner)
}

#[inline]
unsafe fn read_c_str<'a>(ptr: *const c_char) -> Result<&'a str, DptStatus> {
    if ptr.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|_| DptStatus::DPT_ERR_INVALID_UTF8)
}

#[inline]
unsafe fn read_pose3(pose: *const DptPose3) -> Result<Pose3, DptStatus> {
    if pose.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    let raw = ptr::read_unaligned(pose);
    Pose3::new(raw.translation, raw.rotation).map_err(map_pose_tree_err)
}

#[inline]
unsafe fn read_vec3(xyz: *const f64) -> Result<[f64; 3], DptStatus> {
    if xyz.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    let v = [
        ptr::read_unaligned(xyz),
        ptr::read_unaligned(xyz.add(1)),
        ptr::read_unaligned(xyz.add(2)),
    ];
    if !v.iter().all(|x| x.is_finite()) {
        return Err(DptStatus::DPT_ERR_INVALID_POSE);
    }
    Ok(v)
}

#[inline]
fn query_options(mode: DptQueryMode, max_extrapolation_ns: i64) -> Result<QueryOptions, DptStatus> {
    let mode = parse_query_mode(mode)?;
    let max_extrap = if max_extrapolation_ns == DPT_DEFAULT_EXTRAPOLATION {
        None
    } else if max_extrapolation_ns < 0 {
        return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
    } else {
        Some(max_extrapolation_ns)
    };
    Ok(QueryOptions {
        mode,
        max_extrapolation_ns: max_extrap,
    })
}

fn validate_config(cfg: &DptConfig) -> Result<PoseTreeConfig, DptStatus> {
    if cfg.max_frames == 0 || cfg.default_max_extrapolation_ns < 0 {
        return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
    }
    if cfg.max_static_edges > 0 && cfg.max_static_history == 0 {
        return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
    }
    if cfg.max_dynamic_edges > 0 && cfg.max_samples_per_edge == 0 {
        return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
    }
    let table_cap = cfg
        .max_frames
        .checked_mul(2)
        .and_then(|v| v.max(4).checked_next_power_of_two())
        .ok_or(DptStatus::DPT_ERR_INVALID_ARGUMENT)?;
    let _ = table_cap;
    let _ = cfg
        .max_static_edges
        .checked_add(cfg.max_dynamic_edges)
        .ok_or(DptStatus::DPT_ERR_INVALID_ARGUMENT)?;
    let _ = cfg
        .max_static_edges
        .checked_mul(cfg.max_static_history)
        .ok_or(DptStatus::DPT_ERR_INVALID_ARGUMENT)?;
    let _ = cfg
        .max_dynamic_edges
        .checked_mul(cfg.max_samples_per_edge)
        .ok_or(DptStatus::DPT_ERR_INVALID_ARGUMENT)?;

    Ok(PoseTreeConfig {
        max_frames: cfg.max_frames,
        max_static_edges: cfg.max_static_edges,
        max_static_history: cfg.max_static_history,
        max_dynamic_edges: cfg.max_dynamic_edges,
        max_samples_per_edge: cfg.max_samples_per_edge,
        default_max_extrapolation_ns: cfg.default_max_extrapolation_ns,
    })
}

fn checked_wire_size(kind: PacketKind, count: usize) -> Result<usize, DptStatus> {
    let _ = u32::try_from(count).map_err(|_| DptStatus::DPT_ERR_WIRE_COUNT_OVERFLOW)?;
    let total = count
        .checked_mul(kind.record_size())
        .and_then(|payload| payload.checked_add(TfPacketHeader::SIZE))
        .ok_or(DptStatus::DPT_ERR_WIRE_COUNT_OVERFLOW)?;
    if total > isize::MAX as usize {
        return Err(DptStatus::DPT_ERR_WIRE_COUNT_OVERFLOW);
    }
    Ok(total)
}

unsafe fn encode_pod_batch<C: Copy, W: bytemuck::Pod, F: Fn(C) -> W>(
    kind: PacketKind,
    items: *const C,
    count: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    convert: F,
) -> Result<(), DptStatus> {
    if out_buf.is_null() || out_len.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    if count > 0 && items.is_null() {
        return Err(DptStatus::DPT_ERR_NULL_POINTER);
    }
    let total = checked_wire_size(kind, count)?;
    if out_cap < total {
        ptr::write_unaligned(out_len, total);
        return Err(DptStatus::DPT_ERR_BUFFER_TOO_SMALL);
    }

    let out_slice = slice::from_raw_parts_mut(out_buf, total);
    let header = TfPacketHeader::new(kind, count as u32);
    out_slice[..TfPacketHeader::SIZE].copy_from_slice(bytemuck::bytes_of(&header));
    let rec_size = size_of::<W>();
    debug_assert_eq!(rec_size, kind.record_size());
    for i in 0..count {
        let c_item = ptr::read_unaligned(items.add(i));
        let wire_item = convert(c_item);
        let start = TfPacketHeader::SIZE + i * rec_size;
        out_slice[start..start + rec_size].copy_from_slice(bytemuck::bytes_of(&wire_item));
    }
    ptr::write_unaligned(out_len, total);
    Ok(())
}

unsafe fn load_yaml_common<F>(
    tree: *mut DptTree,
    path: *const c_char,
    out_edges_loaded: *mut usize,
    loader: F,
) -> Result<(), DptStatus>
where
    F: FnOnce(&PoseTree, &Path) -> Result<Vec<(FrameId, FrameId)>, LoaderError>,
{
    let tree = tree_ref(tree)?;
    let path_str = read_c_str(path)?;
    let edges = loader(tree, Path::new(path_str)).map_err(map_loader_err)?;
    if !out_edges_loaded.is_null() {
        ptr::write_unaligned(out_edges_loaded, edges.len());
    }
    Ok(())
}

/// Returns a static NUL-terminated human-readable description for `status`.
#[no_mangle]
pub extern "C" fn dpt_status_str(status: DptStatus) -> *const c_char {
    let msg: &'static [u8] = match catch_unwind(|| {
        let s: &'static [u8] = match status.0 {
            DPT_OK => b"ok\0",
            DPT_ERR_NULL_POINTER => b"null pointer\0",
            DPT_ERR_INVALID_UTF8 => b"invalid UTF-8 string\0",
            DPT_ERR_INVALID_ARGUMENT => b"invalid argument\0",
            DPT_ERR_BUFFER_TOO_SMALL => b"output buffer too small\0",
            DPT_ERR_PANIC => b"internal panic caught at FFI boundary\0",
            DPT_ERR_UNKNOWN_FRAME => b"unknown frame\0",
            DPT_ERR_DISCONNECTED_FRAMES => b"frames are disconnected\0",
            DPT_ERR_CYCLE_DETECTED => b"edge would introduce a cycle\0",
            DPT_ERR_INVALID_POSE => b"invalid pose\0",
            DPT_ERR_INVALID_FRAME_NAME => b"invalid frame name\0",
            DPT_ERR_KEY_COLLISION => b"frame key hash collision\0",
            DPT_ERR_EDGE_KIND_MISMATCH => b"edge kind mismatch (static vs dynamic)\0",
            DPT_ERR_EXTRAPOLATION_PAST => b"query timestamp precedes oldest sample\0",
            DPT_ERR_EXTRAPOLATION_FUTURE => b"query timestamp follows newest sample\0",
            DPT_ERR_EMPTY_EDGE => b"edge has no samples\0",
            DPT_ERR_TIMESTAMP_TOO_OLD => b"timestamp predates full ring buffer\0",
            DPT_ERR_CAPACITY_EXCEEDED => b"pose tree capacity exceeded\0",
            DPT_ERR_CHAIN_TOO_DEEP => b"transform chain exceeds maximum depth\0",
            DPT_ERR_WIRE_COUNT_OVERFLOW => b"wire record count overflow\0",
            DPT_ERR_WIRE_TRUNCATED_PACKET => b"truncated DPT1 packet\0",
            DPT_ERR_WIRE_TRAILING_BYTES => b"trailing bytes after DPT1 packet\0",
            DPT_ERR_WIRE_INVALID_MAGIC => b"invalid DPT1 magic bytes\0",
            DPT_ERR_WIRE_UNSUPPORTED_VERSION => b"unsupported DPT1 protocol version\0",
            DPT_ERR_WIRE_UNKNOWN_PACKET_KIND => b"unknown DPT1 packet kind\0",
            DPT_ERR_WIRE_UNEXPECTED_PACKET_KIND => b"unexpected DPT1 packet kind\0",
            DPT_ERR_WIRE_INVALID_NAME_LENGTH => b"frame entry name_len exceeds maximum\0",
            DPT_ERR_IO => b"I/O error\0",
            DPT_ERR_YAML => b"YAML parse error\0",
            DPT_ERR_AMBIGUOUS_ROTATION => b"ambiguous YAML rotation specification\0",
            DPT_ERR_IMU_SOURCE_CONFLICT => b"conflicting IMU mounts in robot.yaml\0",
            _ => b"unknown status\0",
        };
        s
    }) {
        Ok(s) => s,
        Err(_) => b"internal panic caught at FFI boundary\0",
    };
    msg.as_ptr().cast::<c_char>()
}

/// Returns the default `DptConfig` (~2.6 MiB arena footprint, fail-closed extrapolation).
#[no_mangle]
pub extern "C" fn dpt_config_default() -> DptConfig {
    catch_unwind(|| {
        let d = PoseTreeConfig::default();
        DptConfig {
            max_frames: d.max_frames,
            max_static_edges: d.max_static_edges,
            max_static_history: d.max_static_history,
            max_dynamic_edges: d.max_dynamic_edges,
            max_samples_per_edge: d.max_samples_per_edge,
            default_max_extrapolation_ns: d.default_max_extrapolation_ns,
        }
    })
    .unwrap_or(DptConfig {
        max_frames: 256,
        max_static_edges: 256,
        max_static_history: 8,
        max_dynamic_edges: 32,
        max_samples_per_edge: 1024,
        default_max_extrapolation_ns: 0,
    })
}

/// Returns the identity SE(3) transform (`t = [0, 0, 0]`, `q_xyzw = [0, 0, 0, 1]`).
#[no_mangle]
pub extern "C" fn dpt_pose3_identity() -> DptPose3 {
    catch_unwind(|| DptPose3::from(Pose3::identity())).unwrap_or(DptPose3 {
        translation: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
    })
}

/// Returns the body-to-optical transform (`q_xyzw = [-0.5, 0.5, -0.5, 0.5]`).
#[no_mangle]
pub extern "C" fn dpt_pose3_body_to_optical() -> DptPose3 {
    catch_unwind(|| DptPose3::from(Pose3::BODY_TO_OPTICAL)).unwrap_or(DptPose3 {
        translation: [0.0, 0.0, 0.0],
        rotation: [-0.5, 0.5, -0.5, 0.5],
    })
}

/// Constructs a `DptPose3` from translation `[x, y, z]` (m) and Euler RPY `[roll, pitch, yaw]` (rad).
///
/// # Safety
/// `xyz`, `rpy_rad`, and `out_pose` must be non-null pointers to 3 `double`s, 3 `double`s,
/// and 1 `DptPose3` respectively.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_from_xyz_rpy(
    xyz: *const f64,
    rpy_rad: *const f64,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let t = read_vec3(xyz)?;
        let rpy = read_vec3(rpy_rad)?;
        let pose = Pose3::from_xyz_rpy(t, rpy).map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pose));
        Ok(())
    })
}

/// Constructs a `DptPose3` from translation `[x, y, z]` (m) and Euler RPY `[roll, pitch, yaw]` (deg).
///
/// # Safety
/// `xyz`, `rpy_deg`, and `out_pose` must be non-null pointers to 3 `double`s, 3 `double`s,
/// and 1 `DptPose3` respectively.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_from_xyz_rpy_deg(
    xyz: *const f64,
    rpy_deg: *const f64,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let t = read_vec3(xyz)?;
        let rpy = read_vec3(rpy_deg)?;
        let pose = Pose3::from_xyz_rpy_deg(t, rpy).map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pose));
        Ok(())
    })
}

/// Composes `lhs` followed by `rhs` (`T_lhs * T_rhs`).
///
/// # Safety
/// `lhs`, `rhs`, and `out_pose` must be non-null pointers to valid `DptPose3` values.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_compose(
    lhs: *const DptPose3,
    rhs: *const DptPose3,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let a = read_pose3(lhs)?;
        let b = read_pose3(rhs)?;
        ptr::write_unaligned(out_pose, DptPose3::from(a.compose(&b)));
        Ok(())
    })
}

/// Computes the SE(3) inverse of `pose`.
///
/// # Safety
/// `pose` and `out_pose` must be non-null pointers to `DptPose3`.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_inverse(
    pose: *const DptPose3,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let p = read_pose3(pose)?;
        ptr::write_unaligned(out_pose, DptPose3::from(p.inverse()));
        Ok(())
    })
}

/// Interpolates linearly on translation and along the shortest quaternion arc from `a` to `b`.
///
/// # Safety
/// `a`, `b`, and `out_pose` must be non-null pointers to `DptPose3`.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_slerp(
    a: *const DptPose3,
    b: *const DptPose3,
    alpha: f64,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        if !alpha.is_finite() {
            return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
        }
        let pa = read_pose3(a)?;
        let pb = read_pose3(b)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pa.slerp(&pb, alpha)));
        Ok(())
    })
}

/// Transforms a single 3D point `point_xyz` by `pose` (`R * p + t`).
///
/// # Safety
/// `pose`, `point_xyz`, and `out_xyz` must be non-null pointers (the coordinate arrays must
/// point to 3 `double`s each; `point_xyz` and `out_xyz` may alias).
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_transform_point(
    pose: *const DptPose3,
    point_xyz: *const f64,
    out_xyz: *mut f64,
) -> DptStatus {
    ffi_try(|| {
        if out_xyz.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let p = read_pose3(pose)?;
        let v = read_vec3(point_xyz)?;
        let res = p.transform_point(v);
        ptr::write_unaligned(out_xyz, res[0]);
        ptr::write_unaligned(out_xyz.add(1), res[1]);
        ptr::write_unaligned(out_xyz.add(2), res[2]);
        Ok(())
    })
}

/// Converts `pose` into a row-major 4x4 homogeneous matrix (16 `double`s).
///
/// # Safety
/// `pose` and `out_row_major_4x4` must be non-null; `out_row_major_4x4` must point to
/// writable storage for 16 `double`s.
#[no_mangle]
pub unsafe extern "C" fn dpt_pose3_to_matrix4(
    pose: *const DptPose3,
    out_row_major_4x4: *mut f64,
) -> DptStatus {
    ffi_try(|| {
        if out_row_major_4x4.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let p = read_pose3(pose)?;
        let mat = p.to_matrix4();
        for (row_idx, row) in mat.iter().enumerate() {
            for (col_idx, &val) in row.iter().enumerate() {
                ptr::write_unaligned(out_row_major_4x4.add(row_idx * 4 + col_idx), val);
            }
        }
        Ok(())
    })
}

/// Allocates and initializes a new preallocated `DptTree` according to `config`.
///
/// # Safety
/// `config` and `out_tree` must be non-null. On failure, `*out_tree` is set to `NULL`.
#[no_mangle]
pub unsafe extern "C" fn dpt_tree_new(
    config: *const DptConfig,
    out_tree: *mut *mut DptTree,
) -> DptStatus {
    ffi_try(|| {
        if out_tree.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        ptr::write_unaligned(out_tree, ptr::null_mut());
        if config.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let raw_cfg = ptr::read_unaligned(config);
        let validated = validate_config(&raw_cfg)?;
        let boxed = Box::new(DptTree {
            inner: PoseTree::new(validated),
        });
        ptr::write_unaligned(out_tree, Box::into_raw(boxed));
        Ok(())
    })
}

/// Frees a `DptTree` previously returned by `dpt_tree_new` (safe no-op if `tree` is `NULL`).
///
/// # Safety
/// `tree` must be either `NULL` or a valid non-dangling pointer obtained from `dpt_tree_new`
/// that has not already been freed, and no other thread may access `tree` concurrently.
#[no_mangle]
pub unsafe extern "C" fn dpt_tree_free(tree: *mut DptTree) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !tree.is_null() {
            drop(Box::from_raw(tree));
        }
    }));
}

/// Looks up a frame by UTF-8 `name`, registering a new frame (or naming a placeholder) if absent.
///
/// # Safety
/// `tree`, `name` (NUL-terminated C string), and `out_id` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_find_or_create_frame(
    tree: *mut DptTree,
    name: *const c_char,
    out_id: *mut u32,
) -> DptStatus {
    ffi_try(|| {
        if out_id.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let name_str = read_c_str(name)?;
        let id = tree
            .find_or_create_frame(name_str)
            .map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_id, id.0);
        Ok(())
    })
}

/// Looks up an already-named frame by UTF-8 `name`, returning `DPT_ERR_UNKNOWN_FRAME` if absent.
///
/// # Safety
/// `tree`, `name` (NUL-terminated C string), and `out_id` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_find_frame(
    tree: *const DptTree,
    name: *const c_char,
    out_id: *mut u32,
) -> DptStatus {
    ffi_try(|| {
        if out_id.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let name_str = read_c_str(name)?;
        let id = tree
            .find_frame(name_str)
            .ok_or(DptStatus::DPT_ERR_UNKNOWN_FRAME)?;
        ptr::write_unaligned(out_id, id.0);
        Ok(())
    })
}

/// Returns the deterministic 64-bit FNV-1a `FrameKey` for a registered `frame_id`.
///
/// # Safety
/// `tree` and `out_key` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_frame_key(
    tree: *const DptTree,
    frame_id: u32,
    out_key: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        if out_key.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let key = tree
            .frame_key(FrameId(frame_id))
            .ok_or(DptStatus::DPT_ERR_UNKNOWN_FRAME)?;
        ptr::write_unaligned(out_key, key.0);
        Ok(())
    })
}

/// Computes the deterministic 64-bit FNV-1a `FrameKey` directly from a valid UTF-8 frame `name`.
///
/// # Safety
/// `name` (NUL-terminated C string) and `out_key` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_frame_key_from_name(
    name: *const c_char,
    out_key: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        if out_key.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let name_str = read_c_str(name)?;
        if name_str.is_empty() || name_str.len() > MAX_FRAME_NAME_LEN {
            return Err(DptStatus::DPT_ERR_INVALID_FRAME_NAME);
        }
        ptr::write_unaligned(out_key, FrameKey::from_name(name_str).0);
        Ok(())
    })
}

/// Copies the NUL-terminated UTF-8 name of `frame_id` into `out_buf`.
///
/// On `DPT_OK`, `*out_len` receives the byte length excluding the trailing NUL byte.
/// If `out_cap` is smaller than `len + 1`, `*out_len` receives the required buffer capacity
/// (`len + 1`) and `DPT_ERR_BUFFER_TOO_SMALL` is returned.
///
/// # Safety
/// `tree`, `out_buf` (writable for `out_cap` bytes), and `out_len` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_frame_name(
    tree: *const DptTree,
    frame_id: u32,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        if out_buf.is_null() || out_len.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let mut tmp = [0u8; MAX_FRAME_NAME_LEN];
        let len = tree
            .frame_name(FrameId(frame_id), &mut tmp)
            .ok_or(DptStatus::DPT_ERR_UNKNOWN_FRAME)?;
        let required = len + 1;
        if out_cap < required {
            ptr::write_unaligned(out_len, required);
            return Err(DptStatus::DPT_ERR_BUFFER_TOO_SMALL);
        }
        let dst = slice::from_raw_parts_mut(out_buf.cast::<u8>(), required);
        dst[..len].copy_from_slice(&tmp[..len]);
        dst[len] = 0;
        ptr::write_unaligned(out_len, len);
        Ok(())
    })
}

/// Records a timestamped dynamic transform `T_parent_child` at `stamp_ns`.
///
/// `out_version` is optional and may be `NULL`.
///
/// # Safety
/// `tree` and `pose` must be non-null. If `out_version` is non-null, it must be writable.
#[no_mangle]
pub unsafe extern "C" fn dpt_set_dynamic(
    tree: *mut DptTree,
    parent_id: u32,
    child_id: u32,
    stamp_ns: i64,
    pose: *const DptPose3,
    out_version: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        let tree = tree_ref(tree)?;
        let p = read_pose3(pose)?;
        let ver = tree
            .set(FrameId(parent_id), FrameId(child_id), stamp_ns, p)
            .map_err(map_pose_tree_err)?;
        if !out_version.is_null() {
            ptr::write_unaligned(out_version, ver);
        }
        Ok(())
    })
}

/// Records or hot-reloads a time-invariant static transform `T_parent_child`.
///
/// `out_version` is optional and may be `NULL`.
///
/// # Safety
/// `tree` and `pose` must be non-null. If `out_version` is non-null, it must be writable.
#[no_mangle]
pub unsafe extern "C" fn dpt_set_static(
    tree: *mut DptTree,
    parent_id: u32,
    child_id: u32,
    pose: *const DptPose3,
    out_version: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        let tree = tree_ref(tree)?;
        let p = read_pose3(pose)?;
        let ver = tree
            .set_static(FrameId(parent_id), FrameId(child_id), p)
            .map_err(map_pose_tree_err)?;
        if !out_version.is_null() {
            ptr::write_unaligned(out_version, ver);
        }
        Ok(())
    })
}

/// Soft-tombstones the active edge between `frame_a` and `frame_b` at a newly bumped version.
///
/// `out_version` is optional and may be `NULL`.
///
/// # Safety
/// `tree` must be non-null. If `out_version` is non-null, it must be writable.
#[no_mangle]
pub unsafe extern "C" fn dpt_remove_edge(
    tree: *mut DptTree,
    frame_a: u32,
    frame_b: u32,
    out_version: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        let tree = tree_ref(tree)?;
        let ver = tree
            .remove_edge(FrameId(frame_a), FrameId(frame_b))
            .map_err(map_pose_tree_err)?;
        if !out_version.is_null() {
            ptr::write_unaligned(out_version, ver);
        }
        Ok(())
    })
}

/// Reads the monotonically increasing mutation version of `tree`.
///
/// # Safety
/// `tree` and `out_version` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_current_version(
    tree: *const DptTree,
    out_version: *mut u64,
) -> DptStatus {
    ffi_try(|| {
        if out_version.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        ptr::write_unaligned(out_version, tree.current_version());
        Ok(())
    })
}

/// Resolves `T_target_source` (`p_target = T_target_source * p_source`) at `stamp_ns`.
///
/// Pass `DPT_DEFAULT_EXTRAPOLATION` (`-1`) for `max_extrapolation_ns` to use the tree default.
///
/// # Safety
/// `tree` and `out_pose` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_get(
    tree: *const DptTree,
    target_id: u32,
    source_id: u32,
    stamp_ns: i64,
    mode: DptQueryMode,
    max_extrapolation_ns: i64,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let opts = query_options(mode, max_extrapolation_ns)?;
        let pose = tree
            .get(FrameId(target_id), FrameId(source_id), stamp_ns, opts)
            .map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pose));
        Ok(())
    })
}

/// Resolves `T_target_source` evaluated strictly against snapshot `version`.
///
/// Pass `DPT_DEFAULT_EXTRAPOLATION` (`-1`) for `max_extrapolation_ns` to use the tree default.
///
/// # Safety
/// `tree` and `out_pose` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_get_at_version(
    tree: *const DptTree,
    target_id: u32,
    source_id: u32,
    stamp_ns: i64,
    version: u64,
    mode: DptQueryMode,
    max_extrapolation_ns: i64,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let opts = query_options(mode, max_extrapolation_ns)?;
        let pose = tree
            .get_at_version(
                FrameId(target_id),
                FrameId(source_id),
                stamp_ns,
                version,
                opts,
            )
            .map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pose));
        Ok(())
    })
}

/// Resolves `T_target_source` using the newest available sample on every dynamic edge.
///
/// # Safety
/// `tree` and `out_pose` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_get_latest(
    tree: *const DptTree,
    target_id: u32,
    source_id: u32,
    out_pose: *mut DptPose3,
) -> DptStatus {
    ffi_try(|| {
        if out_pose.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        let pose = tree
            .get_latest(FrameId(target_id), FrameId(source_id))
            .map_err(map_pose_tree_err)?;
        ptr::write_unaligned(out_pose, DptPose3::from(pose));
        Ok(())
    })
}

/// Validates and applies a `DPT1` binary wire packet to `tree`.
///
/// `out_applied` is optional and may be `NULL`.
///
/// # Safety
/// `tree` and `bytes` (readable for `len` bytes) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_apply_wire_bytes(
    tree: *mut DptTree,
    bytes: *const u8,
    len: usize,
    out_applied: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        if bytes.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let tree = tree_ref(tree)?;
        if len > isize::MAX as usize {
            return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
        }
        let slice = if len == 0 {
            &[]
        } else {
            slice::from_raw_parts(bytes, len)
        };
        let report = apply_wire_bytes(tree, slice).map_err(map_wire_err)?;
        if !out_applied.is_null() {
            ptr::write_unaligned(out_applied, report.applied);
        }
        Ok(())
    })
}

/// Computes the exact encoded `DPT1` wire byte length for `count` records of `kind`.
///
/// # Safety
/// `out_bytes` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_encoded_size(
    kind: DptPacketKind,
    count: usize,
    out_bytes: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        if out_bytes.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let kind = parse_packet_kind(kind)?;
        let total = checked_wire_size(kind, count)?;
        ptr::write_unaligned(out_bytes, total);
        Ok(())
    })
}

/// Encodes `count` dynamic samples into `out_buf` (`DPT1` `DynamicBatch`).
///
/// If `out_cap` is smaller than required, `*out_len` is set to the required byte count and
/// `DPT_ERR_BUFFER_TOO_SMALL` is returned.
///
/// # Safety
/// `out_buf` (writable for `out_cap` bytes) and `out_len` must be non-null.
/// If `count > 0`, `samples` must point to `count` readable `DptWireSample` structs.
#[no_mangle]
pub unsafe extern "C" fn dpt_encode_dynamic_batch(
    samples: *const DptWireSample,
    count: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        encode_pod_batch(
            PacketKind::DynamicBatch,
            samples,
            count,
            out_buf,
            out_cap,
            out_len,
            |s| TfWireSample {
                parent_key: s.parent_key,
                child_key: s.child_key,
                stamp_ns: s.stamp_ns,
                pose: Pose3::from(s.pose),
            },
        )
    })
}

/// Encodes `count` static samples into `out_buf` (`DPT1` `StaticBatch`).
///
/// If `out_cap` is smaller than required, `*out_len` is set to the required byte count and
/// `DPT_ERR_BUFFER_TOO_SMALL` is returned.
///
/// # Safety
/// `out_buf` (writable for `out_cap` bytes) and `out_len` must be non-null.
/// If `count > 0`, `samples` must point to `count` readable `DptWireSample` structs.
#[no_mangle]
pub unsafe extern "C" fn dpt_encode_static_batch(
    samples: *const DptWireSample,
    count: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        encode_pod_batch(
            PacketKind::StaticBatch,
            samples,
            count,
            out_buf,
            out_cap,
            out_len,
            |s| TfWireSample {
                parent_key: s.parent_key,
                child_key: s.child_key,
                stamp_ns: s.stamp_ns,
                pose: Pose3::from(s.pose),
            },
        )
    })
}

/// Encodes `count` NUL-terminated UTF-8 frame names into a `DPT1` `FrameManifest` packet.
///
/// If `out_cap` is smaller than required, `*out_len` is set to the required byte count and
/// `DPT_ERR_BUFFER_TOO_SMALL` is returned.
///
/// # Safety
/// `out_buf` (writable for `out_cap` bytes) and `out_len` must be non-null.
/// If `count > 0`, `names` must point to `count` non-null NUL-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn dpt_encode_manifest(
    names: *const *const c_char,
    count: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        if out_buf.is_null() || out_len.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        if count > 0 && names.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let total = checked_wire_size(PacketKind::FrameManifest, count)?;

        // Validate all C strings before checking output buffer size so invalid UTF-8 /
        // null element errors are reported consistently regardless of buffer capacity.
        for i in 0..count {
            let name_ptr = ptr::read_unaligned(names.add(i));
            let name_str = read_c_str(name_ptr)?;
            TfFrameEntry::from_name(name_str).map_err(map_wire_err)?;
        }

        if out_cap < total {
            ptr::write_unaligned(out_len, total);
            return Err(DptStatus::DPT_ERR_BUFFER_TOO_SMALL);
        }

        let out_slice = slice::from_raw_parts_mut(out_buf, total);
        let header = TfPacketHeader::new(PacketKind::FrameManifest, count as u32);
        out_slice[..TfPacketHeader::SIZE].copy_from_slice(bytemuck::bytes_of(&header));
        let rec_size = TfFrameEntry::SIZE;
        for i in 0..count {
            let name_ptr = ptr::read_unaligned(names.add(i));
            let name_str = read_c_str(name_ptr)?;
            let entry = TfFrameEntry::from_name(name_str).map_err(map_wire_err)?;
            let start = TfPacketHeader::SIZE + i * rec_size;
            out_slice[start..start + rec_size].copy_from_slice(bytemuck::bytes_of(&entry));
        }
        ptr::write_unaligned(out_len, total);
        Ok(())
    })
}

/// Encodes `count` edge-removal records into `out_buf` (`DPT1` `RemoveEdgeBatch`).
///
/// If `out_cap` is smaller than required, `*out_len` is set to the required byte count and
/// `DPT_ERR_BUFFER_TOO_SMALL` is returned.
///
/// # Safety
/// `out_buf` (writable for `out_cap` bytes) and `out_len` must be non-null.
/// If `count > 0`, `removals` must point to `count` readable `DptRemoveEdge` structs.
#[no_mangle]
pub unsafe extern "C" fn dpt_encode_remove_batch(
    removals: *const DptRemoveEdge,
    count: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> DptStatus {
    ffi_try(|| {
        encode_pod_batch(
            PacketKind::RemoveEdgeBatch,
            removals,
            count,
            out_buf,
            out_cap,
            out_len,
            |r| TfRemoveEdge {
                parent_key: r.parent_key,
                child_key: r.child_key,
            },
        )
    })
}

/// Loads static transforms from a `frames.yaml` file on disk into `tree`.
///
/// `out_edges_loaded` is optional and may be `NULL`.
///
/// # Safety
/// `tree` and `path` (NUL-terminated UTF-8 filesystem path) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_load_frames_yaml(
    tree: *mut DptTree,
    path: *const c_char,
    out_edges_loaded: *mut usize,
) -> DptStatus {
    ffi_try(|| load_yaml_common(tree, path, out_edges_loaded, load_frames_yaml_file))
}

/// Loads static mounts from a `dora-nav` `robot.yaml` file on disk into `tree`.
///
/// `out_edges_loaded` is optional and may be `NULL`.
///
/// # Safety
/// `tree` and `path` (NUL-terminated UTF-8 filesystem path) must be non-null.
#[no_mangle]
pub unsafe extern "C" fn dpt_load_dora_nav_robot_yaml(
    tree: *mut DptTree,
    path: *const c_char,
    out_edges_loaded: *mut usize,
) -> DptStatus {
    ffi_try(|| load_yaml_common(tree, path, out_edges_loaded, load_dora_nav_robot_yaml_file))
}

/// Transforms `point_count` interleaved `[x, y, z]` `double` points in place from `source_id`
/// into `target_id` at `stamp_ns`.
///
/// Pass `DPT_DEFAULT_EXTRAPOLATION` (`-1`) for `max_extrapolation_ns` to use the tree default.
///
/// # Safety
/// `tree` must be non-null. If `point_count > 0`, `points_xyz` must point to writable storage
/// for `point_count * 3` `double`s.
#[no_mangle]
pub unsafe extern "C" fn dpt_transform_points_f64(
    tree: *const DptTree,
    target_id: u32,
    source_id: u32,
    stamp_ns: i64,
    mode: DptQueryMode,
    max_extrapolation_ns: i64,
    points_xyz: *mut f64,
    point_count: usize,
) -> DptStatus {
    ffi_try(|| {
        let tree = tree_ref(tree)?;
        if point_count > 0 && points_xyz.is_null() {
            return Err(DptStatus::DPT_ERR_NULL_POINTER);
        }
        let total_coords = point_count
            .checked_mul(3)
            .ok_or(DptStatus::DPT_ERR_INVALID_ARGUMENT)?;
        if total_coords > (isize::MAX as usize) / size_of::<f64>() {
            return Err(DptStatus::DPT_ERR_INVALID_ARGUMENT);
        }
        let opts = query_options(mode, max_extrapolation_ns)?;
        if point_count == 0 {
            let _ = tree
                .get(FrameId(target_id), FrameId(source_id), stamp_ns, opts)
                .map_err(map_pose_tree_err)?;
            return Ok(());
        }

        if (points_xyz as usize) % align_of::<f64>() == 0 {
            let pts = slice::from_raw_parts_mut(points_xyz.cast::<[f64; 3]>(), point_count);
            tree.transform_points_f64(FrameId(target_id), FrameId(source_id), stamp_ns, opts, pts)
                .map_err(map_pose_tree_err)?;
        } else {
            let pose = tree
                .get(FrameId(target_id), FrameId(source_id), stamp_ns, opts)
                .map_err(map_pose_tree_err)?;
            if target_id != source_id {
                for i in 0..point_count {
                    let p_ptr = points_xyz.add(i * 3);
                    let pt = [
                        ptr::read_unaligned(p_ptr),
                        ptr::read_unaligned(p_ptr.add(1)),
                        ptr::read_unaligned(p_ptr.add(2)),
                    ];
                    let out = pose.transform_point(pt);
                    ptr::write_unaligned(p_ptr, out[0]);
                    ptr::write_unaligned(p_ptr.add(1), out[1]);
                    ptr::write_unaligned(p_ptr.add(2), out[2]);
                }
            }
        }
        Ok(())
    })
}
