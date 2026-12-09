use core::fmt;

use bytemuck::{Pod, Zeroable};
use dora_pose_tree::{FrameKey, Pose3, PoseTreeError, MAX_FRAME_NAME_LEN};

/// Four-byte magic prefix identifying a `DPT1` binary wire packet.
pub const DPT1_MAGIC: [u8; 4] = *b"DPT1";

/// Protocol version supported by this crate (`1`).
pub const DPT1_VERSION: u16 = 1;

/// Wire packet kind encoded in [`TfPacketHeader::kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum PacketKind {
    DynamicBatch = 1,
    StaticBatch = 2,
    FrameManifest = 3,
    RemoveEdgeBatch = 4,
}

impl PacketKind {
    /// Parses a raw `u16` wire discriminant into a [`PacketKind`].
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::DynamicBatch),
            2 => Some(Self::StaticBatch),
            3 => Some(Self::FrameManifest),
            4 => Some(Self::RemoveEdgeBatch),
            _ => None,
        }
    }

    /// Returns the wire `u16` discriminant for this packet kind.
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Returns the fixed payload byte size of a single record for this packet kind.
    pub const fn record_size(self) -> usize {
        match self {
            Self::DynamicBatch | Self::StaticBatch => TfWireSample::SIZE,
            Self::FrameManifest => TfFrameEntry::SIZE,
            Self::RemoveEdgeBatch => TfRemoveEdge::SIZE,
        }
    }
}

impl TryFrom<u16> for PacketKind {
    type Error = WireError;

    fn try_from(raw: u16) -> Result<Self, Self::Error> {
        Self::from_u16(raw).ok_or(WireError::UnknownPacketKind(raw))
    }
}

/// Fixed 16-byte header prefixed to every `DPT1` wire packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct TfPacketHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub kind: u16,
    pub count: u32,
    pub reserved: u32,
}

impl TfPacketHeader {
    /// Wire byte length of a [`TfPacketHeader`] (16 bytes).
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Constructs a valid `DPT1` header for `count` records of `kind`.
    pub const fn new(kind: PacketKind, count: u32) -> Self {
        Self {
            magic: DPT1_MAGIC,
            version: DPT1_VERSION,
            kind: kind as u16,
            count,
            reserved: 0,
        }
    }

    /// Parses [`Self::kind`] as a [`PacketKind`].
    pub fn packet_kind(&self) -> Result<PacketKind, WireError> {
        PacketKind::try_from(self.kind)
    }
}

/// Fixed 80-byte dynamic or static transform record on the `DPT1` wire.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TfWireSample {
    pub parent_key: u64,
    pub child_key: u64,
    pub stamp_ns: i64,
    pub pose: Pose3,
}

impl TfWireSample {
    /// Wire byte length of a [`TfWireSample`] (80 bytes).
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Constructs a timestamped sample from pre-hashed [`FrameKey`]s.
    pub const fn new(
        parent_key: FrameKey,
        child_key: FrameKey,
        stamp_ns: i64,
        pose: Pose3,
    ) -> Self {
        Self {
            parent_key: parent_key.0,
            child_key: child_key.0,
            stamp_ns,
            pose,
        }
    }

    /// Constructs a timestamped sample by hashing UTF-8 frame names via FNV-1a.
    pub const fn from_names(parent: &str, child: &str, stamp_ns: i64, pose: Pose3) -> Self {
        Self::new(
            FrameKey::from_name(parent),
            FrameKey::from_name(child),
            stamp_ns,
            pose,
        )
    }

    /// Constructs a static transform sample (`stamp_ns = 0`) from [`FrameKey`]s.
    pub const fn new_static(parent_key: FrameKey, child_key: FrameKey, pose: Pose3) -> Self {
        Self::new(parent_key, child_key, 0, pose)
    }

    /// Constructs a static transform sample (`stamp_ns = 0`) from UTF-8 frame names.
    pub const fn static_from_names(parent: &str, child: &str, pose: Pose3) -> Self {
        Self::from_names(parent, child, 0, pose)
    }
}

/// Fixed 80-byte frame-key to UTF-8 frame-name mapping record (`FrameManifest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct TfFrameEntry {
    pub key: u64,
    pub name_len: u32,
    pub reserved: u32,
    pub name_utf8: [u8; MAX_FRAME_NAME_LEN],
}

impl TfFrameEntry {
    /// Wire byte length of a [`TfFrameEntry`] (80 bytes).
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Constructs a manifest entry by hashing `name` with [`FrameKey::from_name`].
    pub fn from_name(name: &str) -> Result<Self, WireError> {
        Self::from_key_and_name(FrameKey::from_name(name), name)
    }

    /// Constructs a manifest entry for an explicit `(key, name)` pair, validating length,
    /// non-emptiness, absence of interior NUL bytes, and FNV-1a key parity.
    pub fn from_key_and_name(key: FrameKey, name: &str) -> Result<Self, WireError> {
        if name.len() > MAX_FRAME_NAME_LEN {
            let len = u32::try_from(name.len())
                .map_err(|_| WireError::CountOverflow { count: name.len() })?;
            return Err(WireError::InvalidNameLength(len));
        }
        Self::validate_key_and_name(key, name)?;
        let mut name_utf8 = [0u8; MAX_FRAME_NAME_LEN];
        name_utf8[..name.len()].copy_from_slice(name.as_bytes());
        Ok(Self {
            key: key.0,
            name_len: name.len() as u32,
            reserved: 0,
            name_utf8,
        })
    }

    /// Validates `name_len <= MAX_FRAME_NAME_LEN` and UTF-8 encoding, returning the frame name.
    pub fn name_str(&self) -> Result<&str, WireError> {
        let len = self.name_len as usize;
        if len > MAX_FRAME_NAME_LEN {
            return Err(WireError::InvalidNameLength(self.name_len));
        }
        core::str::from_utf8(&self.name_utf8[..len]).map_err(|_| WireError::InvalidUtf8)
    }

    /// Performs full `PoseTree` validation (bounds, UTF-8, non-empty, no interior NUL, key parity).
    pub(crate) fn validate_for_tree(&self) -> Result<&str, WireError> {
        let name = self.name_str()?;
        Self::validate_key_and_name(FrameKey(self.key), name)?;
        Ok(name)
    }

    fn validate_key_and_name(key: FrameKey, name: &str) -> Result<(), WireError> {
        if name.is_empty() || name.as_bytes().contains(&0) {
            return Err(WireError::Tree(PoseTreeError::InvalidFrameName));
        }
        if FrameKey::from_name(name) != key {
            return Err(WireError::Tree(PoseTreeError::KeyCollision));
        }
        Ok(())
    }
}

/// Fixed 16-byte edge-removal record (`RemoveEdgeBatch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct TfRemoveEdge {
    pub parent_key: u64,
    pub child_key: u64,
}

impl TfRemoveEdge {
    /// Wire byte length of a [`TfRemoveEdge`] (16 bytes).
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Constructs an edge removal record from [`FrameKey`]s.
    pub const fn new(parent_key: FrameKey, child_key: FrameKey) -> Self {
        Self {
            parent_key: parent_key.0,
            child_key: child_key.0,
        }
    }

    /// Constructs an edge removal record by hashing UTF-8 frame names via FNV-1a.
    pub const fn from_names(parent: &str, child: &str) -> Self {
        Self::new(FrameKey::from_name(parent), FrameKey::from_name(child))
    }
}

/// Errors returned while encoding, decoding, or applying `DPT1` wire packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    /// Caller-supplied output slice is smaller than `encoded_size(kind, count)`.
    BufferTooSmall { required: usize, actual: usize },
    /// Record count exceeds `u32::MAX` or total packet byte length overflows `usize`.
    CountOverflow { count: usize },
    /// Input packet ended before the expected header or payload length.
    TruncatedPacket { expected: usize, actual: usize },
    /// Input buffer contains extra trailing bytes beyond the declared packet length.
    TrailingBytes { expected: usize, actual: usize },
    /// Header magic bytes do not equal `DPT1`.
    InvalidMagic([u8; 4]),
    /// Header protocol version is not [`DPT1_VERSION`].
    UnsupportedVersion(u16),
    /// Header packet kind discriminant is unrecognized.
    UnknownPacketKind(u16),
    /// Decoded packet kind did not match the typed decoder requested by the caller.
    UnexpectedPacketKind {
        expected: PacketKind,
        actual: PacketKind,
    },
    /// `TfFrameEntry::name_len` exceeds `MAX_FRAME_NAME_LEN` (`64`).
    InvalidNameLength(u32),
    /// `TfFrameEntry::name_utf8` prefix is not valid UTF-8.
    InvalidUtf8,
    /// Underlying [`PoseTreeError`] returned while applying decoded records.
    Tree(PoseTreeError),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall { required, actual } => {
                write!(
                    f,
                    "output buffer too small: need {required} bytes, got {actual}"
                )
            }
            Self::CountOverflow { count } => {
                write!(f, "wire packet record count overflow: {count}")
            }
            Self::TruncatedPacket { expected, actual } => {
                write!(
                    f,
                    "truncated DPT1 packet: expected {expected} bytes, got {actual}"
                )
            }
            Self::TrailingBytes { expected, actual } => {
                write!(
                    f,
                    "trailing bytes after DPT1 packet: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidMagic(magic) => write!(f, "invalid DPT1 magic bytes: {magic:?}"),
            Self::UnsupportedVersion(ver) => write!(f, "unsupported DPT1 version: {ver}"),
            Self::UnknownPacketKind(kind) => write!(f, "unknown DPT1 packet kind: {kind}"),
            Self::UnexpectedPacketKind { expected, actual } => {
                write!(
                    f,
                    "unexpected DPT1 packet kind: expected {expected:?}, got {actual:?}"
                )
            }
            Self::InvalidNameLength(len) => {
                write!(
                    f,
                    "frame entry name_len {len} exceeds maximum {MAX_FRAME_NAME_LEN}"
                )
            }
            Self::InvalidUtf8 => write!(f, "frame entry contains invalid UTF-8"),
            Self::Tree(err) => write!(f, "pose tree error: {err}"),
        }
    }
}

impl std::error::Error for WireError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tree(err) => Some(err),
            _ => None,
        }
    }
}

impl From<PoseTreeError> for WireError {
    fn from(err: PoseTreeError) -> Self {
        Self::Tree(err)
    }
}
