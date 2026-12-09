use core::iter::FusedIterator;
use core::mem::size_of;

use bytemuck::Pod;
use dora_pose_tree::{FrameId, FrameKey, Pose3, PoseTree, PoseTreeError};

use crate::packet::{
    PacketKind, TfFrameEntry, TfPacketHeader, TfRemoveEdge, TfWireSample, WireError, DPT1_MAGIC,
    DPT1_VERSION,
};

/// Summary returned after successfully applying a `DPT1` wire packet to a [`PoseTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyReport {
    pub kind: PacketKind,
    pub applied: usize,
}

#[derive(Debug, Clone, Copy)]
enum RecordSliceInner<'a, T> {
    Aligned(&'a [T]),
    Unaligned(&'a [u8]),
}

/// Zero-allocation view over decoded wire records.
///
/// Uses an aligned `bytemuck::try_cast_slice` borrow when the underlying byte slice
/// satisfies `align_of::<T>()`, and transparently falls back to stack-copied unaligned
/// reads when given unaligned slices (such as `&buf[1..]`).
#[derive(Debug, Clone, Copy)]
pub struct RecordSlice<'a, T> {
    inner: RecordSliceInner<'a, T>,
}

impl<'a, T: Pod> RecordSlice<'a, T> {
    fn from_payload(payload: &'a [u8]) -> Self {
        let rec_size = size_of::<T>();
        assert!(rec_size > 0);
        assert_eq!(payload.len() % rec_size, 0);
        match bytemuck::try_cast_slice::<u8, T>(payload) {
            Ok(slice) => Self {
                inner: RecordSliceInner::Aligned(slice),
            },
            Err(_) => Self {
                inner: RecordSliceInner::Unaligned(payload),
            },
        }
    }

    /// Returns `true` if the payload was zero-copy borrowed via `bytemuck::try_cast_slice`.
    pub fn is_aligned(&self) -> bool {
        matches!(self.inner, RecordSliceInner::Aligned(_))
    }

    /// Returns the borrowed aligned slice if the input buffer was properly aligned.
    pub fn as_aligned(&self) -> Option<&'a [T]> {
        match self.inner {
            RecordSliceInner::Aligned(slice) => Some(slice),
            RecordSliceInner::Unaligned(_) => None,
        }
    }

    /// Number of records in this slice.
    pub fn len(&self) -> usize {
        match self.inner {
            RecordSliceInner::Aligned(slice) => slice.len(),
            RecordSliceInner::Unaligned(bytes) => bytes.len() / size_of::<T>(),
        }
    }

    /// Returns `true` if this slice contains zero records.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a copy of the record at `index`, or `None` if out of bounds.
    pub fn get(&self, index: usize) -> Option<T> {
        match self.inner {
            RecordSliceInner::Aligned(slice) => slice.get(index).copied(),
            RecordSliceInner::Unaligned(bytes) => {
                let start = index.checked_mul(size_of::<T>())?;
                let end = start.checked_add(size_of::<T>())?;
                bytes.get(start..end).map(bytemuck::pod_read_unaligned)
            }
        }
    }

    /// Returns a zero-allocation iterator yielding records by value.
    pub fn iter(&self) -> RecordIter<'a, T> {
        let inner = match self.inner {
            RecordSliceInner::Aligned(slice) => RecordIterInner::Aligned(slice.iter()),
            RecordSliceInner::Unaligned(bytes) => {
                RecordIterInner::Unaligned(bytes.chunks_exact(size_of::<T>()))
            }
        };
        RecordIter { inner }
    }
}

impl<'a, T: Pod> IntoIterator for RecordSlice<'a, T> {
    type Item = T;
    type IntoIter = RecordIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T: Pod> IntoIterator for &RecordSlice<'a, T> {
    type Item = T;
    type IntoIter = RecordIter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

enum RecordIterInner<'a, T> {
    Aligned(core::slice::Iter<'a, T>),
    Unaligned(core::slice::ChunksExact<'a, u8>),
}

/// Zero-allocation iterator over a [`RecordSlice`].
pub struct RecordIter<'a, T> {
    inner: RecordIterInner<'a, T>,
}

impl<T: Pod> Iterator for RecordIter<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            RecordIterInner::Aligned(it) => it.next().copied(),
            RecordIterInner::Unaligned(chunks) => chunks.next().map(bytemuck::pod_read_unaligned),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.inner {
            RecordIterInner::Aligned(it) => it.size_hint(),
            RecordIterInner::Unaligned(chunks) => chunks.size_hint(),
        }
    }
}

impl<T: Pod> DoubleEndedIterator for RecordIter<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            RecordIterInner::Aligned(it) => it.next_back().copied(),
            RecordIterInner::Unaligned(chunks) => {
                chunks.next_back().map(bytemuck::pod_read_unaligned)
            }
        }
    }
}

impl<T: Pod> ExactSizeIterator for RecordIter<'_, T> {}
impl<T: Pod> FusedIterator for RecordIter<'_, T> {}

/// Typed view of a validated `DPT1` wire packet.
#[derive(Debug, Clone, Copy)]
pub enum DecodedPacket<'a> {
    DynamicBatch(RecordSlice<'a, TfWireSample>),
    StaticBatch(RecordSlice<'a, TfWireSample>),
    FrameManifest(RecordSlice<'a, TfFrameEntry>),
    RemoveEdgeBatch(RecordSlice<'a, TfRemoveEdge>),
}

impl DecodedPacket<'_> {
    /// Returns the [`PacketKind`] of this decoded packet.
    pub fn kind(&self) -> PacketKind {
        match self {
            Self::DynamicBatch(_) => PacketKind::DynamicBatch,
            Self::StaticBatch(_) => PacketKind::StaticBatch,
            Self::FrameManifest(_) => PacketKind::FrameManifest,
            Self::RemoveEdgeBatch(_) => PacketKind::RemoveEdgeBatch,
        }
    }

    /// Returns the number of records in this packet.
    pub fn len(&self) -> usize {
        match self {
            Self::DynamicBatch(s) | Self::StaticBatch(s) => s.len(),
            Self::FrameManifest(s) => s.len(),
            Self::RemoveEdgeBatch(s) => s.len(),
        }
    }

    /// Returns `true` if the packet contains zero records.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Returns the exact encoded wire byte size for `count` records of `kind`.
pub const fn encoded_size(kind: PacketKind, count: usize) -> usize {
    TfPacketHeader::SIZE.saturating_add(count.saturating_mul(kind.record_size()))
}

fn checked_encoded_size(kind: PacketKind, count: usize) -> Result<usize, WireError> {
    count
        .checked_mul(kind.record_size())
        .and_then(|payload| payload.checked_add(TfPacketHeader::SIZE))
        .ok_or(WireError::CountOverflow { count })
}

#[inline]
fn read_pod<T: Pod>(bytes: &[u8]) -> T {
    debug_assert_eq!(bytes.len(), size_of::<T>());
    match bytemuck::try_from_bytes::<T>(bytes) {
        Ok(val) => *val,
        Err(_) => bytemuck::pod_read_unaligned::<T>(bytes),
    }
}

fn encode_records<T: Pod>(
    kind: PacketKind,
    records: &[T],
    out: &mut [u8],
) -> Result<usize, WireError> {
    debug_assert_eq!(size_of::<T>(), kind.record_size());
    let count_u32 = u32::try_from(records.len()).map_err(|_| WireError::CountOverflow {
        count: records.len(),
    })?;
    let total = checked_encoded_size(kind, records.len())?;
    if out.len() < total {
        return Err(WireError::BufferTooSmall {
            required: total,
            actual: out.len(),
        });
    }
    let header = TfPacketHeader::new(kind, count_u32);
    out[..TfPacketHeader::SIZE].copy_from_slice(bytemuck::bytes_of(&header));
    out[TfPacketHeader::SIZE..total].copy_from_slice(bytemuck::cast_slice::<T, u8>(records));
    Ok(total)
}

/// Encodes a [`PacketKind::DynamicBatch`] packet into `out`, returning bytes written.
pub fn encode_dynamic_batch(samples: &[TfWireSample], out: &mut [u8]) -> Result<usize, WireError> {
    encode_records(PacketKind::DynamicBatch, samples, out)
}

/// Encodes a [`PacketKind::StaticBatch`] packet into `out`, returning bytes written.
pub fn encode_static_batch(samples: &[TfWireSample], out: &mut [u8]) -> Result<usize, WireError> {
    encode_records(PacketKind::StaticBatch, samples, out)
}

/// Encodes a [`PacketKind::FrameManifest`] packet into `out`, returning bytes written.
pub fn encode_manifest(entries: &[TfFrameEntry], out: &mut [u8]) -> Result<usize, WireError> {
    encode_records(PacketKind::FrameManifest, entries, out)
}

/// Encodes a [`PacketKind::RemoveEdgeBatch`] packet into `out`, returning bytes written.
pub fn encode_remove_batch(removals: &[TfRemoveEdge], out: &mut [u8]) -> Result<usize, WireError> {
    encode_records(PacketKind::RemoveEdgeBatch, removals, out)
}

/// Validates a `DPT1` packet header and exact packet byte length, returning `(header, payload)`.
pub fn decode_header(bytes: &[u8]) -> Result<(TfPacketHeader, &[u8]), WireError> {
    if bytes.len() < TfPacketHeader::SIZE {
        return Err(WireError::TruncatedPacket {
            expected: TfPacketHeader::SIZE,
            actual: bytes.len(),
        });
    }
    let header: TfPacketHeader = read_pod(&bytes[..TfPacketHeader::SIZE]);
    if header.magic != DPT1_MAGIC {
        return Err(WireError::InvalidMagic(header.magic));
    }
    if header.version != DPT1_VERSION {
        return Err(WireError::UnsupportedVersion(header.version));
    }
    let kind = header.packet_kind()?;
    let expected_total = checked_encoded_size(kind, header.count as usize)?;
    if bytes.len() < expected_total {
        return Err(WireError::TruncatedPacket {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(WireError::TrailingBytes {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    Ok((header, &bytes[TfPacketHeader::SIZE..expected_total]))
}

/// Decodes any valid `DPT1` packet into a zero-allocation [`DecodedPacket`] view.
pub fn decode_packet(bytes: &[u8]) -> Result<DecodedPacket<'_>, WireError> {
    let (header, payload) = decode_header(bytes)?;
    match header.packet_kind()? {
        PacketKind::DynamicBatch => Ok(DecodedPacket::DynamicBatch(RecordSlice::from_payload(
            payload,
        ))),
        PacketKind::StaticBatch => Ok(DecodedPacket::StaticBatch(RecordSlice::from_payload(
            payload,
        ))),
        PacketKind::FrameManifest => Ok(DecodedPacket::FrameManifest(RecordSlice::from_payload(
            payload,
        ))),
        PacketKind::RemoveEdgeBatch => Ok(DecodedPacket::RemoveEdgeBatch(
            RecordSlice::from_payload(payload),
        )),
    }
}

fn decode_typed_payload<T: Pod>(
    bytes: &[u8],
    expected: PacketKind,
) -> Result<RecordSlice<'_, T>, WireError> {
    let (header, payload) = decode_header(bytes)?;
    let actual = header.packet_kind()?;
    if actual != expected {
        return Err(WireError::UnexpectedPacketKind { expected, actual });
    }
    Ok(RecordSlice::from_payload(payload))
}

/// Decodes a [`PacketKind::DynamicBatch`] packet.
pub fn decode_dynamic_batch(bytes: &[u8]) -> Result<RecordSlice<'_, TfWireSample>, WireError> {
    decode_typed_payload(bytes, PacketKind::DynamicBatch)
}

/// Decodes a [`PacketKind::StaticBatch`] packet.
pub fn decode_static_batch(bytes: &[u8]) -> Result<RecordSlice<'_, TfWireSample>, WireError> {
    decode_typed_payload(bytes, PacketKind::StaticBatch)
}

/// Decodes a [`PacketKind::FrameManifest`] packet.
pub fn decode_manifest(bytes: &[u8]) -> Result<RecordSlice<'_, TfFrameEntry>, WireError> {
    decode_typed_payload(bytes, PacketKind::FrameManifest)
}

/// Decodes a [`PacketKind::RemoveEdgeBatch`] packet.
pub fn decode_remove_batch(bytes: &[u8]) -> Result<RecordSlice<'_, TfRemoveEdge>, WireError> {
    decode_typed_payload(bytes, PacketKind::RemoveEdgeBatch)
}

fn apply_samples(
    tree: &PoseTree,
    kind: PacketKind,
    samples: RecordSlice<'_, TfWireSample>,
    is_dynamic: bool,
) -> Result<ApplyReport, WireError> {
    for sample in samples.iter() {
        Pose3::new(sample.pose.translation, sample.pose.rotation)?;
        if sample.parent_key == sample.child_key {
            return Err(WireError::Tree(PoseTreeError::CycleDetected));
        }
    }
    for sample in samples.iter() {
        let parent = tree.find_or_create_frame_by_key(FrameKey(sample.parent_key))?;
        let child = tree.find_or_create_frame_by_key(FrameKey(sample.child_key))?;
        if is_dynamic {
            tree.set(parent, child, sample.stamp_ns, sample.pose)?;
        } else {
            tree.set_static(parent, child, sample.pose)?;
        }
    }
    Ok(ApplyReport {
        kind,
        applied: samples.len(),
    })
}

fn apply_manifest(
    tree: &PoseTree,
    entries: RecordSlice<'_, TfFrameEntry>,
) -> Result<ApplyReport, WireError> {
    for entry in entries.iter() {
        entry.validate_for_tree()?;
    }
    for entry in entries.iter() {
        let name = entry.name_str()?;
        tree.register_frame_name(FrameKey(entry.key), name)?;
    }
    Ok(ApplyReport {
        kind: PacketKind::FrameManifest,
        applied: entries.len(),
    })
}

fn find_frame_pair_by_keys(
    tree: &PoseTree,
    parent_key: u64,
    child_key: u64,
) -> Result<(FrameId, FrameId), WireError> {
    let mut parent_id = None;
    let mut child_id = None;
    tree.for_each_frame(|id, key, _| {
        if key.0 == parent_key {
            parent_id = Some(id);
        }
        if key.0 == child_key {
            child_id = Some(id);
        }
    });
    let parent = parent_id.ok_or(PoseTreeError::UnknownFrame)?;
    let child = child_id.ok_or(PoseTreeError::UnknownFrame)?;
    Ok((parent, child))
}

fn apply_removals(
    tree: &PoseTree,
    removals: RecordSlice<'_, TfRemoveEdge>,
) -> Result<ApplyReport, WireError> {
    if removals.len() > 1 {
        for removal in removals.iter() {
            find_frame_pair_by_keys(tree, removal.parent_key, removal.child_key)?;
        }
    }
    for removal in removals.iter() {
        let (parent, child) = find_frame_pair_by_keys(tree, removal.parent_key, removal.child_key)?;
        tree.remove_edge(parent, child)?;
    }
    Ok(ApplyReport {
        kind: PacketKind::RemoveEdgeBatch,
        applied: removals.len(),
    })
}

/// Validates a `DPT1` wire buffer and applies its batch of transforms, frame names, or
/// edge removals to `tree` with zero runtime heap allocations.
///
/// Packet framing, pose validity, and frame-name validation run upfront before any mutation of
/// `tree`. However, multi-record application is non-transactional with respect to tree-level
/// errors (`CycleDetected`, `EdgeKindMismatch`, `TimestampTooOld`, `CapacityExceeded`,
/// `DisconnectedFrames`, or `KeyCollision`): if a later record fails, earlier records in the
/// batch remain applied.
pub fn apply_wire_bytes(tree: &PoseTree, bytes: &[u8]) -> Result<ApplyReport, WireError> {
    match decode_packet(bytes)? {
        DecodedPacket::DynamicBatch(samples) => {
            apply_samples(tree, PacketKind::DynamicBatch, samples, true)
        }
        DecodedPacket::StaticBatch(samples) => {
            apply_samples(tree, PacketKind::StaticBatch, samples, false)
        }
        DecodedPacket::FrameManifest(entries) => apply_manifest(tree, entries),
        DecodedPacket::RemoveEdgeBatch(removals) => apply_removals(tree, removals),
    }
}
