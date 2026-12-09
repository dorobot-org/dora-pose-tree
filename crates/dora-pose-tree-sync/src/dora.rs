//! Zero-dependency Dora dataflow wire buffer helpers for [`dora_pose_tree::PoseTree`].
//!
//! Designed for two idiomatic Dora node publishing patterns without runtime heap allocations:
//! 1. **Direct zero-copy output-sample writing (`allocate_data_sample` pattern):**
//!    stage transforms into [`TfPublisherBuffer`], query the exact encoded byte length via
//!    [`TfPublisherBuffer::dynamic_byte_len`] (or `static_byte_len` / `manifest_byte_len` /
//!    `remove_byte_len`), allocate the Dora Arrow/SHM output sample, and serialize directly
//!    into `&mut [u8]` with [`TfPublisherBuffer::write_dynamic_into`] (or `write_static_into`,
//!    `write_manifest_into`, `write_remove_into`).
//! 2. **Reusable preallocated scratch buffer:** encode directly into [`TfPublisherBuffer`]'s
//!    internal byte buffer via [`TfPublisherBuffer::encode_dynamic`] / [`TfPublisherBuffer::finish_dynamic`]
//!    and borrow `&[u8]` for `send_output_bytes`.

use dora_pose_tree::{FrameKey, PoseTree};
use dora_pose_tree_wire::{
    apply_wire_bytes, encode_dynamic_batch, encode_manifest, encode_remove_batch,
    encode_static_batch, encoded_size, ApplyReport, PacketKind, TfFrameEntry, TfRemoveEdge,
    TfWireSample, WireError,
};

const DEFAULT_DYNAMIC_CAP: usize = 32;
const DEFAULT_STATIC_CAP: usize = 64;
const DEFAULT_MANIFEST_CAP: usize = 256;
const DEFAULT_REMOVE_CAP: usize = 32;

/// Reusable preallocated staging and wire-encoding buffer for Dora `tf` / `tf_static` outputs.
#[derive(Debug, Clone)]
pub struct TfPublisherBuffer {
    dynamic_samples: Vec<TfWireSample>,
    static_samples: Vec<TfWireSample>,
    manifest_entries: Vec<TfFrameEntry>,
    remove_edges: Vec<TfRemoveEdge>,
    scratch: Vec<u8>,
}

impl Default for TfPublisherBuffer {
    fn default() -> Self {
        Self::with_capacities(
            DEFAULT_DYNAMIC_CAP,
            DEFAULT_STATIC_CAP,
            DEFAULT_MANIFEST_CAP,
            DEFAULT_REMOVE_CAP,
            encoded_size(PacketKind::FrameManifest, DEFAULT_MANIFEST_CAP),
        )
    }
}

impl TfPublisherBuffer {
    /// Creates a [`TfPublisherBuffer`] with default preallocated capacities (~25 KiB total).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`TfPublisherBuffer`] with preallocated scratch byte capacity `byte_cap`.
    pub fn with_byte_capacity(byte_cap: usize) -> Self {
        Self::with_capacities(
            DEFAULT_DYNAMIC_CAP,
            DEFAULT_STATIC_CAP,
            DEFAULT_MANIFEST_CAP,
            DEFAULT_REMOVE_CAP,
            byte_cap,
        )
    }

    /// Creates a [`TfPublisherBuffer`] with explicit upfront capacities for every packet kind
    /// and the internal scratch byte buffer.
    pub fn with_capacities(
        dynamic_cap: usize,
        static_cap: usize,
        manifest_cap: usize,
        remove_cap: usize,
        byte_cap: usize,
    ) -> Self {
        Self {
            dynamic_samples: Vec::with_capacity(dynamic_cap),
            static_samples: Vec::with_capacity(static_cap),
            manifest_entries: Vec::with_capacity(manifest_cap),
            remove_edges: Vec::with_capacity(remove_cap),
            scratch: vec![0u8; byte_cap],
        }
    }

    /// Returns the capacity (in bytes) of the internal reusable output byte buffer.
    pub fn byte_capacity(&self) -> usize {
        self.scratch.capacity()
    }

    /// Clears all staged dynamic, static, manifest, and removal records without freeing capacity.
    pub fn clear_all(&mut self) {
        self.dynamic_samples.clear();
        self.static_samples.clear();
        self.manifest_entries.clear();
        self.remove_edges.clear();
    }

    // -------------------------------------------------------------------------
    // Dynamic batch staging
    // -------------------------------------------------------------------------

    /// Clears staged dynamic samples without releasing allocated capacity.
    pub fn clear_dynamic(&mut self) {
        self.dynamic_samples.clear();
    }

    /// Appends one dynamic transform sample to the staged batch.
    pub fn push_dynamic(&mut self, sample: TfWireSample) {
        self.dynamic_samples.push(sample);
    }

    /// Appends a slice of dynamic transform samples to the staged batch.
    pub fn extend_dynamic(&mut self, samples: &[TfWireSample]) {
        self.dynamic_samples.extend_from_slice(samples);
    }

    /// Number of currently staged dynamic samples.
    pub fn dynamic_len(&self) -> usize {
        self.dynamic_samples.len()
    }

    /// Exact encoded `DPT1` byte length for the currently staged dynamic batch.
    pub fn dynamic_byte_len(&self) -> usize {
        encoded_size(PacketKind::DynamicBatch, self.dynamic_samples.len())
    }

    /// Returns a slice view of currently staged dynamic samples.
    pub fn dynamic_samples(&self) -> &[TfWireSample] {
        &self.dynamic_samples
    }

    /// Encodes the staged dynamic batch directly into caller-provided `out` (e.g., Dora
    /// `allocate_data_sample` payload slice), returning bytes written.
    pub fn write_dynamic_into(&self, out: &mut [u8]) -> Result<usize, WireError> {
        encode_dynamic_batch(&self.dynamic_samples, out)
    }

    /// Encodes the staged dynamic batch into the internal preallocated byte buffer and returns
    /// the written slice.
    pub fn finish_dynamic(&mut self) -> Result<&[u8], WireError> {
        let required = self.dynamic_byte_len();
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_dynamic_batch(&self.dynamic_samples, out)
        })
    }

    /// Encodes `samples` into the internal preallocated byte buffer without altering staged
    /// records, returning the written slice.
    pub fn encode_dynamic(&mut self, samples: &[TfWireSample]) -> Result<&[u8], WireError> {
        let required = encoded_size(PacketKind::DynamicBatch, samples.len());
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_dynamic_batch(samples, out)
        })
    }

    // -------------------------------------------------------------------------
    // Static batch staging
    // -------------------------------------------------------------------------

    /// Clears staged static samples without releasing allocated capacity.
    pub fn clear_static(&mut self) {
        self.static_samples.clear();
    }

    /// Appends one static transform sample to the staged batch.
    pub fn push_static(&mut self, sample: TfWireSample) {
        self.static_samples.push(sample);
    }

    /// Appends a slice of static transform samples to the staged batch.
    pub fn extend_static(&mut self, samples: &[TfWireSample]) {
        self.static_samples.extend_from_slice(samples);
    }

    /// Number of currently staged static samples.
    pub fn static_len(&self) -> usize {
        self.static_samples.len()
    }

    /// Exact encoded `DPT1` byte length for the currently staged static batch.
    pub fn static_byte_len(&self) -> usize {
        encoded_size(PacketKind::StaticBatch, self.static_samples.len())
    }

    /// Returns a slice view of currently staged static samples.
    pub fn static_samples(&self) -> &[TfWireSample] {
        &self.static_samples
    }

    /// Encodes the staged static batch directly into caller-provided `out`, returning bytes written.
    pub fn write_static_into(&self, out: &mut [u8]) -> Result<usize, WireError> {
        encode_static_batch(&self.static_samples, out)
    }

    /// Encodes the staged static batch into the internal preallocated byte buffer and returns
    /// the written slice.
    pub fn finish_static(&mut self) -> Result<&[u8], WireError> {
        let required = self.static_byte_len();
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_static_batch(&self.static_samples, out)
        })
    }

    /// Encodes `samples` as a `StaticBatch` into the internal preallocated byte buffer without
    /// altering staged records, returning the written slice.
    pub fn encode_static(&mut self, samples: &[TfWireSample]) -> Result<&[u8], WireError> {
        let required = encoded_size(PacketKind::StaticBatch, samples.len());
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_static_batch(samples, out)
        })
    }

    // -------------------------------------------------------------------------
    // Frame manifest staging
    // -------------------------------------------------------------------------

    /// Clears staged manifest entries without releasing allocated capacity.
    pub fn clear_manifest(&mut self) {
        self.manifest_entries.clear();
    }

    /// Appends a validated [`TfFrameEntry`] to the staged manifest batch.
    pub fn push_manifest(&mut self, entry: TfFrameEntry) {
        self.manifest_entries.push(entry);
    }

    /// Validates and appends a named frame to the staged manifest batch.
    pub fn push_manifest_name(&mut self, name: &str) -> Result<(), WireError> {
        self.manifest_entries.push(TfFrameEntry::from_name(name)?);
        Ok(())
    }

    /// Validates and appends an explicit `(key, name)` pair to the staged manifest batch.
    pub fn push_manifest_frame(&mut self, key: FrameKey, name: &str) -> Result<(), WireError> {
        self.manifest_entries
            .push(TfFrameEntry::from_key_and_name(key, name)?);
        Ok(())
    }

    /// Appends a slice of manifest entries to the staged manifest batch.
    pub fn extend_manifest(&mut self, entries: &[TfFrameEntry]) {
        self.manifest_entries.extend_from_slice(entries);
    }

    /// Replaces staged manifest entries with all named frames currently registered in `tree`.
    pub fn collect_manifest_from_tree(&mut self, tree: &PoseTree) -> Result<usize, WireError> {
        self.manifest_entries.clear();
        let mut first_err: Option<WireError> = None;
        tree.for_each_frame(|_, key, maybe_name| {
            if first_err.is_some() {
                return;
            }
            if let Some(name) = maybe_name {
                match TfFrameEntry::from_key_and_name(key, name) {
                    Ok(entry) => self.manifest_entries.push(entry),
                    Err(err) => first_err = Some(err),
                }
            }
        });
        if let Some(err) = first_err {
            self.manifest_entries.clear();
            return Err(err);
        }
        Ok(self.manifest_entries.len())
    }

    /// Number of currently staged manifest entries.
    pub fn manifest_len(&self) -> usize {
        self.manifest_entries.len()
    }

    /// Exact encoded `DPT1` byte length for the currently staged manifest batch.
    pub fn manifest_byte_len(&self) -> usize {
        encoded_size(PacketKind::FrameManifest, self.manifest_entries.len())
    }

    /// Returns a slice view of currently staged manifest entries.
    pub fn manifest_entries(&self) -> &[TfFrameEntry] {
        &self.manifest_entries
    }

    /// Encodes the staged manifest batch directly into caller-provided `out`, returning bytes written.
    pub fn write_manifest_into(&self, out: &mut [u8]) -> Result<usize, WireError> {
        encode_manifest(&self.manifest_entries, out)
    }

    /// Encodes the staged manifest batch into the internal preallocated byte buffer and returns
    /// the written slice.
    pub fn finish_manifest(&mut self) -> Result<&[u8], WireError> {
        let required = self.manifest_byte_len();
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_manifest(&self.manifest_entries, out)
        })
    }

    /// Encodes `entries` as a `FrameManifest` into the internal preallocated byte buffer without
    /// altering staged records, returning the written slice.
    pub fn encode_manifest(&mut self, entries: &[TfFrameEntry]) -> Result<&[u8], WireError> {
        let required = encoded_size(PacketKind::FrameManifest, entries.len());
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_manifest(entries, out)
        })
    }

    // -------------------------------------------------------------------------
    // Edge removal staging
    // -------------------------------------------------------------------------

    /// Clears staged edge removals without releasing allocated capacity.
    pub fn clear_remove(&mut self) {
        self.remove_edges.clear();
    }

    /// Appends an edge removal record to the staged removal batch.
    pub fn push_remove(&mut self, removal: TfRemoveEdge) {
        self.remove_edges.push(removal);
    }

    /// Appends a slice of edge removal records to the staged removal batch.
    pub fn extend_remove(&mut self, removals: &[TfRemoveEdge]) {
        self.remove_edges.extend_from_slice(removals);
    }

    /// Number of currently staged edge removals.
    pub fn remove_len(&self) -> usize {
        self.remove_edges.len()
    }

    /// Exact encoded `DPT1` byte length for the currently staged removal batch.
    pub fn remove_byte_len(&self) -> usize {
        encoded_size(PacketKind::RemoveEdgeBatch, self.remove_edges.len())
    }

    /// Returns a slice view of currently staged edge removals.
    pub fn remove_edges(&self) -> &[TfRemoveEdge] {
        &self.remove_edges
    }

    /// Encodes the staged removal batch directly into caller-provided `out`, returning bytes written.
    pub fn write_remove_into(&self, out: &mut [u8]) -> Result<usize, WireError> {
        encode_remove_batch(&self.remove_edges, out)
    }

    /// Encodes the staged removal batch into the internal preallocated byte buffer and returns
    /// the written slice.
    pub fn finish_remove(&mut self) -> Result<&[u8], WireError> {
        let required = self.remove_byte_len();
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_remove_batch(&self.remove_edges, out)
        })
    }

    /// Encodes `removals` as a `RemoveEdgeBatch` into the internal preallocated byte buffer without
    /// altering staged records, returning the written slice.
    pub fn encode_remove(&mut self, removals: &[TfRemoveEdge]) -> Result<&[u8], WireError> {
        let required = encoded_size(PacketKind::RemoveEdgeBatch, removals.len());
        Self::encode_into_scratch(&mut self.scratch, required, |out| {
            encode_remove_batch(removals, out)
        })
    }

    fn encode_into_scratch<F>(
        scratch: &mut Vec<u8>,
        required: usize,
        encode_fn: F,
    ) -> Result<&[u8], WireError>
    where
        F: FnOnce(&mut [u8]) -> Result<usize, WireError>,
    {
        if scratch.len() < required {
            scratch.resize(required, 0);
        }
        let written = encode_fn(&mut scratch[..required])?;
        Ok(&scratch[..written])
    }
}

/// Stateless helper writing a `DynamicBatch` directly into caller slice `out` (e.g., Dora
/// `allocate_data_sample` buffer).
pub fn encode_dynamic_into(samples: &[TfWireSample], out: &mut [u8]) -> Result<usize, WireError> {
    encode_dynamic_batch(samples, out)
}

/// Stateless helper writing a `StaticBatch` directly into caller slice `out`.
pub fn encode_static_into(samples: &[TfWireSample], out: &mut [u8]) -> Result<usize, WireError> {
    encode_static_batch(samples, out)
}

/// Stateless helper writing a `FrameManifest` directly into caller slice `out`.
pub fn encode_manifest_into(entries: &[TfFrameEntry], out: &mut [u8]) -> Result<usize, WireError> {
    encode_manifest(entries, out)
}

/// Stateless helper writing a `RemoveEdgeBatch` directly into caller slice `out`.
pub fn encode_remove_into(removals: &[TfRemoveEdge], out: &mut [u8]) -> Result<usize, WireError> {
    encode_remove_batch(removals, out)
}

/// Applies an incoming `DPT1` wire payload from a Dora `tf` / `tf_static` input port to `tree`
/// with zero runtime heap allocations.
///
/// Packet framing, pose validity, and frame-name validation run upfront before any mutation of
/// `tree`. However, multi-record application is non-transactional with respect to tree-level
/// errors (`CycleDetected`, `EdgeKindMismatch`, `TimestampTooOld`, `CapacityExceeded`,
/// `DisconnectedFrames`, or `KeyCollision`): if a later record fails, earlier records in the
/// batch remain applied.
pub fn apply_tf_bytes(tree: &PoseTree, bytes: &[u8]) -> Result<ApplyReport, WireError> {
    apply_wire_bytes(tree, bytes)
}
