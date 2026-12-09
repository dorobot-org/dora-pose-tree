//! Zero-copy `DPT1` binary wire protocol codec for [`dora_pose_tree::PoseTree`].

#[cfg(not(target_endian = "little"))]
compile_error!("dora-pose-tree-wire requires a little-endian target");

pub mod codec;
pub mod packet;

pub use codec::{
    apply_wire_bytes, decode_dynamic_batch, decode_header, decode_manifest, decode_packet,
    decode_remove_batch, decode_static_batch, encode_dynamic_batch, encode_manifest,
    encode_remove_batch, encode_static_batch, encoded_size, ApplyReport, DecodedPacket, RecordIter,
    RecordSlice,
};
pub use packet::{
    PacketKind, TfFrameEntry, TfPacketHeader, TfRemoveEdge, TfWireSample, WireError, DPT1_MAGIC,
    DPT1_VERSION,
};
