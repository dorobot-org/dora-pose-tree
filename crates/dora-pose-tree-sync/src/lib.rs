//! Cross-process transform synchronization helpers for [`dora_pose_tree::PoseTree`].
//!
//! By default, only zero-dependency Dora dataflow wire-buffer helpers ([`dora`]) are enabled so
//! workspace builds stay free of Zenoh and Tokio unless `--features zenoh` is requested.

pub mod dora;
#[cfg(feature = "zenoh")]
pub mod zenoh_sync;

pub use dora::{
    apply_tf_bytes, encode_dynamic_into, encode_manifest_into, encode_remove_into,
    encode_static_into, TfPublisherBuffer,
};
pub use dora_pose_tree_wire::{
    apply_wire_bytes, encoded_size, ApplyReport, PacketKind, TfFrameEntry, TfRemoveEdge,
    TfWireSample, WireError,
};

#[cfg(feature = "zenoh")]
pub use zenoh_sync::{
    dynamic_key_expr, manifest_key_expr, manifest_wildcard_key_expr, open_zenoh_session,
    remove_key_expr, static_edge_key_expr, static_wildcard_key_expr, validate_robot_id,
    IntoFrameKey, ZenohTfConfig, ZenohTfError, ZenohTfMode, ZenohTfPublisher,
    ZenohTfPublisherBuilder, ZenohTfSubscriber, ZenohTfSubscriberBuilder,
};
