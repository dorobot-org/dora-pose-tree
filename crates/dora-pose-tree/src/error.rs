use core::fmt;

/// Errors returned by `dora-pose-tree` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseTreeError {
    /// Referenced frame ID or name is not registered in the tree.
    UnknownFrame,
    /// No path connects the target and source frames at the requested version.
    DisconnectedFrames,
    /// Adding the requested edge would introduce a cycle into the forest.
    CycleDetected,
    /// Pose contains non-finite values or a near-zero quaternion.
    InvalidPose,
    /// Frame name is empty, exceeds `MAX_FRAME_NAME_LEN`, or is otherwise invalid.
    InvalidFrameName,
    /// Two distinct frame names produced the same 64-bit `FrameKey` hash.
    KeyCollision,
    /// Attempted to write a dynamic sample to a static edge or vice versa.
    EdgeKindMismatch,
    /// Query timestamp precedes the oldest buffered sample beyond allowed extrapolation.
    ExtrapolationPast { delta_ns: i64 },
    /// Query timestamp follows the newest buffered sample beyond allowed extrapolation.
    ExtrapolationFuture { delta_ns: i64 },
    /// Edge exists but currently holds no samples at the queried version.
    EmptyEdge,
    /// Sample timestamp predates the oldest entry in a full dynamic ring buffer.
    TimestampTooOld,
    /// Fixed arena capacity for frames, edges, or samples has been exhausted.
    CapacityExceeded,
    /// Path between target and source frames exceeds `MAX_CHAIN_DEPTH`.
    ChainTooDeep,
}

impl fmt::Display for PoseTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFrame => write!(f, "unknown frame"),
            Self::DisconnectedFrames => write!(f, "frames are disconnected"),
            Self::CycleDetected => write!(f, "edge would introduce a cycle"),
            Self::InvalidPose => write!(f, "invalid pose (non-finite or degenerate quaternion)"),
            Self::InvalidFrameName => write!(f, "invalid frame name"),
            Self::KeyCollision => write!(f, "frame key hash collision"),
            Self::EdgeKindMismatch => write!(f, "edge kind mismatch (static vs dynamic)"),
            Self::ExtrapolationPast { delta_ns } => {
                write!(f, "query timestamp precedes oldest sample by {delta_ns} ns")
            }
            Self::ExtrapolationFuture { delta_ns } => {
                write!(f, "query timestamp follows newest sample by {delta_ns} ns")
            }
            Self::EmptyEdge => write!(f, "edge has no samples"),
            Self::TimestampTooOld => write!(f, "timestamp predates full ring buffer"),
            Self::CapacityExceeded => write!(f, "pose tree capacity exceeded"),
            Self::ChainTooDeep => write!(f, "transform chain exceeds maximum depth"),
        }
    }
}

impl std::error::Error for PoseTreeError {}
