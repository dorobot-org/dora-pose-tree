/// Maximum number of edge hops permitted along a transform path between two frames.
pub const MAX_CHAIN_DEPTH: usize = 64;

/// Configuration for preallocating a fixed-capacity [`crate::PoseTree`] arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoseTreeConfig {
    /// Maximum number of frames that can be registered in the tree.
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

impl Default for PoseTreeConfig {
    fn default() -> Self {
        Self {
            max_frames: 256,
            max_static_edges: 256,
            max_static_history: 8,
            max_dynamic_edges: 32,
            max_samples_per_edge: 1024,
            default_max_extrapolation_ns: 0,
        }
    }
}

/// Temporal sampling policy applied when querying dynamic edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueryMode {
    /// Linearly interpolate translation and SLERP rotation between bracketing samples.
    #[default]
    Interpolate,
    /// Pick the sample whose timestamp is closest to the query timestamp.
    Nearest,
    /// Pick the newest sample with timestamp `<= stamp_ns`.
    Previous,
    /// Pick the newest available sample regardless of `stamp_ns`.
    Latest,
}

/// Per-query options controlling temporal interpolation and extrapolation bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueryOptions {
    /// Sampling mode applied to dynamic edges along the path.
    pub mode: QueryMode,
    /// Optional override for allowed extrapolation beyond `[oldest, newest]` in nanoseconds.
    /// `None` uses [`PoseTreeConfig::default_max_extrapolation_ns`].
    pub max_extrapolation_ns: Option<i64>,
}
