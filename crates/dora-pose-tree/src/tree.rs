use parking_lot::RwLock;

use crate::config::{PoseTreeConfig, QueryMode, QueryOptions};
use crate::error::PoseTreeError;
use crate::frame::{FrameId, FrameKey, MAX_FRAME_NAME_LEN};
use crate::math::Pose3;
use crate::storage::{FrameSnapshotEntry, PoseTreeArena};

const FOR_EACH_CHUNK_LEN: usize = 64;

/// Thread-safe, zero-runtime-allocation, time-indexed SE(3) transform forest.
pub struct PoseTree {
    inner: RwLock<PoseTreeArena>,
}

impl PoseTree {
    /// Preallocates the entire arena upfront according to `config`.
    pub fn new(config: PoseTreeConfig) -> Self {
        Self {
            inner: RwLock::new(PoseTreeArena::new(config)),
        }
    }

    /// Looks up a registered frame by `name` or registers a new one (or names an existing placeholder).
    pub fn find_or_create_frame(&self, name: &str) -> Result<FrameId, PoseTreeError> {
        PoseTreeArena::validate_frame_name(name)?;
        {
            let guard = self.inner.read();
            if let Some(res) = guard.find_named_fast(name) {
                return res;
            }
        }
        self.inner.write().find_or_create_frame(name)
    }

    /// Looks up an already-named frame by `name`.
    pub fn find_frame(&self, name: &str) -> Option<FrameId> {
        self.inner.read().find_frame(name)
    }

    /// Looks up a frame by `key` or allocates an unnamed placeholder frame.
    pub fn find_or_create_frame_by_key(&self, key: FrameKey) -> Result<FrameId, PoseTreeError> {
        {
            let guard = self.inner.read();
            if let Some(id) = guard.find_by_key_fast(key) {
                return Ok(id);
            }
        }
        self.inner.write().find_or_create_frame_by_key(key)
    }

    /// Associates a UTF-8 `name` with `key`, naming placeholder frames in place or checking collisions.
    pub fn register_frame_name(&self, key: FrameKey, name: &str) -> Result<FrameId, PoseTreeError> {
        PoseTreeArena::validate_frame_name(name)?;
        if FrameKey::from_name(name) != key {
            return Err(PoseTreeError::KeyCollision);
        }
        {
            let guard = self.inner.read();
            if let Some(res) = guard.find_named_fast(name) {
                return res;
            }
        }
        self.inner.write().register_frame_name(key, name)
    }

    /// Returns the 64-bit `FrameKey` for a registered `FrameId`.
    pub fn frame_key(&self, id: FrameId) -> Option<FrameKey> {
        self.inner.read().frame_key(id)
    }

    /// Copies the UTF-8 name of `id` into `buf` and returns its byte length, or `None` if unknown or unnamed.
    pub fn frame_name(&self, id: FrameId, buf: &mut [u8; MAX_FRAME_NAME_LEN]) -> Option<usize> {
        self.inner.read().frame_name(id, buf)
    }

    /// Records a timestamped dynamic transform `T_parent_child` (`p_parent = T_parent_child * p_child`).
    pub fn set(
        &self,
        parent: FrameId,
        child: FrameId,
        stamp_ns: i64,
        pose: Pose3,
    ) -> Result<u64, PoseTreeError> {
        self.inner
            .write()
            .set_dynamic(parent, child, stamp_ns, pose)
    }

    /// Records or hot-reloads a time-invariant static transform `T_parent_child`.
    pub fn set_static(
        &self,
        parent: FrameId,
        child: FrameId,
        pose: Pose3,
    ) -> Result<u64, PoseTreeError> {
        self.inner.write().set_static(parent, child, pose)
    }

    #[cfg(feature = "yaml")]
    pub(crate) fn set_static_batch_named(
        &self,
        entries: &[(&str, &str, Pose3)],
    ) -> Result<Vec<(FrameId, FrameId)>, PoseTreeError> {
        self.inner.write().set_static_batch_named(entries)
    }

    /// Soft-tombstones the active edge between `a` and `b` at a newly bumped version.
    pub fn remove_edge(&self, a: FrameId, b: FrameId) -> Result<u64, PoseTreeError> {
        self.inner.write().remove_edge(a, b)
    }

    /// Returns the monotonically increasing mutation version of the tree.
    pub fn current_version(&self) -> u64 {
        self.inner.read().current_version()
    }

    /// Resolves `T_target_source` (`p_target = T_target_source * p_source`) at `stamp_ns` and current version.
    pub fn get(
        &self,
        target: FrameId,
        source: FrameId,
        stamp_ns: i64,
        opts: QueryOptions,
    ) -> Result<Pose3, PoseTreeError> {
        let guard = self.inner.read();
        guard.query_at_version(target, source, stamp_ns, guard.current_version(), opts)
    }

    /// Resolves `T_target_source` evaluated strictly against snapshot `version`.
    pub fn get_at_version(
        &self,
        target: FrameId,
        source: FrameId,
        stamp_ns: i64,
        version: u64,
        opts: QueryOptions,
    ) -> Result<Pose3, PoseTreeError> {
        self.inner
            .read()
            .query_at_version(target, source, stamp_ns, version, opts)
    }

    /// Resolves `T_target_source` using the newest available sample on every dynamic edge.
    pub fn get_latest(&self, target: FrameId, source: FrameId) -> Result<Pose3, PoseTreeError> {
        self.get(
            target,
            source,
            0,
            QueryOptions {
                mode: QueryMode::Latest,
                max_extrapolation_ns: None,
            },
        )
    }

    /// Transforms `points` in place from `source` coordinates into `target` coordinates (`f64`).
    pub fn transform_points_f64(
        &self,
        target: FrameId,
        source: FrameId,
        stamp_ns: i64,
        opts: QueryOptions,
        points: &mut [[f64; 3]],
    ) -> Result<(), PoseTreeError> {
        let pose = self.get(target, source, stamp_ns, opts)?;
        if target == source || points.is_empty() {
            return Ok(());
        }
        let m = pose.to_matrix4();
        let [r00, r01, r02, tx] = m[0];
        let [r10, r11, r12, ty] = m[1];
        let [r20, r21, r22, tz] = m[2];
        for p in points {
            let [x, y, z] = *p;
            p[0] = r00 * x + r01 * y + r02 * z + tx;
            p[1] = r10 * x + r11 * y + r12 * z + ty;
            p[2] = r20 * x + r21 * y + r22 * z + tz;
        }
        Ok(())
    }

    /// Transforms `points` in place from `source` coordinates into `target` coordinates (`f32`).
    pub fn transform_points_f32(
        &self,
        target: FrameId,
        source: FrameId,
        stamp_ns: i64,
        opts: QueryOptions,
        points: &mut [[f32; 3]],
    ) -> Result<(), PoseTreeError> {
        let pose = self.get(target, source, stamp_ns, opts)?;
        if target == source || points.is_empty() {
            return Ok(());
        }
        let m = pose.to_matrix4();
        let [r00, r01, r02, tx] = m[0];
        let [r10, r11, r12, ty] = m[1];
        let [r20, r21, r22, tz] = m[2];
        for p in points {
            let x = p[0] as f64;
            let y = p[1] as f64;
            let z = p[2] as f64;
            p[0] = (r00 * x + r01 * y + r02 * z + tx) as f32;
            p[1] = (r10 * x + r11 * y + r12 * z + ty) as f32;
            p[2] = (r20 * x + r21 * y + r22 * z + tz) as f32;
        }
        Ok(())
    }

    /// Visits registered frames in ID order without holding the internal lock during callback `f`.
    pub fn for_each_frame<F: FnMut(FrameId, FrameKey, Option<&str>)>(&self, mut f: F) {
        let limit = self.inner.read().num_frames();
        let mut offset = 0usize;
        let mut chunk = [FrameSnapshotEntry::EMPTY; FOR_EACH_CHUNK_LEN];

        while offset < limit {
            let (count, _) = self
                .inner
                .read()
                .copy_frame_chunk(offset, limit, &mut chunk);
            if count == 0 {
                break;
            }
            for entry in &chunk[..count] {
                f(entry.id, entry.key, entry.name_str());
            }
            offset += count;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_posetree_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PoseTree>();
    }
}
