use crate::config::{PoseTreeConfig, QueryMode, QueryOptions, MAX_CHAIN_DEPTH};
use crate::error::PoseTreeError;
use crate::frame::{FrameId, FrameKey, MAX_FRAME_NAME_LEN};
use crate::math::Pose3;

pub(crate) const NONE_IDX: u32 = u32::MAX;

#[cfg(feature = "yaml")]
#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeKind {
    Static,
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeState {
    Free,
    Active,
    Tombstoned,
}

#[derive(Clone, Copy)]
pub(crate) struct FrameSlot {
    pub key: FrameKey,
    pub name_len: u8,
    pub name: [u8; MAX_FRAME_NAME_LEN],
    pub adj_head: u32,
}

impl FrameSlot {
    const EMPTY: Self = Self {
        key: FrameKey(0),
        name_len: 0,
        name: [0; MAX_FRAME_NAME_LEN],
        adj_head: NONE_IDX,
    };

    #[inline]
    pub fn matches_name(&self, name: &str) -> bool {
        self.name_len as usize == name.len()
            && &self.name[..self.name_len as usize] == name.as_bytes()
    }

    #[inline]
    pub fn set_name(&mut self, name: &str) {
        let bytes = name.as_bytes();
        self.name[..bytes.len()].copy_from_slice(bytes);
        self.name_len = bytes.len() as u8;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FrameSnapshotEntry {
    pub id: FrameId,
    pub key: FrameKey,
    pub name_len: u8,
    pub name: [u8; MAX_FRAME_NAME_LEN],
}

impl FrameSnapshotEntry {
    pub const EMPTY: Self = Self {
        id: FrameId(0),
        key: FrameKey(0),
        name_len: 0,
        name: [0; MAX_FRAME_NAME_LEN],
    };

    #[inline]
    pub fn name_str(&self) -> Option<&str> {
        if self.name_len == 0 {
            None
        } else {
            core::str::from_utf8(&self.name[..self.name_len as usize]).ok()
        }
    }
}

#[derive(Clone, Copy)]
struct StaticSample {
    version: u64,
    pose: Pose3,
}

#[derive(Clone, Copy)]
struct DynamicSample {
    stamp_ns: i64,
    version: u64,
    pose: Pose3,
}

#[derive(Clone, Copy)]
struct EdgeSlot {
    state: EdgeState,
    kind: EdgeKind,
    parent: FrameId,
    child: FrameId,
    created_version: u64,
    deleted_version: Option<u64>,
    prev_parent: u32,
    next_parent: u32,
    prev_child: u32,
    next_child: u32,
    ring_head: usize,
    ring_len: usize,
    max_sample_version: u64,
}

impl EdgeSlot {
    const fn new(kind: EdgeKind) -> Self {
        Self {
            state: EdgeState::Free,
            kind,
            parent: FrameId(0),
            child: FrameId(0),
            created_version: 0,
            deleted_version: None,
            prev_parent: NONE_IDX,
            next_parent: NONE_IDX,
            prev_child: NONE_IDX,
            next_child: NONE_IDX,
            ring_head: 0,
            ring_len: 0,
            max_sample_version: 0,
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.state == EdgeState::Active
    }

    #[inline]
    fn is_visible_at(&self, version: u64) -> bool {
        self.state != EdgeState::Free
            && self.created_version <= version
            && self.deleted_version.is_none_or(|del| version < del)
    }

    #[inline]
    fn connects(&self, a: FrameId, b: FrameId) -> bool {
        (self.parent == a && self.child == b) || (self.parent == b && self.child == a)
    }
}

#[derive(Clone, Copy)]
struct PathStep {
    frame: FrameId,
    incoming_edge: u32,
    adj_cursor: u32,
}

enum PathSearchResult {
    Found(usize),
    NotFound,
    HitDepthLimit,
    TooDeep,
}

/// Preallocated arena backing [`crate::PoseTree`].
pub(crate) struct PoseTreeArena {
    pub config: PoseTreeConfig,
    version: u64,
    frames: Vec<FrameSlot>,
    num_frames: usize,
    hash_table: Vec<u32>,
    table_mask: usize,
    edges: Vec<EdgeSlot>,
    static_samples: Vec<StaticSample>,
    dynamic_samples: Vec<DynamicSample>,
    bfs_queue: Vec<u32>,
    visited_gen: Vec<u64>,
    visit_gen: u64,
}

impl PoseTreeArena {
    pub fn new(config: PoseTreeConfig) -> Self {
        let table_cap = config
            .max_frames
            .saturating_mul(2)
            .max(4)
            .next_power_of_two();
        let total_edges = config
            .max_static_edges
            .saturating_add(config.max_dynamic_edges);

        let mut edges = Vec::with_capacity(total_edges);
        edges.resize(config.max_static_edges, EdgeSlot::new(EdgeKind::Static));
        edges.resize(total_edges, EdgeSlot::new(EdgeKind::Dynamic));

        let static_len = config
            .max_static_edges
            .saturating_mul(config.max_static_history);
        let dynamic_len = config
            .max_dynamic_edges
            .saturating_mul(config.max_samples_per_edge);

        Self {
            config,
            version: 0,
            frames: vec![FrameSlot::EMPTY; config.max_frames],
            num_frames: 0,
            hash_table: vec![NONE_IDX; table_cap],
            table_mask: table_cap - 1,
            edges,
            static_samples: vec![
                StaticSample {
                    version: 0,
                    pose: Pose3::identity(),
                };
                static_len
            ],
            dynamic_samples: vec![
                DynamicSample {
                    stamp_ns: 0,
                    version: 0,
                    pose: Pose3::identity(),
                };
                dynamic_len
            ],
            bfs_queue: vec![0; config.max_frames],
            visited_gen: vec![0; config.max_frames],
            visit_gen: 0,
        }
    }

    #[inline]
    pub fn current_version(&self) -> u64 {
        self.version
    }

    #[inline]
    pub fn num_frames(&self) -> usize {
        self.num_frames
    }

    #[inline]
    pub fn validate_frame_name(name: &str) -> Result<(), PoseTreeError> {
        if name.is_empty() || name.len() > MAX_FRAME_NAME_LEN || name.as_bytes().contains(&0) {
            return Err(PoseTreeError::InvalidFrameName);
        }
        Ok(())
    }

    #[inline]
    fn valid_frame(&self, id: FrameId) -> bool {
        (id.0 as usize) < self.num_frames
    }

    #[inline]
    fn lookup_key(&self, key: FrameKey) -> Result<FrameId, usize> {
        let mut idx = (mix64(key.0) as usize) & self.table_mask;
        loop {
            let entry = self.hash_table[idx];
            if entry == NONE_IDX {
                return Err(idx);
            }
            if self.frames[entry as usize].key == key {
                return Ok(FrameId(entry));
            }
            idx = (idx + 1) & self.table_mask;
        }
    }

    #[inline]
    pub fn find_frame(&self, name: &str) -> Option<FrameId> {
        if Self::validate_frame_name(name).is_err() {
            return None;
        }
        let key = FrameKey::from_name(name);
        let id = self.lookup_key(key).ok()?;
        if self.frames[id.0 as usize].matches_name(name) {
            Some(id)
        } else {
            None
        }
    }

    #[inline]
    pub fn find_named_fast(&self, name: &str) -> Option<Result<FrameId, PoseTreeError>> {
        let key = FrameKey::from_name(name);
        let id = self.lookup_key(key).ok()?;
        let slot = &self.frames[id.0 as usize];
        if slot.name_len == 0 {
            None
        } else if slot.matches_name(name) {
            Some(Ok(id))
        } else {
            Some(Err(PoseTreeError::KeyCollision))
        }
    }

    #[inline]
    pub fn find_by_key_fast(&self, key: FrameKey) -> Option<FrameId> {
        self.lookup_key(key).ok()
    }

    pub fn find_or_create_frame(&mut self, name: &str) -> Result<FrameId, PoseTreeError> {
        Self::validate_frame_name(name)?;
        let key = FrameKey::from_name(name);
        self.upsert_named_frame(key, name)
    }

    pub fn find_or_create_frame_by_key(&mut self, key: FrameKey) -> Result<FrameId, PoseTreeError> {
        match self.lookup_key(key) {
            Ok(id) => Ok(id),
            Err(table_slot) => self.alloc_frame(key, None, table_slot),
        }
    }

    pub fn register_frame_name(
        &mut self,
        key: FrameKey,
        name: &str,
    ) -> Result<FrameId, PoseTreeError> {
        Self::validate_frame_name(name)?;
        if FrameKey::from_name(name) != key {
            return Err(PoseTreeError::KeyCollision);
        }
        self.upsert_named_frame(key, name)
    }

    fn upsert_named_frame(&mut self, key: FrameKey, name: &str) -> Result<FrameId, PoseTreeError> {
        match self.lookup_key(key) {
            Ok(id) => {
                let slot = &mut self.frames[id.0 as usize];
                if slot.name_len == 0 {
                    slot.set_name(name);
                    Ok(id)
                } else if slot.matches_name(name) {
                    Ok(id)
                } else {
                    Err(PoseTreeError::KeyCollision)
                }
            }
            Err(table_slot) => self.alloc_frame(key, Some(name), table_slot),
        }
    }

    fn alloc_frame(
        &mut self,
        key: FrameKey,
        name: Option<&str>,
        table_slot: usize,
    ) -> Result<FrameId, PoseTreeError> {
        if self.num_frames >= self.config.max_frames || self.num_frames >= u32::MAX as usize {
            return Err(PoseTreeError::CapacityExceeded);
        }
        let idx = self.num_frames;
        self.num_frames += 1;

        let slot = &mut self.frames[idx];
        slot.key = key;
        slot.name_len = 0;
        slot.adj_head = NONE_IDX;
        if let Some(n) = name {
            slot.set_name(n);
        }
        self.hash_table[table_slot] = idx as u32;
        Ok(FrameId(idx as u32))
    }

    #[inline]
    pub fn frame_key(&self, id: FrameId) -> Option<FrameKey> {
        if self.valid_frame(id) {
            Some(self.frames[id.0 as usize].key)
        } else {
            None
        }
    }

    #[inline]
    pub fn frame_name(&self, id: FrameId, buf: &mut [u8; MAX_FRAME_NAME_LEN]) -> Option<usize> {
        if !self.valid_frame(id) {
            return None;
        }
        let slot = &self.frames[id.0 as usize];
        if slot.name_len == 0 {
            return None;
        }
        let len = slot.name_len as usize;
        buf[..len].copy_from_slice(&slot.name[..len]);
        Some(len)
    }

    pub fn copy_frame_chunk(
        &self,
        offset: usize,
        limit: usize,
        out: &mut [FrameSnapshotEntry],
    ) -> (usize, usize) {
        let total = self.num_frames;
        let end = total.min(limit).min(offset.saturating_add(out.len()));
        if offset >= end {
            return (0, total);
        }
        let count = end - offset;
        for (dst, idx) in out[..count].iter_mut().zip(offset..end) {
            let slot = &self.frames[idx];
            dst.id = FrameId(idx as u32);
            dst.key = slot.key;
            dst.name_len = slot.name_len;
            if slot.name_len > 0 {
                let len = slot.name_len as usize;
                dst.name[..len].copy_from_slice(&slot.name[..len]);
            }
        }
        (count, total)
    }

    fn find_active_edge(&self, a: FrameId, b: FrameId) -> Option<usize> {
        let mut cursor = self.frames[a.0 as usize].adj_head;
        while cursor != NONE_IDX {
            let e = &self.edges[cursor as usize];
            if e.is_active() && e.connects(a, b) {
                return Some(cursor as usize);
            }
            cursor = if e.parent == a {
                e.next_parent
            } else {
                e.next_child
            };
        }
        None
    }

    fn are_connected_active(&mut self, a: FrameId, b: FrameId) -> bool {
        if a == b {
            return true;
        }
        self.visit_gen = self.visit_gen.wrapping_add(1);
        if self.visit_gen == 0 {
            self.visited_gen.fill(0);
            self.visit_gen = 1;
        }
        let gen = self.visit_gen;

        self.bfs_queue[0] = a.0;
        self.visited_gen[a.0 as usize] = gen;
        let mut head = 0usize;
        let mut tail = 1usize;

        while head < tail {
            let curr = FrameId(self.bfs_queue[head]);
            head += 1;

            let mut cursor = self.frames[curr.0 as usize].adj_head;
            while cursor != NONE_IDX {
                let e = &self.edges[cursor as usize];
                let (other, next) = if e.parent == curr {
                    (e.child, e.next_parent)
                } else {
                    (e.parent, e.next_child)
                };
                if e.is_active() {
                    if other == b {
                        return true;
                    }
                    if self.visited_gen[other.0 as usize] != gen {
                        self.visited_gen[other.0 as usize] = gen;
                        self.bfs_queue[tail] = other.0;
                        tail += 1;
                    }
                }
                cursor = next;
            }
        }
        false
    }

    fn adj_push_front(&mut self, frame: FrameId, edge_idx: u32, is_parent: bool) {
        let old_head = self.frames[frame.0 as usize].adj_head;
        self.frames[frame.0 as usize].adj_head = edge_idx;
        let e = &mut self.edges[edge_idx as usize];
        if is_parent {
            e.prev_parent = NONE_IDX;
            e.next_parent = old_head;
        } else {
            e.prev_child = NONE_IDX;
            e.next_child = old_head;
        }
        if old_head != NONE_IDX {
            let head_edge = &mut self.edges[old_head as usize];
            if head_edge.parent == frame {
                head_edge.prev_parent = edge_idx;
            } else {
                head_edge.prev_child = edge_idx;
            }
        }
    }

    fn adj_remove(&mut self, frame: FrameId, edge_idx: u32, is_parent: bool) {
        let (prev, next) = {
            let e = &self.edges[edge_idx as usize];
            if is_parent {
                (e.prev_parent, e.next_parent)
            } else {
                (e.prev_child, e.next_child)
            }
        };
        if prev != NONE_IDX {
            let prev_edge = &mut self.edges[prev as usize];
            if prev_edge.parent == frame {
                prev_edge.next_parent = next;
            } else {
                prev_edge.next_child = next;
            }
        } else {
            self.frames[frame.0 as usize].adj_head = next;
        }
        if next != NONE_IDX {
            let next_edge = &mut self.edges[next as usize];
            if next_edge.parent == frame {
                next_edge.prev_parent = prev;
            } else {
                next_edge.prev_child = prev;
            }
        }
        let e = &mut self.edges[edge_idx as usize];
        if is_parent {
            e.prev_parent = NONE_IDX;
            e.next_parent = NONE_IDX;
        } else {
            e.prev_child = NONE_IDX;
            e.next_child = NONE_IDX;
        }
    }

    fn find_slot_for_kind(&self, kind: EdgeKind) -> Result<usize, PoseTreeError> {
        let range = match kind {
            EdgeKind::Static => 0..self.config.max_static_edges,
            EdgeKind::Dynamic => {
                self.config.max_static_edges
                    ..self.config.max_static_edges + self.config.max_dynamic_edges
            }
        };
        let mut lru_idx: Option<usize> = None;
        let mut lru_deleted = u64::MAX;

        for idx in range {
            let e = &self.edges[idx];
            match e.state {
                EdgeState::Free => return Ok(idx),
                EdgeState::Tombstoned => {
                    let del_v = e.deleted_version.unwrap_or(0);
                    if lru_idx.is_none() || del_v < lru_deleted {
                        lru_deleted = del_v;
                        lru_idx = Some(idx);
                    }
                }
                EdgeState::Active => {}
            }
        }

        lru_idx.ok_or(PoseTreeError::CapacityExceeded)
    }

    fn activate_edge_slot(
        &mut self,
        slot_idx: usize,
        parent: FrameId,
        child: FrameId,
        created_version: u64,
    ) {
        if self.edges[slot_idx].state == EdgeState::Tombstoned {
            let old_parent = self.edges[slot_idx].parent;
            let old_child = self.edges[slot_idx].child;
            self.adj_remove(old_parent, slot_idx as u32, true);
            self.adj_remove(old_child, slot_idx as u32, false);
        }

        let e = &mut self.edges[slot_idx];
        e.state = EdgeState::Active;
        e.parent = parent;
        e.child = child;
        e.created_version = created_version;
        e.deleted_version = None;
        e.ring_head = 0;
        e.ring_len = 0;
        e.max_sample_version = 0;

        self.adj_push_front(parent, slot_idx as u32, true);
        self.adj_push_front(child, slot_idx as u32, false);
    }

    pub fn set_static(
        &mut self,
        parent: FrameId,
        child: FrameId,
        pose: Pose3,
    ) -> Result<u64, PoseTreeError> {
        if !self.valid_frame(parent) || !self.valid_frame(child) {
            return Err(PoseTreeError::UnknownFrame);
        }
        let pose = Pose3::new(pose.translation, pose.rotation)?;
        if parent == child {
            return Err(PoseTreeError::CycleDetected);
        }

        if let Some(edge_idx) = self.find_active_edge(parent, child) {
            let e = &self.edges[edge_idx];
            if e.kind != EdgeKind::Static {
                return Err(PoseTreeError::EdgeKindMismatch);
            }
            if self.config.max_static_history == 0 {
                return Err(PoseTreeError::CapacityExceeded);
            }
            let canonical_pose = if e.parent == parent {
                pose
            } else {
                pose.inverse()
            };
            self.version += 1;
            let new_ver = self.version;
            self.push_static_sample(edge_idx, new_ver, canonical_pose);
            return Ok(new_ver);
        }

        if self.are_connected_active(parent, child) {
            return Err(PoseTreeError::CycleDetected);
        }
        if self.config.max_static_history == 0 {
            return Err(PoseTreeError::CapacityExceeded);
        }
        let slot_idx = self.find_slot_for_kind(EdgeKind::Static)?;
        self.version += 1;
        let new_ver = self.version;
        self.activate_edge_slot(slot_idx, parent, child, new_ver);
        self.push_static_sample(slot_idx, new_ver, pose);
        Ok(new_ver)
    }

    #[cfg(feature = "yaml")]
    fn resolve_virtual_frame<'a>(
        &self,
        name: &'a str,
        pending_frames: &mut std::collections::HashMap<FrameKey, (usize, &'a str)>,
        new_frame_count: &mut usize,
    ) -> Result<usize, PoseTreeError> {
        Self::validate_frame_name(name)?;
        let key = FrameKey::from_name(name);
        if let Ok(existing_id) = self.lookup_key(key) {
            let slot = &self.frames[existing_id.0 as usize];
            if slot.name_len != 0 && !slot.matches_name(name) {
                return Err(PoseTreeError::KeyCollision);
            }
            return Ok(existing_id.0 as usize);
        }
        if let Some(&(v_id, prev_name)) = pending_frames.get(&key) {
            if prev_name != name {
                return Err(PoseTreeError::KeyCollision);
            }
            return Ok(v_id);
        }
        let total_frames = self.num_frames + *new_frame_count;
        if total_frames >= self.config.max_frames || total_frames >= u32::MAX as usize {
            return Err(PoseTreeError::CapacityExceeded);
        }
        let v_id = total_frames;
        *new_frame_count += 1;
        pending_frames.insert(key, (v_id, name));
        Ok(v_id)
    }

    /// Atomically validates and commits a batch of named static transforms.
    ///
    /// On any error (invalid pose/name, hash collision, edge kind mismatch, cycle, or frame/edge
    /// capacity exhaustion), `self` is left completely untouched.
    #[cfg(feature = "yaml")]
    pub(crate) fn set_static_batch_named(
        &mut self,
        entries: &[(&str, &str, Pose3)],
    ) -> Result<Vec<(FrameId, FrameId)>, PoseTreeError> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        if self.config.max_static_history == 0 {
            return Err(PoseTreeError::CapacityExceeded);
        }

        let mut pending_frames = std::collections::HashMap::new();
        let mut new_frame_count = 0usize;
        let mut resolved = Vec::with_capacity(entries.len());

        for &(parent_name, child_name, raw_pose) in entries {
            let pose = Pose3::new(raw_pose.translation, raw_pose.rotation)?;
            let u =
                self.resolve_virtual_frame(parent_name, &mut pending_frames, &mut new_frame_count)?;
            let v =
                self.resolve_virtual_frame(child_name, &mut pending_frames, &mut new_frame_count)?;
            if u == v {
                return Err(PoseTreeError::CycleDetected);
            }
            resolved.push((u, v, pose));
        }

        let total_frames = self.num_frames + new_frame_count;
        let mut dsu: Vec<usize> = (0..total_frames).collect();
        for e in &self.edges {
            if e.is_active() {
                let ru = dsu_find(&mut dsu, e.parent.0 as usize);
                let rv = dsu_find(&mut dsu, e.child.0 as usize);
                if ru != rv {
                    dsu[ru] = rv;
                }
            }
        }

        let mut batch_new_edges = std::collections::HashSet::new();
        for &(u, v, _) in &resolved {
            if u < self.num_frames && v < self.num_frames {
                if let Some(edge_idx) = self.find_active_edge(FrameId(u as u32), FrameId(v as u32))
                {
                    if self.edges[edge_idx].kind != EdgeKind::Static {
                        return Err(PoseTreeError::EdgeKindMismatch);
                    }
                    continue;
                }
            }

            let pair = if u < v { (u, v) } else { (v, u) };
            if batch_new_edges.contains(&pair) {
                continue;
            }

            let ru = dsu_find(&mut dsu, u);
            let rv = dsu_find(&mut dsu, v);
            if ru == rv {
                return Err(PoseTreeError::CycleDetected);
            }
            dsu[ru] = rv;
            batch_new_edges.insert(pair);
        }

        let available_static_slots = self.edges[..self.config.max_static_edges]
            .iter()
            .filter(|e| !e.is_active())
            .count();
        if batch_new_edges.len() > available_static_slots {
            return Err(PoseTreeError::CapacityExceeded);
        }

        let mut registered = Vec::with_capacity(entries.len());
        for (&(parent_name, child_name, _), &(_, _, pose)) in entries.iter().zip(&resolved) {
            let parent_id = self.find_or_create_frame(parent_name)?;
            let child_id = self.find_or_create_frame(child_name)?;
            self.set_static(parent_id, child_id, pose)?;
            registered.push((parent_id, child_id));
        }
        Ok(registered)
    }

    pub fn set_dynamic(
        &mut self,
        parent: FrameId,
        child: FrameId,
        stamp_ns: i64,
        pose: Pose3,
    ) -> Result<u64, PoseTreeError> {
        if !self.valid_frame(parent) || !self.valid_frame(child) {
            return Err(PoseTreeError::UnknownFrame);
        }
        let pose = Pose3::new(pose.translation, pose.rotation)?;
        if parent == child {
            return Err(PoseTreeError::CycleDetected);
        }

        if let Some(edge_idx) = self.find_active_edge(parent, child) {
            let e = &self.edges[edge_idx];
            if e.kind != EdgeKind::Dynamic {
                return Err(PoseTreeError::EdgeKindMismatch);
            }
            self.can_accept_dynamic_sample(edge_idx, stamp_ns)?;
            let canonical_pose = if e.parent == parent {
                pose
            } else {
                pose.inverse()
            };
            self.version += 1;
            let new_ver = self.version;
            self.push_dynamic_sample(edge_idx, stamp_ns, new_ver, canonical_pose);
            return Ok(new_ver);
        }

        if self.are_connected_active(parent, child) {
            return Err(PoseTreeError::CycleDetected);
        }
        if self.config.max_samples_per_edge == 0 {
            return Err(PoseTreeError::CapacityExceeded);
        }
        let slot_idx = self.find_slot_for_kind(EdgeKind::Dynamic)?;
        self.version += 1;
        let new_ver = self.version;
        self.activate_edge_slot(slot_idx, parent, child, new_ver);
        self.push_dynamic_sample(slot_idx, stamp_ns, new_ver, pose);
        Ok(new_ver)
    }

    pub fn remove_edge(&mut self, a: FrameId, b: FrameId) -> Result<u64, PoseTreeError> {
        if !self.valid_frame(a) || !self.valid_frame(b) {
            return Err(PoseTreeError::UnknownFrame);
        }
        if a == b {
            return Err(PoseTreeError::DisconnectedFrames);
        }
        let Some(edge_idx) = self.find_active_edge(a, b) else {
            return Err(PoseTreeError::DisconnectedFrames);
        };
        self.version += 1;
        let del_ver = self.version;
        let e = &mut self.edges[edge_idx];
        e.state = EdgeState::Tombstoned;
        e.deleted_version = Some(del_ver);
        Ok(del_ver)
    }

    fn push_static_sample(&mut self, edge_idx: usize, version: u64, pose: Pose3) {
        let cap = self.config.max_static_history;
        let base = edge_idx * cap;
        let e = &mut self.edges[edge_idx];
        if e.ring_len < cap {
            let pos = (e.ring_head + e.ring_len) % cap;
            self.static_samples[base + pos] = StaticSample { version, pose };
            e.ring_len += 1;
        } else {
            let pos = e.ring_head;
            self.static_samples[base + pos] = StaticSample { version, pose };
            e.ring_head = (e.ring_head + 1) % cap;
        }
        e.max_sample_version = version;
    }

    fn can_accept_dynamic_sample(
        &self,
        edge_idx: usize,
        stamp_ns: i64,
    ) -> Result<(), PoseTreeError> {
        let cap = self.config.max_samples_per_edge;
        if cap == 0 {
            return Err(PoseTreeError::CapacityExceeded);
        }
        let e = &self.edges[edge_idx];
        if e.ring_len == cap {
            let dyn_idx = edge_idx - self.config.max_static_edges;
            let base = dyn_idx * cap;
            let oldest = self.dynamic_samples[base + e.ring_head];
            if stamp_ns < oldest.stamp_ns {
                return Err(PoseTreeError::TimestampTooOld);
            }
        }
        Ok(())
    }

    fn push_dynamic_sample(&mut self, edge_idx: usize, stamp_ns: i64, version: u64, pose: Pose3) {
        let cap = self.config.max_samples_per_edge;
        let dyn_idx = edge_idx - self.config.max_static_edges;
        let base = dyn_idx * cap;
        let sample = DynamicSample {
            stamp_ns,
            version,
            pose,
        };
        let (mut head, mut len) = {
            let e = &self.edges[edge_idx];
            (e.ring_head, e.ring_len)
        };

        if len == 0 {
            self.dynamic_samples[base] = sample;
            head = 0;
            len = 1;
        } else {
            let newest_phys = (head + len - 1) % cap;
            let newest_stamp = self.dynamic_samples[base + newest_phys].stamp_ns;
            if stamp_ns > newest_stamp {
                if len < cap {
                    self.dynamic_samples[base + (head + len) % cap] = sample;
                    len += 1;
                } else {
                    self.dynamic_samples[base + head] = sample;
                    head = (head + 1) % cap;
                }
            } else if stamp_ns == newest_stamp {
                self.dynamic_samples[base + newest_phys] = sample;
            } else {
                (head, len) = self.insert_dynamic_out_of_order(base, cap, head, len, sample);
            }
        }

        let e = &mut self.edges[edge_idx];
        e.ring_head = head;
        e.ring_len = len;
        e.max_sample_version = e.max_sample_version.max(version);
    }

    fn insert_dynamic_out_of_order(
        &mut self,
        base: usize,
        cap: usize,
        mut head: usize,
        mut len: usize,
        sample: DynamicSample,
    ) -> (usize, usize) {
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let phys = (head + mid) % cap;
            if self.dynamic_samples[base + phys].stamp_ns < sample.stamp_ns {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let pos = lo;

        if pos < len && self.dynamic_samples[base + (head + pos) % cap].stamp_ns == sample.stamp_ns
        {
            self.dynamic_samples[base + (head + pos) % cap] = sample;
        } else if len < cap {
            if pos <= len / 2 {
                let new_head = (head + cap - 1) % cap;
                for i in 0..pos {
                    let src = base + (head + i) % cap;
                    let dst = base + (new_head + i) % cap;
                    self.dynamic_samples[dst] = self.dynamic_samples[src];
                }
                self.dynamic_samples[base + (new_head + pos) % cap] = sample;
                head = new_head;
                len += 1;
            } else {
                for i in (pos..len).rev() {
                    let src = base + (head + i) % cap;
                    let dst = base + (head + i + 1) % cap;
                    self.dynamic_samples[dst] = self.dynamic_samples[src];
                }
                self.dynamic_samples[base + (head + pos) % cap] = sample;
                len += 1;
            }
        } else {
            // Full ring: evict oldest (logical 0), shift [1..pos] left by 1
            for i in 1..pos {
                let src = base + (head + i) % cap;
                let dst = base + (head + i - 1) % cap;
                self.dynamic_samples[dst] = self.dynamic_samples[src];
            }
            self.dynamic_samples[base + (head + pos - 1) % cap] = sample;
        }
        (head, len)
    }

    fn query_static_sample(
        &self,
        edge_idx: usize,
        query_version: u64,
    ) -> Result<Pose3, PoseTreeError> {
        let e = &self.edges[edge_idx];
        let len = e.ring_len;
        if len == 0 {
            return Err(PoseTreeError::EmptyEdge);
        }
        let cap = self.config.max_static_history;
        let base = edge_idx * cap;
        let head = e.ring_head;

        if e.max_sample_version <= query_version {
            let newest = self.static_samples[base + (head + len - 1) % cap];
            return Ok(newest.pose);
        }

        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let phys = (head + mid) % cap;
            if self.static_samples[base + phys].version <= query_version {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            Err(PoseTreeError::EmptyEdge)
        } else {
            Ok(self.static_samples[base + (head + lo - 1) % cap].pose)
        }
    }

    fn query_dynamic_sample(
        &self,
        edge_idx: usize,
        stamp_ns: i64,
        query_version: u64,
        mode: QueryMode,
        max_extrapolation_ns: i64,
    ) -> Result<Pose3, PoseTreeError> {
        let e = &self.edges[edge_idx];
        let len = e.ring_len;
        if len == 0 {
            return Err(PoseTreeError::EmptyEdge);
        }
        let cap = self.config.max_samples_per_edge;
        let dyn_idx = edge_idx - self.config.max_static_edges;
        let base = dyn_idx * cap;
        let head = e.ring_head;
        let tol = max_extrapolation_ns.max(0);

        if e.max_sample_version <= query_version {
            let newest = self.dynamic_samples[base + (head + len - 1) % cap];
            if mode == QueryMode::Latest {
                return Ok(newest.pose);
            }
            let oldest = self.dynamic_samples[base + head];
            if stamp_ns < oldest.stamp_ns {
                return extrapolate_past(oldest, stamp_ns, tol);
            }
            if stamp_ns > newest.stamp_ns {
                return extrapolate_future(newest, stamp_ns, tol);
            }

            let mut lo = 0usize;
            let mut hi = len;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let phys = (head + mid) % cap;
                if self.dynamic_samples[base + phys].stamp_ns < stamp_ns {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let next = self.dynamic_samples[base + (head + lo) % cap];
            if next.stamp_ns == stamp_ns {
                return Ok(next.pose);
            }
            let prev = self.dynamic_samples[base + (head + lo - 1) % cap];
            return Ok(resolve_bracket(prev, next, stamp_ns, mode));
        }

        // Snapshot path: filter samples with version <= query_version
        let mut oldest: Option<DynamicSample> = None;
        let mut newest: Option<DynamicSample> = None;
        let mut prev: Option<DynamicSample> = None;
        let mut next: Option<DynamicSample> = None;

        for i in 0..len {
            let s = self.dynamic_samples[base + (head + i) % cap];
            if s.version > query_version {
                continue;
            }
            if oldest.is_none() {
                oldest = Some(s);
            }
            newest = Some(s);
            if s.stamp_ns <= stamp_ns {
                prev = Some(s);
            }
            if next.is_none() && s.stamp_ns >= stamp_ns {
                next = Some(s);
            }
        }

        let Some(oldest) = oldest else {
            return Err(PoseTreeError::EmptyEdge);
        };
        let newest = newest.expect("newest exists whenever oldest exists");
        if mode == QueryMode::Latest {
            return Ok(newest.pose);
        }
        if stamp_ns < oldest.stamp_ns {
            return extrapolate_past(oldest, stamp_ns, tol);
        }
        if stamp_ns > newest.stamp_ns {
            return extrapolate_future(newest, stamp_ns, tol);
        }

        let prev = prev.expect("prev exists inside [oldest, newest]");
        let next = next.expect("next exists inside [oldest, newest]");
        if prev.stamp_ns == stamp_ns {
            Ok(prev.pose)
        } else if next.stamp_ns == stamp_ns {
            Ok(next.pose)
        } else {
            Ok(resolve_bracket(prev, next, stamp_ns, mode))
        }
    }

    fn find_path_dfs(
        &self,
        start: FrameId,
        goal: FrameId,
        version: u64,
        out_edges: &mut [u32; MAX_CHAIN_DEPTH],
    ) -> PathSearchResult {
        let mut stack = [PathStep {
            frame: FrameId(0),
            incoming_edge: NONE_IDX,
            adj_cursor: NONE_IDX,
        }; MAX_CHAIN_DEPTH + 1];

        stack[0] = PathStep {
            frame: start,
            incoming_edge: NONE_IDX,
            adj_cursor: self.frames[start.0 as usize].adj_head,
        };
        let mut top = 0usize;
        let mut hit_depth_limit = false;

        loop {
            let cursor = stack[top].adj_cursor;
            if cursor == NONE_IDX {
                if top == 0 {
                    break;
                }
                top -= 1;
                continue;
            }

            let current_frame = stack[top].frame;
            let e = &self.edges[cursor as usize];
            let (neighbor, next_cursor) = if e.parent == current_frame {
                (e.child, e.next_parent)
            } else {
                (e.parent, e.next_child)
            };
            stack[top].adj_cursor = next_cursor;

            if cursor == stack[top].incoming_edge || !e.is_visible_at(version) {
                continue;
            }

            if top == MAX_CHAIN_DEPTH {
                if neighbor == goal {
                    return PathSearchResult::TooDeep;
                }
                hit_depth_limit = true;
                continue;
            }

            if neighbor == goal {
                for i in 1..=top {
                    out_edges[i - 1] = stack[i].incoming_edge;
                }
                out_edges[top] = cursor;
                return PathSearchResult::Found(top + 1);
            }

            top += 1;
            stack[top] = PathStep {
                frame: neighbor,
                incoming_edge: cursor,
                adj_cursor: self.frames[neighbor.0 as usize].adj_head,
            };
        }

        if hit_depth_limit {
            PathSearchResult::HitDepthLimit
        } else {
            PathSearchResult::NotFound
        }
    }

    pub fn query_at_version(
        &self,
        target: FrameId,
        source: FrameId,
        stamp_ns: i64,
        version: u64,
        opts: QueryOptions,
    ) -> Result<Pose3, PoseTreeError> {
        if !self.valid_frame(target) || !self.valid_frame(source) {
            return Err(PoseTreeError::UnknownFrame);
        }
        if target == source {
            return Ok(Pose3::identity());
        }

        let mut path_edges = [NONE_IDX; MAX_CHAIN_DEPTH];
        let hop_count = match self.find_path_dfs(target, source, version, &mut path_edges) {
            PathSearchResult::Found(count) => count,
            PathSearchResult::NotFound => return Err(PoseTreeError::DisconnectedFrames),
            PathSearchResult::TooDeep => return Err(PoseTreeError::ChainTooDeep),
            PathSearchResult::HitDepthLimit => {
                let mut rev_dummy = [NONE_IDX; MAX_CHAIN_DEPTH];
                match self.find_path_dfs(source, target, version, &mut rev_dummy) {
                    PathSearchResult::NotFound => return Err(PoseTreeError::DisconnectedFrames),
                    _ => return Err(PoseTreeError::ChainTooDeep),
                }
            }
        };

        let max_extrap_ns = opts
            .max_extrapolation_ns
            .unwrap_or(self.config.default_max_extrapolation_ns);

        let mut curr_frame = target;
        let mut acc = Pose3::identity();

        for (hop_idx, &edge_idx_u32) in path_edges[..hop_count].iter().enumerate() {
            let edge_idx = edge_idx_u32 as usize;
            let e = &self.edges[edge_idx];
            let raw_pose = match e.kind {
                EdgeKind::Static => self.query_static_sample(edge_idx, version)?,
                EdgeKind::Dynamic => self.query_dynamic_sample(
                    edge_idx,
                    stamp_ns,
                    version,
                    opts.mode,
                    max_extrap_ns,
                )?,
            };
            let (hop_pose, next_frame) = if e.parent == curr_frame {
                (raw_pose, e.child)
            } else {
                (raw_pose.inverse(), e.parent)
            };
            acc = if hop_idx == 0 {
                hop_pose
            } else {
                acc.compose(&hop_pose)
            };
            curr_frame = next_frame;
        }

        Ok(acc)
    }
}

#[inline]
fn saturating_delta_i64(larger: i64, smaller: i64) -> i64 {
    (larger as i128 - smaller as i128).clamp(0, i64::MAX as i128) as i64
}

#[inline]
fn extrapolate_past(
    oldest: DynamicSample,
    stamp_ns: i64,
    tol: i64,
) -> Result<Pose3, PoseTreeError> {
    let delta_ns = saturating_delta_i64(oldest.stamp_ns, stamp_ns);
    if delta_ns <= tol {
        Ok(oldest.pose)
    } else {
        Err(PoseTreeError::ExtrapolationPast { delta_ns })
    }
}

#[inline]
fn extrapolate_future(
    newest: DynamicSample,
    stamp_ns: i64,
    tol: i64,
) -> Result<Pose3, PoseTreeError> {
    let delta_ns = saturating_delta_i64(stamp_ns, newest.stamp_ns);
    if delta_ns <= tol {
        Ok(newest.pose)
    } else {
        Err(PoseTreeError::ExtrapolationFuture { delta_ns })
    }
}

#[inline]
fn resolve_bracket(
    prev: DynamicSample,
    next: DynamicSample,
    stamp_ns: i64,
    mode: QueryMode,
) -> Pose3 {
    match mode {
        QueryMode::Interpolate => {
            let span = (next.stamp_ns as i128 - prev.stamp_ns as i128) as f64;
            let dt = (stamp_ns as i128 - prev.stamp_ns as i128) as f64;
            let alpha = (dt / span).clamp(0.0, 1.0);
            prev.pose.slerp(&next.pose, alpha)
        }
        QueryMode::Nearest => {
            let d_prev = stamp_ns as i128 - prev.stamp_ns as i128;
            let d_next = next.stamp_ns as i128 - stamp_ns as i128;
            if d_prev <= d_next {
                prev.pose
            } else {
                next.pose
            }
        }
        QueryMode::Previous => prev.pose,
        QueryMode::Latest => next.pose,
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
