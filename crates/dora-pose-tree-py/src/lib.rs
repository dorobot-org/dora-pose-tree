use std::path::PathBuf;

use ::dora_pose_tree::{
    load_dora_nav_robot_yaml_file, load_frames_yaml_file, FrameId as RustFrameId, FrameKey,
    LoaderError, Pose3 as RustPose3, PoseTree as RustPoseTree, PoseTreeConfig, PoseTreeError,
    QueryMode, QueryOptions, MAX_FRAME_NAME_LEN,
};
use bytemuck::Pod;
use dora_pose_tree_wire::{
    apply_wire_bytes as wire_apply_bytes, encode_dynamic_batch as wire_encode_dynamic_batch,
    encode_manifest as wire_encode_manifest, encode_remove_batch as wire_encode_remove_batch,
    encode_static_batch as wire_encode_static_batch, encoded_size as wire_encoded_size, PacketKind,
    TfFrameEntry, TfRemoveEdge, TfWireSample, WireError,
};
use numpy::{
    dtype, Element, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyModule, PyString};

const GIL_RELEASE_THRESHOLD: usize = 1024;

#[inline]
fn pose_tree_err_to_py(err: PoseTreeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[inline]
fn wire_err_to_py(err: WireError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[inline]
fn loader_err_to_py(err: LoaderError) -> PyErr {
    match err {
        LoaderError::Io(io_err) => PyErr::from(io_err),
        LoaderError::Yaml(yaml_err) => PyValueError::new_err(yaml_err.to_string()),
        LoaderError::Tree(tree_err) => pose_tree_err_to_py(tree_err),
        LoaderError::AmbiguousRotation { .. } | LoaderError::ImuSourceConflict => {
            PyValueError::new_err(err.to_string())
        }
    }
}

#[inline]
fn borrow_err_to_py(err: numpy::BorrowError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn validate_wire_frame_name(name: &str) -> PyResult<()> {
    if name.is_empty() || name.len() > MAX_FRAME_NAME_LEN || name.as_bytes().contains(&0) {
        return Err(pose_tree_err_to_py(PoseTreeError::InvalidFrameName));
    }
    Ok(())
}

fn parse_query_options(mode: &str, max_extrapolation_ns: Option<i64>) -> PyResult<QueryOptions> {
    let parsed_mode = match mode {
        "interpolate" => QueryMode::Interpolate,
        "nearest" => QueryMode::Nearest,
        "previous" => QueryMode::Previous,
        "latest" => QueryMode::Latest,
        _ => {
            return Err(PyValueError::new_err(format!(
                "invalid query mode {mode:?}; expected 'interpolate', 'nearest', 'previous', or 'latest'"
            )));
        }
    };
    if let Some(ns) = max_extrapolation_ns {
        if ns < 0 {
            return Err(PyValueError::new_err(
                "max_extrapolation_ns must be non-negative or None",
            ));
        }
    }
    Ok(QueryOptions {
        mode: parsed_mode,
        max_extrapolation_ns,
    })
}

fn validate_tree_config(
    max_frames: usize,
    max_static_edges: usize,
    max_static_history: usize,
    max_dynamic_edges: usize,
    max_samples_per_edge: usize,
    default_max_extrapolation_ns: i64,
) -> PyResult<PoseTreeConfig> {
    if max_frames == 0 || default_max_extrapolation_ns < 0 {
        return Err(PyValueError::new_err(
            "max_frames must be > 0 and default_max_extrapolation_ns must be >= 0",
        ));
    }
    if max_static_edges > 0 && max_static_history == 0 {
        return Err(PyValueError::new_err(
            "max_static_history must be > 0 when max_static_edges > 0",
        ));
    }
    if max_dynamic_edges > 0 && max_samples_per_edge == 0 {
        return Err(PyValueError::new_err(
            "max_samples_per_edge must be > 0 when max_dynamic_edges > 0",
        ));
    }
    let _table_cap = max_frames
        .checked_mul(2)
        .and_then(|v| v.max(4).checked_next_power_of_two())
        .ok_or_else(|| PyValueError::new_err("max_frames capacity overflow"))?;
    let _ = max_static_edges
        .checked_add(max_dynamic_edges)
        .ok_or_else(|| PyValueError::new_err("edge capacity overflow"))?;
    let _ = max_static_edges
        .checked_mul(max_static_history)
        .ok_or_else(|| PyValueError::new_err("static arena capacity overflow"))?;
    let _ = max_dynamic_edges
        .checked_mul(max_samples_per_edge)
        .ok_or_else(|| PyValueError::new_err("dynamic arena capacity overflow"))?;

    Ok(PoseTreeConfig {
        max_frames,
        max_static_edges,
        max_static_history,
        max_dynamic_edges,
        max_samples_per_edge,
        default_max_extrapolation_ns,
    })
}

/// Dense identifier for a registered frame within a [`PoseTree`].
#[pyclass(name = "FrameId", eq, ord, hash, frozen, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyFrameId(pub RustFrameId);

#[pymethods]
impl PyFrameId {
    #[new]
    fn new(id: u32) -> Self {
        Self(RustFrameId(id))
    }

    #[getter]
    fn id(&self) -> u32 {
        self.0 .0
    }

    fn __int__(&self) -> u32 {
        self.0 .0
    }

    fn __repr__(&self) -> String {
        format!("FrameId({})", self.0 .0)
    }
}

/// Rigid-body SE(3) transform with `[x, y, z]` meters and `[x, y, z, w]` unit quaternion.
#[pyclass(name = "Pose3", eq, frozen, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyPose3(pub RustPose3);

#[pymethods]
impl PyPose3 {
    #[new]
    #[pyo3(signature = (translation, rotation))]
    fn new(translation: [f64; 3], rotation: [f64; 4]) -> PyResult<Self> {
        RustPose3::new(translation, rotation)
            .map(Self)
            .map_err(pose_tree_err_to_py)
    }

    #[getter]
    fn translation(&self) -> [f64; 3] {
        self.0.translation
    }

    #[getter]
    fn rotation(&self) -> [f64; 4] {
        self.0.rotation
    }

    #[classattr]
    #[pyo3(name = "BODY_TO_OPTICAL")]
    fn body_to_optical_attr() -> Self {
        Self(RustPose3::BODY_TO_OPTICAL)
    }

    #[staticmethod]
    fn identity() -> Self {
        Self(RustPose3::identity())
    }

    #[staticmethod]
    fn body_to_optical() -> Self {
        Self(RustPose3::BODY_TO_OPTICAL)
    }

    #[staticmethod]
    #[pyo3(signature = (xyz, rpy_rad))]
    fn from_xyz_rpy(xyz: [f64; 3], rpy_rad: [f64; 3]) -> PyResult<Self> {
        RustPose3::from_xyz_rpy(xyz, rpy_rad)
            .map(Self)
            .map_err(pose_tree_err_to_py)
    }

    #[staticmethod]
    #[pyo3(signature = (xyz, rpy_deg))]
    fn from_xyz_rpy_deg(xyz: [f64; 3], rpy_deg: [f64; 3]) -> PyResult<Self> {
        RustPose3::from_xyz_rpy_deg(xyz, rpy_deg)
            .map(Self)
            .map_err(pose_tree_err_to_py)
    }

    fn compose(&self, rhs: &Self) -> Self {
        Self(self.0.compose(&rhs.0))
    }

    fn __matmul__(&self, rhs: &Self) -> Self {
        Self(self.0.compose(&rhs.0))
    }

    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    fn transform_point(&self, point: [f64; 3]) -> [f64; 3] {
        self.0.transform_point(point)
    }

    fn slerp(&self, other: &Self, alpha: f64) -> PyResult<Self> {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("slerp alpha must be finite"));
        }
        Ok(Self(self.0.slerp(&other.0, alpha)))
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_matrix4(&self) -> [[f64; 4]; 4] {
        self.0.to_matrix4()
    }

    fn __repr__(&self) -> String {
        format!(
            "Pose3(translation={:?}, rotation={:?})",
            self.0.translation, self.0.rotation
        )
    }
}

#[derive(FromPyObject)]
enum FrameRef {
    Id(PyFrameId),
    Name(String),
}

fn resolve_frame_ref(tree: &RustPoseTree, frame: FrameRef) -> PyResult<RustFrameId> {
    match frame {
        FrameRef::Id(id) => Ok(id.0),
        FrameRef::Name(name) => tree
            .find_frame(&name)
            .ok_or_else(|| pose_tree_err_to_py(PoseTreeError::UnknownFrame)),
    }
}

fn extract_wire_frame_key(obj: &Bound<'_, PyAny>) -> PyResult<FrameKey> {
    if let Ok(name) = obj.extract::<&str>() {
        validate_wire_frame_name(name)?;
        return Ok(FrameKey::from_name(name));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "wire frame reference must be str or int, not bool",
        ));
    }
    if let Ok(key) = obj.extract::<u64>() {
        return Ok(FrameKey(key));
    }
    Err(PyTypeError::new_err(
        "wire frame reference must be frame name (str) or 64-bit FrameKey (int)",
    ))
}

fn encode_packet_into_pybytes<'py, F>(
    py: Python<'py>,
    kind: PacketKind,
    count: usize,
    encode_fn: F,
) -> PyResult<Bound<'py, PyBytes>>
where
    F: FnOnce(&mut [u8]) -> Result<usize, WireError>,
{
    let _ = u32::try_from(count).map_err(|_| wire_err_to_py(WireError::CountOverflow { count }))?;
    let total = wire_encoded_size(kind, count);
    PyBytes::new_with(py, total, |buf| {
        let written = encode_fn(buf).map_err(wire_err_to_py)?;
        debug_assert_eq!(written, total);
        Ok(())
    })
}

fn ensure_batch_iterable(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "expected a sequence or iterable of batch records, not str or bytes",
        ));
    }
    Ok(())
}

fn encode_dynamic_batch_impl<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    ensure_batch_iterable(samples)?;
    let mut records = Vec::new();
    for item in samples.try_iter()? {
        let item = item?;
        let (parent_obj, child_obj, stamp_ns, pose): (
            Bound<'_, PyAny>,
            Bound<'_, PyAny>,
            i64,
            PyPose3,
        ) = item.extract()?;
        let parent_key = extract_wire_frame_key(&parent_obj)?;
        let child_key = extract_wire_frame_key(&child_obj)?;
        records.push(TfWireSample::new(parent_key, child_key, stamp_ns, pose.0));
    }
    encode_packet_into_pybytes(py, PacketKind::DynamicBatch, records.len(), |out| {
        wire_encode_dynamic_batch(&records, out)
    })
}

fn encode_static_batch_impl<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    ensure_batch_iterable(samples)?;
    let mut records = Vec::new();
    for item in samples.try_iter()? {
        let item = item?;
        let seq_len = item.len()?;
        let record = match seq_len {
            3 => {
                let (parent_obj, child_obj, pose): (Bound<'_, PyAny>, Bound<'_, PyAny>, PyPose3) =
                    item.extract()?;
                let parent_key = extract_wire_frame_key(&parent_obj)?;
                let child_key = extract_wire_frame_key(&child_obj)?;
                TfWireSample::new_static(parent_key, child_key, pose.0)
            }
            4 => {
                let (parent_obj, child_obj, stamp_ns, pose): (
                    Bound<'_, PyAny>,
                    Bound<'_, PyAny>,
                    i64,
                    PyPose3,
                ) = item.extract()?;
                let parent_key = extract_wire_frame_key(&parent_obj)?;
                let child_key = extract_wire_frame_key(&child_obj)?;
                TfWireSample::new(parent_key, child_key, stamp_ns, pose.0)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "expected 3-tuple (parent, child, pose) or 4-tuple (parent, child, stamp_ns, pose), got length {seq_len}"
                )));
            }
        };
        records.push(record);
    }
    encode_packet_into_pybytes(py, PacketKind::StaticBatch, records.len(), |out| {
        wire_encode_static_batch(&records, out)
    })
}

fn encode_manifest_impl<'py>(
    py: Python<'py>,
    names: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    ensure_batch_iterable(names)?;
    let mut entries = Vec::new();
    for item in names.try_iter()? {
        let item = item?;
        let name: &str = item.extract()?;
        entries.push(TfFrameEntry::from_name(name).map_err(wire_err_to_py)?);
    }
    encode_packet_into_pybytes(py, PacketKind::FrameManifest, entries.len(), |out| {
        wire_encode_manifest(&entries, out)
    })
}

fn encode_remove_batch_impl<'py>(
    py: Python<'py>,
    pairs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    ensure_batch_iterable(pairs)?;
    let mut removals = Vec::new();
    for item in pairs.try_iter()? {
        let item = item?;
        let (parent_obj, child_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
        let parent_key = extract_wire_frame_key(&parent_obj)?;
        let child_key = extract_wire_frame_key(&child_obj)?;
        removals.push(TfRemoveEdge::new(parent_key, child_key));
    }
    encode_packet_into_pybytes(py, PacketKind::RemoveEdgeBatch, removals.len(), |out| {
        wire_encode_remove_batch(&removals, out)
    })
}

fn apply_uint8_array(tree: &RustPoseTree, arr: &Bound<'_, PyArray1<u8>>) -> PyResult<usize> {
    let ro = arr.try_readonly().map_err(borrow_err_to_py)?;
    let slice = ro
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let report = wire_apply_bytes(tree, slice).map_err(wire_err_to_py)?;
    Ok(report.applied)
}

fn numpy_frombuffer<'py>(py: Python<'py>) -> PyResult<&'py Bound<'py, PyAny>> {
    static FROMBUFFER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let obj = FROMBUFFER.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        let np = PyModule::import(py, "numpy")?;
        Ok(np.getattr("frombuffer")?.unbind())
    })?;
    Ok(obj.bind(py))
}

trait PointScalar: Element + Pod + Copy + Send + Sync {
    fn transform_inplace(
        tree: &RustPoseTree,
        target: RustFrameId,
        source: RustFrameId,
        stamp_ns: i64,
        opts: QueryOptions,
        pts: &mut [[Self; 3]],
    ) -> Result<(), PoseTreeError>;

    fn transform_into(pose: &RustPose3, src: &[[Self; 3]], dst: &mut [[Self; 3]]);
}

impl PointScalar for f64 {
    fn transform_inplace(
        tree: &RustPoseTree,
        target: RustFrameId,
        source: RustFrameId,
        stamp_ns: i64,
        opts: QueryOptions,
        pts: &mut [[Self; 3]],
    ) -> Result<(), PoseTreeError> {
        tree.transform_points_f64(target, source, stamp_ns, opts, pts)
    }

    fn transform_into(pose: &RustPose3, src: &[[Self; 3]], dst: &mut [[Self; 3]]) {
        let m = pose.to_matrix4();
        let [r00, r01, r02, tx] = m[0];
        let [r10, r11, r12, ty] = m[1];
        let [r20, r21, r22, tz] = m[2];
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let [x, y, z] = *s;
            d[0] = r00 * x + r01 * y + r02 * z + tx;
            d[1] = r10 * x + r11 * y + r12 * z + ty;
            d[2] = r20 * x + r21 * y + r22 * z + tz;
        }
    }
}

impl PointScalar for f32 {
    fn transform_inplace(
        tree: &RustPoseTree,
        target: RustFrameId,
        source: RustFrameId,
        stamp_ns: i64,
        opts: QueryOptions,
        pts: &mut [[Self; 3]],
    ) -> Result<(), PoseTreeError> {
        tree.transform_points_f32(target, source, stamp_ns, opts, pts)
    }

    fn transform_into(pose: &RustPose3, src: &[[Self; 3]], dst: &mut [[Self; 3]]) {
        let m = pose.to_matrix4();
        let [r00, r01, r02, tx] = m[0];
        let [r10, r11, r12, ty] = m[1];
        let [r20, r21, r22, tz] = m[2];
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            let x = s[0] as f64;
            let y = s[1] as f64;
            let z = s[2] as f64;
            d[0] = (r00 * x + r01 * y + r02 * z + tx) as f32;
            d[1] = (r10 * x + r11 * y + r12 * z + ty) as f32;
            d[2] = (r20 * x + r21 * y + r22 * z + tz) as f32;
        }
    }
}

struct TransformRequest {
    target: RustFrameId,
    source: RustFrameId,
    stamp_ns: i64,
    opts: QueryOptions,
}

fn transform_points_typed<'py, T: PointScalar>(
    py: Python<'py>,
    tree: &RustPoseTree,
    req: TransformRequest,
    arr: &Bound<'py, PyUntypedArray>,
    n: usize,
    inplace: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let typed = arr.cast::<PyArray2<T>>()?;
    if inplace {
        let mut rw = typed.try_readwrite().map_err(borrow_err_to_py)?;
        if n == 0 {
            tree.get(req.target, req.source, req.stamp_ns, req.opts)
                .map_err(pose_tree_err_to_py)?;
            return Ok(arr.clone().into_any());
        }
        let flat = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let pts: &mut [[T; 3]] = bytemuck::cast_slice_mut(flat);
        if n >= GIL_RELEASE_THRESHOLD {
            py.detach(|| {
                T::transform_inplace(tree, req.target, req.source, req.stamp_ns, req.opts, pts)
            })
        } else {
            T::transform_inplace(tree, req.target, req.source, req.stamp_ns, req.opts, pts)
        }
        .map_err(pose_tree_err_to_py)?;
        drop(rw);
        return Ok(arr.clone().into_any());
    }

    let ro = typed.try_readonly().map_err(borrow_err_to_py)?;
    let pose = if n >= GIL_RELEASE_THRESHOLD {
        py.detach(|| tree.get(req.target, req.source, req.stamp_ns, req.opts))
    } else {
        tree.get(req.target, req.source, req.stamp_ns, req.opts)
    }
    .map_err(pose_tree_err_to_py)?;

    let out = PyArray2::<T>::zeros(py, [n, 3], false);
    if n > 0 {
        let src_flat = ro
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let src: &[[T; 3]] = bytemuck::cast_slice(src_flat);
        let mut dst_rw = out.readwrite();
        let dst_flat = dst_rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let dst: &mut [[T; 3]] = bytemuck::cast_slice_mut(dst_flat);
        if req.target == req.source {
            if n >= GIL_RELEASE_THRESHOLD {
                py.detach(|| dst.copy_from_slice(src));
            } else {
                dst.copy_from_slice(src);
            }
        } else if n >= GIL_RELEASE_THRESHOLD {
            py.detach(|| T::transform_into(&pose, src, dst));
        } else {
            T::transform_into(&pose, src, dst);
        }
    }
    Ok(out.into_any())
}

/// Thread-safe, preallocated, time-indexed SE(3) transform forest.
#[pyclass(name = "PoseTree", frozen)]
pub struct PyPoseTree {
    inner: RustPoseTree,
}

#[pymethods]
impl PyPoseTree {
    #[new]
    #[pyo3(signature = (
        max_frames=256,
        max_static_edges=256,
        max_static_history=8,
        max_dynamic_edges=32,
        max_samples_per_edge=1024,
        default_max_extrapolation_ns=0,
    ))]
    fn new(
        max_frames: usize,
        max_static_edges: usize,
        max_static_history: usize,
        max_dynamic_edges: usize,
        max_samples_per_edge: usize,
        default_max_extrapolation_ns: i64,
    ) -> PyResult<Self> {
        let cfg = validate_tree_config(
            max_frames,
            max_static_edges,
            max_static_history,
            max_dynamic_edges,
            max_samples_per_edge,
            default_max_extrapolation_ns,
        )?;
        Ok(Self {
            inner: RustPoseTree::new(cfg),
        })
    }

    fn frame(&self, name: &str) -> PyResult<PyFrameId> {
        self.inner
            .find_or_create_frame(name)
            .map(PyFrameId)
            .map_err(pose_tree_err_to_py)
    }

    fn find_or_create_frame(&self, name: &str) -> PyResult<PyFrameId> {
        self.frame(name)
    }

    fn find_frame(&self, name: &str) -> Option<PyFrameId> {
        self.inner.find_frame(name).map(PyFrameId)
    }

    fn frame_key(&self, frame: PyFrameId) -> PyResult<u64> {
        self.inner
            .frame_key(frame.0)
            .map(|k| k.0)
            .ok_or_else(|| pose_tree_err_to_py(PoseTreeError::UnknownFrame))
    }

    fn frame_name(&self, frame: PyFrameId) -> Option<String> {
        let mut buf = [0u8; MAX_FRAME_NAME_LEN];
        let len = self.inner.frame_name(frame.0, &mut buf)?;
        std::str::from_utf8(&buf[..len]).ok().map(str::to_owned)
    }

    fn set(
        &self,
        parent: FrameRef,
        child: FrameRef,
        stamp_ns: i64,
        pose: &PyPose3,
    ) -> PyResult<u64> {
        let parent_id = resolve_frame_ref(&self.inner, parent)?;
        let child_id = resolve_frame_ref(&self.inner, child)?;
        self.inner
            .set(parent_id, child_id, stamp_ns, pose.0)
            .map_err(pose_tree_err_to_py)
    }

    fn set_static(&self, parent: FrameRef, child: FrameRef, pose: &PyPose3) -> PyResult<u64> {
        let parent_id = resolve_frame_ref(&self.inner, parent)?;
        let child_id = resolve_frame_ref(&self.inner, child)?;
        self.inner
            .set_static(parent_id, child_id, pose.0)
            .map_err(pose_tree_err_to_py)
    }

    fn remove_edge(&self, a: FrameRef, b: FrameRef) -> PyResult<u64> {
        let a_id = resolve_frame_ref(&self.inner, a)?;
        let b_id = resolve_frame_ref(&self.inner, b)?;
        self.inner
            .remove_edge(a_id, b_id)
            .map_err(pose_tree_err_to_py)
    }

    fn current_version(&self) -> u64 {
        self.inner.current_version()
    }

    #[pyo3(signature = (target, source, stamp_ns, mode="interpolate", max_extrapolation_ns=None))]
    fn get(
        &self,
        target: FrameRef,
        source: FrameRef,
        stamp_ns: i64,
        mode: &str,
        max_extrapolation_ns: Option<i64>,
    ) -> PyResult<PyPose3> {
        let opts = parse_query_options(mode, max_extrapolation_ns)?;
        let target_id = resolve_frame_ref(&self.inner, target)?;
        let source_id = resolve_frame_ref(&self.inner, source)?;
        self.inner
            .get(target_id, source_id, stamp_ns, opts)
            .map(PyPose3)
            .map_err(pose_tree_err_to_py)
    }

    #[pyo3(signature = (target, source, stamp_ns, version, mode="interpolate", max_extrapolation_ns=None))]
    fn get_at_version(
        &self,
        target: FrameRef,
        source: FrameRef,
        stamp_ns: i64,
        version: u64,
        mode: &str,
        max_extrapolation_ns: Option<i64>,
    ) -> PyResult<PyPose3> {
        let opts = parse_query_options(mode, max_extrapolation_ns)?;
        let target_id = resolve_frame_ref(&self.inner, target)?;
        let source_id = resolve_frame_ref(&self.inner, source)?;
        self.inner
            .get_at_version(target_id, source_id, stamp_ns, version, opts)
            .map(PyPose3)
            .map_err(pose_tree_err_to_py)
    }

    fn get_latest(&self, target: FrameRef, source: FrameRef) -> PyResult<PyPose3> {
        let target_id = resolve_frame_ref(&self.inner, target)?;
        let source_id = resolve_frame_ref(&self.inner, source)?;
        self.inner
            .get_latest(target_id, source_id)
            .map(PyPose3)
            .map_err(pose_tree_err_to_py)
    }

    fn apply_wire_bytes(&self, py: Python<'_>, buf: &Bound<'_, PyAny>) -> PyResult<usize> {
        if let Ok(py_bytes) = buf.cast::<PyBytes>() {
            let report =
                wire_apply_bytes(&self.inner, py_bytes.as_bytes()).map_err(wire_err_to_py)?;
            return Ok(report.applied);
        }
        if let Ok(py_bytearray) = buf.cast::<PyByteArray>() {
            let report = with_critical_section(py_bytearray, || {
                // SAFETY: We hold the GIL and the bytearray critical section, and
                // `wire_apply_bytes` performs no Python API calls or re-entrant mutations.
                let slice = unsafe { py_bytearray.as_bytes() };
                wire_apply_bytes(&self.inner, slice)
            })
            .map_err(wire_err_to_py)?;
            return Ok(report.applied);
        }
        if let Ok(arr) = buf.cast::<PyArray1<u8>>() {
            if !arr.is_c_contiguous() {
                return Err(PyValueError::new_err("wire buffer must be C-contiguous"));
            }
            return apply_uint8_array(&self.inner, arr);
        }

        let arr_any = numpy_frombuffer(py)?
            .call1((buf, dtype::<u8>(py)))
            .map_err(|err| {
                if err.is_instance_of::<PyBufferError>(py) {
                    PyValueError::new_err(err.to_string())
                } else {
                    err
                }
            })?;
        let arr = arr_any.cast::<PyArray1<u8>>()?;
        apply_uint8_array(&self.inner, arr)
    }

    #[staticmethod]
    fn encode_dynamic_batch<'py>(
        py: Python<'py>,
        samples: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_dynamic_batch_impl(py, samples)
    }

    #[staticmethod]
    fn encode_static_batch<'py>(
        py: Python<'py>,
        samples: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_static_batch_impl(py, samples)
    }

    #[staticmethod]
    fn encode_manifest<'py>(
        py: Python<'py>,
        names: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_manifest_impl(py, names)
    }

    #[staticmethod]
    fn encode_remove_batch<'py>(
        py: Python<'py>,
        pairs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_remove_batch_impl(py, pairs)
    }

    #[staticmethod]
    fn frame_key_from_name(name: &str) -> PyResult<u64> {
        validate_wire_frame_name(name)?;
        Ok(FrameKey::from_name(name).0)
    }

    fn load_frames_yaml(&self, path: PathBuf) -> PyResult<Vec<(PyFrameId, PyFrameId)>> {
        let edges = load_frames_yaml_file(&self.inner, &path).map_err(loader_err_to_py)?;
        Ok(edges
            .into_iter()
            .map(|(p, c)| (PyFrameId(p), PyFrameId(c)))
            .collect())
    }

    fn load_dora_nav_robot_yaml(&self, path: PathBuf) -> PyResult<Vec<(PyFrameId, PyFrameId)>> {
        let edges = load_dora_nav_robot_yaml_file(&self.inner, &path).map_err(loader_err_to_py)?;
        Ok(edges
            .into_iter()
            .map(|(p, c)| (PyFrameId(p), PyFrameId(c)))
            .collect())
    }

    #[pyo3(signature = (
        target,
        source,
        stamp_ns,
        points,
        mode="interpolate",
        max_extrapolation_ns=None,
        inplace=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn transform_points<'py>(
        &self,
        py: Python<'py>,
        target: FrameRef,
        source: FrameRef,
        stamp_ns: i64,
        points: &Bound<'py, PyUntypedArray>,
        mode: &str,
        max_extrapolation_ns: Option<i64>,
        inplace: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = parse_query_options(mode, max_extrapolation_ns)?;
        let target_id = resolve_frame_ref(&self.inner, target)?;
        let source_id = resolve_frame_ref(&self.inner, source)?;

        let ndim = points.ndim();
        if ndim != 2 {
            return Err(PyValueError::new_err(format!(
                "expected 2D (N, 3) points array, got {ndim}D"
            )));
        }
        let shape = points.shape();
        if shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "expected points shape (N, 3), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let n = shape[0];
        if !points.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "points array must be C-contiguous with shape (N, 3)",
            ));
        }
        if n > 0 && !points.is_aligned() {
            return Err(PyValueError::new_err("points array must be aligned"));
        }

        let req = TransformRequest {
            target: target_id,
            source: source_id,
            stamp_ns,
            opts,
        };
        let elem_dtype = points.dtype();
        if elem_dtype.is_equiv_to(&dtype::<f64>(py)) {
            transform_points_typed::<f64>(py, &self.inner, req, points, n, inplace)
        } else if elem_dtype.is_equiv_to(&dtype::<f32>(py)) {
            transform_points_typed::<f32>(py, &self.inner, req, points, n, inplace)
        } else {
            Err(PyValueError::new_err(
                "unsupported points dtype: expected float64 or float32",
            ))
        }
    }
}

#[pyfunction]
fn encode_dynamic_batch<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    encode_dynamic_batch_impl(py, samples)
}

#[pyfunction]
fn encode_static_batch<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    encode_static_batch_impl(py, samples)
}

#[pyfunction]
fn encode_manifest<'py>(
    py: Python<'py>,
    names: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    encode_manifest_impl(py, names)
}

#[pyfunction]
fn encode_remove_batch<'py>(
    py: Python<'py>,
    pairs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    encode_remove_batch_impl(py, pairs)
}

#[pyfunction]
fn frame_key_from_name(name: &str) -> PyResult<u64> {
    validate_wire_frame_name(name)?;
    Ok(FrameKey::from_name(name).0)
}

#[pymodule(name = "dora_pose_tree")]
fn dora_pose_tree_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrameId>()?;
    m.add_class::<PyPose3>()?;
    m.add_class::<PyPoseTree>()?;
    m.add_function(wrap_pyfunction!(encode_dynamic_batch, m)?)?;
    m.add_function(wrap_pyfunction!(encode_static_batch, m)?)?;
    m.add_function(wrap_pyfunction!(encode_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(encode_remove_batch, m)?)?;
    m.add_function(wrap_pyfunction!(frame_key_from_name, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_and_query_option_validation() {
        assert!(validate_tree_config(256, 256, 8, 32, 1024, 0).is_ok());
        assert!(validate_tree_config(0, 1, 1, 1, 1, 0).is_err());
        assert!(validate_tree_config(1, 1, 0, 1, 1, 0).is_err());
        assert!(validate_tree_config(1, 1, 1, 1, 0, 0).is_err());
        assert!(validate_tree_config(1, 1, 1, 1, 1, -1).is_err());

        assert_eq!(
            parse_query_options("interpolate", None).unwrap(),
            QueryOptions {
                mode: QueryMode::Interpolate,
                max_extrapolation_ns: None
            }
        );
        assert_eq!(
            parse_query_options("nearest", Some(5)).unwrap(),
            QueryOptions {
                mode: QueryMode::Nearest,
                max_extrapolation_ns: Some(5)
            }
        );
        assert!(parse_query_options("previous", None).is_ok());
        assert!(parse_query_options("latest", None).is_ok());
        assert!(parse_query_options("cubic", None).is_err());
        assert!(parse_query_options("interpolate", Some(-1)).is_err());
    }
}
