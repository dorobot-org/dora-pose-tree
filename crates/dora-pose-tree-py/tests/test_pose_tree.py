import array
import ctypes
import math
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

import dora_pose_tree as dpt
from dora_pose_tree import FrameId, Pose3, PoseTree


def assert_vec3_close(actual, expected, tol=1e-12):
    assert len(actual) == 3
    for i in range(3):
        assert abs(actual[i] - expected[i]) <= tol, (
            f"vec3 mismatch at [{i}]: {actual[i]!r} vs {expected[i]!r} (tol={tol})"
        )


def assert_pose_close(actual: Pose3, expected: Pose3, tol=1e-12):
    assert_vec3_close(actual.translation, expected.translation, tol)
    dot = sum(actual.rotation[i] * expected.rotation[i] for i in range(4))
    sign = -1.0 if dot < 0.0 else 1.0
    for i in range(4):
        assert abs(actual.rotation[i] - sign * expected.rotation[i]) <= tol, (
            f"quat mismatch at [{i}]: {actual.rotation!r} vs {expected.rotation!r} (tol={tol})"
        )


def test_abi3_extension_suffix():
    # Built with pyo3 abi3-py310 so a single extension serves Python 3.10+.
    pkg_dir = Path(dpt.__file__).parent
    abi3_libs = list(pkg_dir.glob("*dora_pose_tree*.abi3.*"))
    assert ".abi3." in dpt.__file__ or abi3_libs, (
        f"expected abi3 shared library near {dpt.__file__}"
    )


def test_pose3_algebra_and_validation():
    ident = Pose3.identity()
    assert_vec3_close(ident.translation, [0.0, 0.0, 0.0])
    assert list(ident.rotation) == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-15)

    # Non-unit quaternion is normalized on construction.
    norm_pose = Pose3([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 2.0])
    assert_pose_close(norm_pose, Pose3([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]))

    # Invalid poses raise ValueError.
    for bad_t, bad_q in [
        ([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
        ([0.0, float("inf"), 0.0], [0.0, 0.0, 0.0, 1.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, float("nan"), 0.0, 1.0]),
    ]:
        with pytest.raises(ValueError):
            Pose3(bad_t, bad_q)

    with pytest.raises(ValueError):
        Pose3.from_xyz_rpy([0.0, 0.0, float("nan")], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        Pose3.from_xyz_rpy_deg([0.0, 0.0, 0.0], [0.0, float("inf"), 0.0])

    # R = Rz(yaw) * Ry(pitch) * Rx(roll), radians & degrees parity.
    xyz = [1.0, 2.0, 3.0]
    roll, pitch, yaw = 0.2, -0.3, 0.5
    pose_rad = Pose3.from_xyz_rpy(xyz, [roll, pitch, yaw])
    pose_deg = Pose3.from_xyz_rpy_deg(
        xyz, [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
    )
    assert_pose_close(pose_rad, pose_deg)

    # Inverse and compose identities.
    assert_pose_close(pose_rad.compose(pose_rad.inverse()), Pose3.identity())
    assert_pose_close(pose_rad.inverse().compose(pose_rad), Pose3.identity())

    # Matrix4 check against analytical Rz*Ry*Rx.
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    expected_r = rz @ ry @ rx
    expected_m4 = np.eye(4)
    expected_m4[:3, :3] = expected_r
    expected_m4[:3, 3] = xyz
    np.testing.assert_allclose(np.array(pose_rad.to_matrix4()), expected_m4, atol=1e-12)

    # BODY_TO_OPTICAL checks: optical (Z-fwd, X-right, Y-down) -> body (X-fwd, Y-left, Z-up).
    b2o = Pose3.body_to_optical()
    assert_vec3_close(b2o.transform_point([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
    assert_vec3_close(b2o.transform_point([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0])
    assert_vec3_close(b2o.transform_point([0.0, 1.0, 0.0]), [0.0, 0.0, -1.0])

    # Shortest-arc antipodal SLERP & invalid alpha rejection.
    neg_pose = Pose3(pose_rad.translation, [-x for x in pose_rad.rotation])
    assert_pose_close(pose_rad.slerp(neg_pose, 0.5), pose_rad)
    yaw0 = Pose3.identity()
    yaw90 = Pose3.from_xyz_rpy([2.0, 4.0, 6.0], [0.0, 0.0, math.pi / 2.0])
    yaw45 = Pose3.from_xyz_rpy([1.0, 2.0, 3.0], [0.0, 0.0, math.pi / 4.0])
    assert_pose_close(yaw0.slerp(yaw90, 0.5), yaw45)
    with pytest.raises(ValueError):
        yaw0.slerp(yaw90, float("nan"))
    with pytest.raises(ValueError):
        yaw0.slerp(yaw90, float("inf"))


def test_rust_golden_parity():
    # Matches crates/dora-pose-tree-c/tests/abi_parity.rs golden vector (< 1e-12).
    tree = PoseTree()
    f_map = tree.frame("map")
    f_odom = tree.frame("odom")
    f_base = tree.frame("base_footprint")
    f_arm = tree.frame("arm_base")
    f_ee = tree.frame("ee_link")
    f_wrist_opt = tree.frame("wrist_d405_optical")

    assert isinstance(f_map, FrameId)
    assert tree.find_frame("map") == f_map
    assert tree.find_frame("missing_frame") is None

    tree.set(f_map, f_odom, 1000, Pose3.from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.2]))
    tree.set(f_map, f_odom, 2000, Pose3.from_xyz_rpy([2.0, 1.0, 0.0], [0.0, 0.0, 0.6]))

    tree.set(f_odom, f_base, 1000, Pose3.from_xyz_rpy([0.5, -0.2, 0.0], [0.0, 0.0, -0.1]))
    tree.set(f_odom, f_base, 2000, Pose3.from_xyz_rpy([1.5, 0.2, 0.0], [0.0, 0.0, 0.3]))

    tree.set_static(f_base, f_arm, Pose3.from_xyz_rpy([0.12, 0.0, 0.28], [0.0, 0.0, 0.0]))

    tree.set(f_arm, f_ee, 1000, Pose3.from_xyz_rpy([0.25, 0.1, 0.3], [0.1, 0.2, 0.3]))
    tree.set(f_arm, f_ee, 2000, Pose3.from_xyz_rpy([0.35, -0.1, 0.5], [0.3, -0.2, 0.7]))

    t_ee_opt = Pose3.from_xyz_rpy([-0.03, 0.0, 0.04], [0.0, -0.15, 0.0]).compose(
        Pose3.body_to_optical()
    )
    tree.set_static(f_ee, f_wrist_opt, t_ee_opt)

    pose = tree.get(f_map, f_wrist_opt, 1250, mode="interpolate")
    expected_golden = Pose3(
        [2.343507131843647, 0.5189653650859698, 0.6724604070832487],
        [-0.599292990825819, 0.3477354115048934, -0.2548078098548239, 0.6745376007084819],
    )
    assert_pose_close(pose, expected_golden, tol=1e-12)
    assert_pose_close(tree.get(f_wrist_opt, f_map, 1250), expected_golden.inverse(), tol=1e-12)


def test_query_modes_extrapolation_and_config_validation():
    # Config validation parity with Task 6.
    with pytest.raises(ValueError):
        PoseTree(default_max_extrapolation_ns=-1)
    with pytest.raises(ValueError):
        PoseTree(default_max_extrapolation_ns=-500)
    with pytest.raises(ValueError):
        PoseTree(max_frames=0)
    with pytest.raises(ValueError):
        PoseTree(max_static_edges=4, max_static_history=0)
    with pytest.raises(ValueError):
        PoseTree(max_dynamic_edges=4, max_samples_per_edge=0)

    tree = PoseTree()
    a = tree.frame("a")
    b = tree.frame("b")
    p100 = Pose3.from_xyz_rpy([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    p300 = Pose3.from_xyz_rpy([3.0, 0.0, 0.0], [0.0, 0.0, 0.8])
    tree.set(a, b, 100, p100)
    tree.set(a, b, 300, p300)

    assert_pose_close(tree.get(a, b, 130, mode="nearest"), p100)
    assert_pose_close(tree.get(a, b, 270, mode="nearest"), p300)
    assert_pose_close(tree.get(a, b, 290, mode="previous"), p100)
    assert_pose_close(tree.get(a, b, 0, mode="latest"), p300)
    assert_pose_close(tree.get_latest(a, b), p300)

    # Fail-closed extrapolation by default.
    with pytest.raises(ValueError):
        tree.get(a, b, 99)
    with pytest.raises(ValueError):
        tree.get(a, b, 301)

    # Bounded clamp.
    assert_pose_close(tree.get(a, b, 95, max_extrapolation_ns=5), p100)
    assert_pose_close(tree.get(a, b, 305, max_extrapolation_ns=5), p300)
    with pytest.raises(ValueError):
        tree.get(a, b, 94, max_extrapolation_ns=5)

    # Negative max_extrapolation_ns and invalid mode strings raise ValueError.
    for bad_extrap in (-1, -2, -42):
        with pytest.raises(ValueError):
            tree.get(a, b, 200, max_extrapolation_ns=bad_extrap)
        with pytest.raises(ValueError):
            tree.get_at_version(a, b, 200, tree.current_version(), max_extrapolation_ns=bad_extrap)
        with pytest.raises(ValueError):
            tree.transform_points(
                a, b, 200, np.zeros((2, 3), dtype=np.float64), max_extrapolation_ns=bad_extrap
            )

    for bad_mode in ("cubic", "", "INTERP"):
        with pytest.raises(ValueError):
            tree.get(a, b, 200, mode=bad_mode)
        with pytest.raises(ValueError):
            tree.get_at_version(a, b, 200, tree.current_version(), mode=bad_mode)
        with pytest.raises(ValueError):
            tree.transform_points(a, b, 200, np.zeros((2, 3), dtype=np.float64), mode=bad_mode)


def test_get_at_version_and_remove_edge():
    tree = PoseTree()
    m = tree.frame("map")
    b = tree.frame("base")
    w = tree.frame("wrist")
    c = tree.frame("cam")

    p_mb = Pose3.from_xyz_rpy([1.0, 2.0, 0.0], [0.0, 0.0, 0.25])
    p_bw_1 = Pose3.from_xyz_rpy([0.1, 0.0, 0.3], [0.0, 0.1, 0.0])
    p_wc = Pose3.body_to_optical()

    tree.set(m, b, 100, p_mb)
    tree.set_static(b, w, p_bw_1)
    v1 = tree.set_static(w, c, p_wc)
    assert tree.current_version() == v1

    # Hot-reload static mount & remove leaf edge.
    p_bw_2 = Pose3.from_xyz_rpy([0.2, -0.05, 0.35], [0.1, -0.2, 0.3])
    v2 = tree.set_static(b, w, p_bw_2)
    v3 = tree.remove_edge(w, c)
    assert v3 > v2 > v1

    assert_pose_close(
        tree.get_at_version(m, c, 100, v1),
        p_mb.compose(p_bw_1).compose(p_wc),
    )
    assert_pose_close(
        tree.get_at_version(m, c, 100, v2),
        p_mb.compose(p_bw_2).compose(p_wc),
    )
    with pytest.raises(ValueError):
        tree.get_at_version(m, c, 100, v3)
    with pytest.raises(ValueError):
        tree.get(m, c, 100)


def test_wire_encode_and_apply_buffer_protocol():
    # Review Focus #2: bytes, bytearray, memoryview, unaligned memoryview(buf)[1:],
    # array.array, and pyarrow.Buffer (when available), plus corrupt/truncated/trailing rejection.
    producer = PoseTree()
    consumer = PoseTree()

    p_ba = Pose3.from_xyz_rpy([0.12, 0.0, 0.28], [0.0, 0.0, 0.4])
    p_ae_1 = Pose3.from_xyz_rpy([0.2, 0.1, 0.3], [0.0, 0.2, 0.1])
    p_ae_2 = Pose3.from_xyz_rpy([0.4, -0.1, 0.5], [0.1, -0.1, 0.3])

    static_pkt = dpt.encode_static_batch([("base_footprint", "arm_base", p_ba)])
    dyn_pkt = dpt.encode_dynamic_batch(
        [
            ("arm_base", "ee_link", 1000, p_ae_1),
            ("arm_base", "ee_link", 2000, p_ae_2),
        ]
    )
    manifest_pkt = dpt.encode_manifest(["base_footprint", "arm_base", "ee_link"])

    # Apply dynamic batch BEFORE manifest (creates unnamed placeholders), using unaligned memoryview[1:].
    padded_dyn = b"\xaa" + dyn_pkt
    unaligned_mv = memoryview(padded_dyn)[1:]
    assert consumer.apply_wire_bytes(unaligned_mv) == 2

    # Apply static batch via bytearray and odd-offset (+3) memoryview.
    assert consumer.apply_wire_bytes(bytearray(static_pkt)) == 1

    # Apply manifest via standard memoryview over array.array('B').
    arr_manifest = array.array("B", manifest_pkt)
    assert consumer.apply_wire_bytes(memoryview(arr_manifest)) == 3

    # Also test unaligned +3 offset memoryview and pyarrow.Buffer if pyarrow is installed.
    padded_static = b"\x01\x02\x03" + static_pkt + b"\xff"
    assert producer.apply_wire_bytes(memoryview(padded_static)[3:-1]) == 1
    assert producer.apply_wire_bytes(bytes(dyn_pkt)) == 2
    assert producer.apply_wire_bytes(arr_manifest) == 3

    try:
        import pyarrow as pa
    except ImportError:
        pa = None

    if pa is not None:
        pa_tree = PoseTree()
        pa_buf = pa.py_buffer(b"\x7f" + static_pkt)
        assert pa_tree.apply_wire_bytes(pa_buf.slice(1)) == 1
        assert pa_tree.apply_wire_bytes(pa.py_buffer(dyn_pkt)) == 2
        assert pa_tree.apply_wire_bytes(pa.py_buffer(manifest_pkt)) == 3
        assert_pose_close(
            pa_tree.get(pa_tree.frame("base_footprint"), pa_tree.frame("ee_link"), 1500),
            p_ba.compose(p_ae_1.slerp(p_ae_2, 0.5)),
        )

    assert consumer.find_frame("ee_link") is not None
    expected = p_ba.compose(p_ae_1.slerp(p_ae_2, 0.5))
    assert_pose_close(
        consumer.get(consumer.frame("base_footprint"), consumer.frame("ee_link"), 1500),
        expected,
    )

    # Remove edge over wire (using FrameKey ints and frame names).
    rem_pkt = PoseTree.encode_remove_batch([("arm_base", "ee_link")])
    assert consumer.apply_wire_bytes(memoryview(rem_pkt)) == 1
    with pytest.raises(ValueError):
        consumer.get(consumer.frame("base_footprint"), consumer.frame("ee_link"), 1500)

    # Also test 4-tuple static batch, FrameKey int keys, ctypes buffer, PEP 688 __buffer__, and error paths.
    k_a = dpt.frame_key_from_name("alpha")
    k_b = PoseTree.frame_key_from_name("beta")
    static_4_pkt = PoseTree.encode_static_batch([(k_a, k_b, 0, p_ba)])
    ctypes_buf = (ctypes.c_ubyte * len(static_4_pkt)).from_buffer_copy(static_4_pkt)
    c_tree = PoseTree()
    assert c_tree.apply_wire_bytes(ctypes_buf) == 1
    assert c_tree.apply_wire_bytes(dpt.encode_manifest(["alpha", "beta"])) == 2
    assert_pose_close(c_tree.get("alpha", "beta", 0), p_ba)
    assert c_tree.frame_name(c_tree.find_frame("alpha")) == "alpha"
    assert c_tree.frame_key(c_tree.find_frame("alpha")) == k_a

    if sys.version_info >= (3, 12):

        class CustomBuffer:
            def __init__(self, data: bytes):
                self._mv = memoryview(data)

            def __buffer__(self, flags):
                return self._mv

        custom_tree = PoseTree()
        assert custom_tree.apply_wire_bytes(CustomBuffer(static_4_pkt)) == 1

    # Passing str/bytes directly as batch iterable or wrong tuple length fails loudly.
    with pytest.raises(TypeError):
        dpt.encode_manifest("map")
    with pytest.raises(TypeError):
        dpt.encode_static_batch(b"map")
    with pytest.raises(ValueError):
        dpt.encode_static_batch([("a", "b")])
    with pytest.raises(TypeError):
        dpt.encode_remove_batch([(True, "b")])

    # String lookup in get() must not auto-create unknown frames.
    with pytest.raises(ValueError):
        c_tree.get("alpha", "never_registered", 0)
    assert c_tree.find_frame("never_registered") is None

    # Reject truncated, trailing, corrupt magic, non-contiguous memoryview, and invalid inputs.
    with pytest.raises(ValueError):
        consumer.apply_wire_bytes(static_pkt[:-1])
    with pytest.raises(ValueError):
        consumer.apply_wire_bytes(static_pkt + b"\x00")
    with pytest.raises(ValueError):
        consumer.apply_wire_bytes(b"BAD!" + static_pkt[4:])
    with pytest.raises(ValueError):
        consumer.apply_wire_bytes(b"")
    with pytest.raises(ValueError):
        consumer.apply_wire_bytes(memoryview(static_pkt)[::2])
    with pytest.raises(TypeError):
        consumer.apply_wire_bytes(12345)


def test_yaml_loaders(tmp_path):
    frames_yaml = tmp_path / "frames.yaml"
    frames_yaml.write_text(
        """transforms:
  - parent: base_footprint
    child: arm_base
    xyz: [0.15, 0.0, 0.35]
    rpy_rad: [0.0, 0.0, 1.5707963267948966]
  - parent: ee_link
    child: wrist_d405
    xyz: [0.03, 0.0, 0.05]
    rpy_deg: [0.0, -10.0, 0.0]
    optical: true
"""
    )

    robot_yaml = tmp_path / "robot.yaml"
    robot_yaml.write_text(
        """base:
  base_link:
    xyz: [0.0, 0.0, 0.12]
    rpy: [0.0, 0.0, 0.0]
sensors:
  lidar:
    mount:
      xyz: [0.18, 0.0, 0.30]
      rpy: [0.0, 0.05, 0.25]
    imu_in_lidar:
      xyz: [0.0, 0.0, -0.02]
      rpy: [0.1, -0.05, 1.5707963267948966]
"""
    )

    tree = PoseTree()
    # Accept both pathlib.Path and str paths.
    loaded_frames = tree.load_frames_yaml(frames_yaml)
    loaded_robot = tree.load_dora_nav_robot_yaml(str(robot_yaml))
    assert len(loaded_frames) == 3
    assert len(loaded_robot) == 3

    base = tree.find_frame("base_footprint")
    arm = tree.find_frame("arm_base")
    ee = tree.find_frame("ee_link")
    wrist_opt = tree.find_frame("wrist_d405_optical")
    imu = tree.find_frame("imu")
    assert all(x is not None for x in (base, arm, ee, wrist_opt, imu))

    assert_pose_close(
        tree.get(base, arm, 0),
        Pose3.from_xyz_rpy([0.15, 0.0, 0.35], [0.0, 0.0, math.pi / 2.0]),
    )
    assert_pose_close(
        tree.get(ee, wrist_opt, 0),
        Pose3.from_xyz_rpy_deg([0.03, 0.0, 0.05], [0.0, -10.0, 0.0]).compose(
            Pose3.body_to_optical()
        ),
    )
    expected_imu = Pose3.from_xyz_rpy([0.18, 0.0, 0.30], [0.0, 0.05, 0.25]).compose(
        Pose3.from_xyz_rpy([0.0, 0.0, -0.02], [0.1, -0.05, math.pi / 2.0])
    )
    assert_pose_close(tree.get(base, imu, 0), expected_imu)

    # Error cases: missing file and conflicting IMU mounts.
    with pytest.raises(OSError):
        tree.load_frames_yaml(tmp_path / "does_not_exist.yaml")

    conflict_yaml = tmp_path / "conflict.yaml"
    conflict_yaml.write_text(
        """sensors:
  lidar:
    mount:
      xyz: [0.1, 0.0, 0.3]
      rpy: [0.0, 0.0, 0.0]
    imu_in_lidar:
      xyz: [0.0, 0.0, -0.02]
      rpy: [0.0, 0.0, 0.0]
  imu:
    mount:
      xyz: [0.0, 0.0, 0.15]
      rpy: [0.0, 0.0, 0.0]
"""
    )
    with pytest.raises(ValueError):
        tree.load_dora_nav_robot_yaml(conflict_yaml)


def test_transform_points_f64_and_f32_zero_copy():
    tree = PoseTree()
    target = tree.frame("arm_base")
    source = tree.frame("wrist_d405_optical")

    p0 = Pose3.from_xyz_rpy([0.2, -0.4, 0.6], [0.1, -0.25, 0.7])
    p1 = Pose3.from_xyz_rpy([0.6, 0.2, 1.0], [-0.3, 0.15, 1.1])
    tree.set(target, source, 1000, p0)
    tree.set(target, source, 2000, p1)

    stamp = 1250
    pose = tree.get(target, source, stamp)
    mat = np.array(pose.to_matrix4())
    rot, trans = mat[:3, :3], mat[:3, 3]

    rng = np.random.default_rng(42)
    base_pts = rng.normal(size=(10000, 3)).astype(np.float64)
    expected = base_pts @ rot.T + trans

    # float64: inplace=False preserves input and returns transformed copy.
    pts64_copy = base_pts.copy()
    out64 = tree.transform_points(target, source, stamp, pts64_copy, inplace=False)
    assert out64.dtype == np.float64
    assert out64.shape == (10000, 3)
    assert out64.ctypes.data != pts64_copy.ctypes.data
    np.testing.assert_array_equal(pts64_copy, base_pts)
    np.testing.assert_allclose(out64, expected, atol=1e-12)

    # float64: inplace=True mutates original memory (true zero-copy).
    orig_ptr64 = pts64_copy.ctypes.data
    res64 = tree.transform_points(target, source, stamp, pts64_copy, inplace=True)
    assert res64 is pts64_copy
    assert res64.ctypes.data == orig_ptr64
    np.testing.assert_allclose(pts64_copy, expected, atol=1e-12)

    # float32: inplace=False & inplace=True (10000 points, GIL released).
    base_pts32 = base_pts.astype(np.float32)
    expected32 = (base_pts32.astype(np.float64) @ rot.T + trans).astype(np.float32)
    out32 = tree.transform_points(target, source, stamp, base_pts32, inplace=False)
    assert out32.dtype == np.float32
    assert out32.ctypes.data != base_pts32.ctypes.data
    np.testing.assert_allclose(out32, expected32, atol=1e-5)

    pts32_in = base_pts32.copy()
    orig_ptr32 = pts32_in.ctypes.data
    res32 = tree.transform_points(target, source, stamp, pts32_in, inplace=True)
    assert res32 is pts32_in
    assert res32.ctypes.data == orig_ptr32
    np.testing.assert_allclose(pts32_in, expected32, atol=1e-5)

    # Empty (0, 3) and small (N < 1024) + same-frame identity.
    empty = np.zeros((0, 3), dtype=np.float64)
    out_empty = tree.transform_points(target, source, stamp, empty, inplace=False)
    assert out_empty.shape == (0, 3)
    assert tree.transform_points(target, source, stamp, empty, inplace=True) is empty

    small = base_pts[:7].copy()
    out_same = tree.transform_points(target, target, stamp, small, inplace=False)
    np.testing.assert_array_equal(out_same, small)

    # Concurrent multi-threaded execution exercises GIL detachment cleanly.
    errors = []

    def worker():
        try:
            arr = base_pts[:2048].copy()
            tree.transform_points(target, source, stamp, arr, inplace=True)
            np.testing.assert_allclose(arr, expected[:2048], atol=1e-12)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_transform_points_rejects_bad_arrays_without_mutation():
    # Review Focus #4: non-contiguous strided slice, wrong shapes, read-only, bad dtype,
    # and tree query failure must raise ValueError cleanly without mutating memory.
    tree = PoseTree()
    a = tree.frame("a")
    b = tree.frame("b")
    c = tree.frame("disconnected")
    tree.set_static(a, b, Pose3.from_xyz_rpy([10.0, -5.0, 2.0], [0.2, -0.1, 0.5]))

    base = np.arange(30, dtype=np.float64).reshape(10, 3)
    snapshot = base.copy()

    # Non-contiguous strided slice pts[::2].
    strided = base[::2]
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, strided, inplace=True)
    np.testing.assert_array_equal(base, snapshot)
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, strided, inplace=False)
    np.testing.assert_array_equal(base, snapshot)

    # Fortran-contiguous (10, 3) and negative-stride column view.
    fortran = np.asfortranarray(base.copy())
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, fortran, inplace=True)
    np.testing.assert_array_equal(fortran, snapshot)
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, base[:, ::-1], inplace=True)
    np.testing.assert_array_equal(base, snapshot)

    # Wrong shapes: (10, 2), (10, 4), (10,), (2, 5, 3).
    for bad_arr in [
        np.zeros((10, 2), dtype=np.float64),
        np.zeros((10, 4), dtype=np.float64),
        np.zeros((10,), dtype=np.float64),
        np.zeros((2, 5, 3), dtype=np.float64),
    ]:
        before = bad_arr.copy()
        with pytest.raises(ValueError):
            tree.transform_points(a, b, 0, bad_arr, inplace=True)
        np.testing.assert_array_equal(bad_arr, before)
        with pytest.raises(ValueError):
            tree.transform_points(a, b, 0, bad_arr, inplace=False)

    # Read-only array rejected when inplace=True (without mutating), succeeds when inplace=False.
    ro = base.copy()
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, ro, inplace=True)
    np.testing.assert_array_equal(ro, snapshot)
    ro_out = tree.transform_points(a, b, 0, ro, inplace=False)
    assert ro_out.flags.writeable

    # Unsupported dtypes (int32, float16, non-native endianness >f8).
    for dtype in (np.int32, np.float16, ">f8"):
        bad_dtype = np.ones((4, 3), dtype=dtype)
        before = bad_dtype.tobytes()
        with pytest.raises(ValueError):
            tree.transform_points(a, b, 0, bad_dtype, inplace=True)
        assert bad_dtype.tobytes() == before

    # Unaligned float64 array rejected cleanly.
    raw = np.zeros(4 * 24 + 1, dtype=np.uint8)
    unaligned = np.frombuffer(raw[1:], dtype=np.float64).reshape(4, 3)
    unaligned_before = unaligned.tobytes()
    with pytest.raises(ValueError):
        tree.transform_points(a, b, 0, unaligned, inplace=True)
    assert unaligned.tobytes() == unaligned_before

    # Tree lookup error (disconnected) must not mutate points.
    pts_mut = base.copy()
    with pytest.raises(ValueError):
        tree.transform_points(a, c, 0, pts_mut, inplace=True)
    np.testing.assert_array_equal(pts_mut, snapshot)

    # Non-ndarray raises TypeError.
    with pytest.raises(TypeError):
        tree.transform_points(a, b, 0, [[1.0, 2.0, 3.0]])
