use bytemuck::{Pod, Zeroable};

use crate::error::PoseTreeError;

const QUAT_NORM_SQ_MIN: f64 = 1e-12;
const SLERP_DOT_THRESHOLD: f64 = 1.0 - 1e-9;

#[inline]
fn all_finite(vals: &[f64]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> Option<[f64; 4]> {
    if !all_finite(&q) {
        return None;
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq < QUAT_NORM_SQ_MIN {
        return None;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    Some([
        q[0] * inv_norm,
        q[1] * inv_norm,
        q[2] * inv_norm,
        q[3] * inv_norm,
    ])
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

#[inline]
fn quat_rotate_vec(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [qx, qy, qz, qw] = q;
    let [vx, vy, vz] = v;
    let tx = 2.0 * (qy * vz - qz * vy);
    let ty = 2.0 * (qz * vx - qx * vz);
    let tz = 2.0 * (qx * vy - qy * vx);
    [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]
}

/// Rigid-body SE(3) transform with `[x, y, z]` meters and `[x, y, z, w]` unit quaternion.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Pose3 {
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
}

impl Pose3 {
    /// Body-to-optical transform (`xyzw = [-0.5, 0.5, -0.5, 0.5]`), mapping
    /// optical axes (Z-forward, X-right, Y-down) into body axes (X-forward, Y-left, Z-up).
    pub const BODY_TO_OPTICAL: Self = Self {
        translation: [0.0, 0.0, 0.0],
        rotation: [-0.5, 0.5, -0.5, 0.5],
    };

    /// Returns the identity SE(3) transform.
    pub const fn identity() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Validates translation/rotation finiteness and normalizes the quaternion.
    pub fn new(translation: [f64; 3], rotation: [f64; 4]) -> Result<Self, PoseTreeError> {
        if !all_finite(&translation) {
            return Err(PoseTreeError::InvalidPose);
        }
        let rotation = quat_normalize(rotation).ok_or(PoseTreeError::InvalidPose)?;
        Ok(Self {
            translation,
            rotation,
        })
    }

    /// Constructs a pose from translation `[x, y, z]` (meters) and Euler angles
    /// `[roll, pitch, yaw]` (radians) using `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
    pub fn from_xyz_rpy(xyz: [f64; 3], rpy_rad: [f64; 3]) -> Result<Self, PoseTreeError> {
        if !all_finite(&xyz) || !all_finite(&rpy_rad) {
            return Err(PoseTreeError::InvalidPose);
        }
        let [roll, pitch, yaw] = rpy_rad;
        let (sr, cr) = (0.5 * roll).sin_cos();
        let (sp, cp) = (0.5 * pitch).sin_cos();
        let (sy, cy) = (0.5 * yaw).sin_cos();

        let q = [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ];
        Self::new(xyz, q)
    }

    /// Constructs a pose from translation `[x, y, z]` (meters) and Euler angles
    /// `[roll, pitch, yaw]` (degrees) using `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
    pub fn from_xyz_rpy_deg(xyz: [f64; 3], rpy_deg: [f64; 3]) -> Result<Self, PoseTreeError> {
        Self::from_xyz_rpy(
            xyz,
            [
                rpy_deg[0].to_radians(),
                rpy_deg[1].to_radians(),
                rpy_deg[2].to_radians(),
            ],
        )
    }

    /// Composes `self` followed by `rhs` (`T_self * T_rhs`).
    pub fn compose(&self, rhs: &Self) -> Self {
        let rotated = quat_rotate_vec(self.rotation, rhs.translation);
        let raw_q = quat_mul(self.rotation, rhs.rotation);
        let rotation = quat_normalize(raw_q).unwrap_or(raw_q);
        Self {
            translation: [
                self.translation[0] + rotated[0],
                self.translation[1] + rotated[1],
                self.translation[2] + rotated[2],
            ],
            rotation,
        }
    }

    /// Returns the SE(3) inverse `T^{-1}`.
    pub fn inverse(&self) -> Self {
        let raw_inv = [
            -self.rotation[0],
            -self.rotation[1],
            -self.rotation[2],
            self.rotation[3],
        ];
        let q_inv = quat_normalize(raw_inv).unwrap_or(raw_inv);
        let neg_t = [
            -self.translation[0],
            -self.translation[1],
            -self.translation[2],
        ];
        Self {
            translation: quat_rotate_vec(q_inv, neg_t),
            rotation: q_inv,
        }
    }

    /// Transforms a 3D point `p` by `R * p + t`.
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let r = quat_rotate_vec(self.rotation, p);
        [
            self.translation[0] + r[0],
            self.translation[1] + r[1],
            self.translation[2] + r[2],
        ]
    }

    /// Converts to a row-major 4x4 homogeneous transformation matrix.
    pub fn to_matrix4(&self) -> [[f64; 4]; 4] {
        let [x, y, z, w] = quat_normalize(self.rotation).unwrap_or(self.rotation);
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        [
            [
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                self.translation[0],
            ],
            [
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                self.translation[1],
            ],
            [
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
                self.translation[2],
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    /// Interpolates linearly on translation and along the shortest quaternion arc.
    pub fn slerp(&self, other: &Self, alpha: f64) -> Self {
        let translation = [
            self.translation[0] + alpha * (other.translation[0] - self.translation[0]),
            self.translation[1] + alpha * (other.translation[1] - self.translation[1]),
            self.translation[2] + alpha * (other.translation[2] - self.translation[2]),
        ];

        let q0 = quat_normalize(self.rotation).unwrap_or(self.rotation);
        let mut q1 = quat_normalize(other.rotation).unwrap_or(other.rotation);
        let mut dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
        if dot < 0.0 {
            q1 = [-q1[0], -q1[1], -q1[2], -q1[3]];
            dot = -dot;
        }
        dot = dot.min(1.0);

        let raw_q = if dot > SLERP_DOT_THRESHOLD {
            [
                q0[0] + alpha * (q1[0] - q0[0]),
                q0[1] + alpha * (q1[1] - q0[1]),
                q0[2] + alpha * (q1[2] - q0[2]),
                q0[3] + alpha * (q1[3] - q0[3]),
            ]
        } else {
            let theta_0 = dot.acos();
            let sin_theta_0 = theta_0.sin();
            let theta = theta_0 * alpha;
            let s0 = (theta_0 - theta).sin() / sin_theta_0;
            let s1 = theta.sin() / sin_theta_0;
            [
                s0 * q0[0] + s1 * q1[0],
                s0 * q0[1] + s1 * q1[1],
                s0 * q0[2] + s1 * q1[2],
                s0 * q0[3] + s1 * q1[3],
            ]
        };

        Self {
            translation,
            rotation: quat_normalize(raw_q).unwrap_or(raw_q),
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    fn assert_vec3_close(a: [f64; 3], b: [f64; 3], tol: f64) {
        for i in 0..3 {
            assert!(
                (a[i] - b[i]).abs() <= tol,
                "vec3 mismatch at index {i}: {} vs {} (tol {tol})",
                a[i],
                b[i]
            );
        }
    }

    fn assert_mat4_close(a: [[f64; 4]; 4], b: [[f64; 4]; 4], tol: f64) {
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (a[r][c] - b[r][c]).abs() <= tol,
                    "mat4 mismatch at [{r}][{c}]: {} vs {} (tol {tol})",
                    a[r][c],
                    b[r][c]
                );
            }
        }
    }

    fn assert_pose_close(a: &Pose3, b: &Pose3, tol: f64) {
        assert_vec3_close(a.translation, b.translation, tol);
        let dot: f64 = (0..4).map(|i| a.rotation[i] * b.rotation[i]).sum();
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        for i in 0..4 {
            assert!(
                (a.rotation[i] - sign * b.rotation[i]).abs() <= tol,
                "quat mismatch at index {i}: {:?} vs {:?} (tol {tol})",
                a.rotation,
                b.rotation
            );
        }
    }

    #[test]
    fn test_pose3_layout_56_bytes() {
        assert_eq!(size_of::<Pose3>(), 56);
        assert_eq!(align_of::<Pose3>(), 8);
    }

    #[test]
    fn test_pose3_compose_inverse_identity() {
        let a = Pose3::from_xyz_rpy([1.2, -0.4, 0.75], [0.15, -0.4, 1.1]).unwrap();
        let b = Pose3::from_xyz_rpy([-0.3, 2.5, -1.0], [-0.5, 0.25, -0.8]).unwrap();
        let c = Pose3::from_xyz_rpy([0.4, 0.1, 0.9], [0.9, 0.3, 0.2]).unwrap();

        let id = a.compose(&a.inverse());
        assert_pose_close(&id, &Pose3::identity(), 1e-12);

        let inv_a = a.inverse().compose(&a);
        assert_pose_close(&inv_a, &Pose3::identity(), 1e-12);

        let left = a.compose(&b).compose(&c);
        let right = a.compose(&b.compose(&c));
        assert_pose_close(&left, &right, 1e-12);
    }

    #[test]
    fn test_pose3_rpy_rz_ry_rx() {
        let xyz = [1.0, 2.0, 3.0];
        let roll = 0.2_f64;
        let pitch = -0.3_f64;
        let yaw = 0.5_f64;

        let pose = Pose3::from_xyz_rpy(xyz, [roll, pitch, yaw]).unwrap();
        let mat = pose.to_matrix4();

        let (sr, cr) = roll.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();

        let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
        let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
        let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];

        let mut ry_rx = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    ry_rx[i][j] += ry[i][k] * rx[k][j];
                }
            }
        }
        let mut r_expected = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    r_expected[i][j] += rz[i][k] * ry_rx[k][j];
                }
            }
        }

        let expected_mat = [
            [r_expected[0][0], r_expected[0][1], r_expected[0][2], xyz[0]],
            [r_expected[1][0], r_expected[1][1], r_expected[1][2], xyz[1]],
            [r_expected[2][0], r_expected[2][1], r_expected[2][2], xyz[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_mat4_close(mat, expected_mat, 1e-12);

        let deg_pose = Pose3::from_xyz_rpy_deg(
            xyz,
            [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()],
        )
        .unwrap();
        assert_pose_close(&pose, &deg_pose, 1e-12);
    }

    #[test]
    fn test_pose3_body_to_optical() {
        assert_vec3_close(
            Pose3::BODY_TO_OPTICAL.transform_point([0.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0],
            1e-12,
        );
        assert_vec3_close(
            Pose3::BODY_TO_OPTICAL.transform_point([1.0, 0.0, 0.0]),
            [0.0, -1.0, 0.0],
            1e-12,
        );
        assert_vec3_close(
            Pose3::BODY_TO_OPTICAL.transform_point([0.0, 1.0, 0.0]),
            [0.0, 0.0, -1.0],
            1e-12,
        );
    }

    #[test]
    fn test_pose3_slerp_antipodal_shortest_arc() {
        let q = Pose3::from_xyz_rpy([0.0, 0.0, 0.0], [0.1, -0.2, 0.7]).unwrap();
        let neg_q = Pose3 {
            translation: q.translation,
            rotation: [
                -q.rotation[0],
                -q.rotation[1],
                -q.rotation[2],
                -q.rotation[3],
            ],
        };
        let mid = q.slerp(&neg_q, 0.5);
        assert_pose_close(&mid, &q, 1e-12);

        let yaw0 = Pose3::identity();
        let yaw90 =
            Pose3::from_xyz_rpy([2.0, 4.0, 6.0], [0.0, 0.0, core::f64::consts::FRAC_PI_2]).unwrap();
        let yaw45 =
            Pose3::from_xyz_rpy([1.0, 2.0, 3.0], [0.0, 0.0, core::f64::consts::FRAC_PI_4]).unwrap();
        let slerped = yaw0.slerp(&yaw90, 0.5);
        assert_pose_close(&slerped, &yaw45, 1e-12);
    }

    #[test]
    fn test_pose3_rejects_nan_inf_zero_quat() {
        assert_eq!(
            Pose3::new([f64::NAN, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
            Err(PoseTreeError::InvalidPose)
        );
        assert_eq!(
            Pose3::new([0.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0, 1.0]),
            Err(PoseTreeError::InvalidPose)
        );
        assert_eq!(
            Pose3::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            Err(PoseTreeError::InvalidPose)
        );
        assert_eq!(
            Pose3::new([0.0, 0.0, 0.0], [1e-9, 0.0, 0.0, 0.0]),
            Err(PoseTreeError::InvalidPose)
        );

        let normalized = Pose3::new([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 2.0]).unwrap();
        assert_pose_close(
            &normalized,
            &Pose3 {
                translation: [1.0, 2.0, 3.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
            },
            1e-12,
        );

        assert_eq!(
            Pose3::from_xyz_rpy([0.0, 0.0, f64::NAN], [0.0, 0.0, 0.0]),
            Err(PoseTreeError::InvalidPose)
        );
        assert_eq!(
            Pose3::from_xyz_rpy_deg([0.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]),
            Err(PoseTreeError::InvalidPose)
        );
    }

    #[test]
    fn test_pose3_slerp_endpoints_and_small_angle() {
        let a = Pose3::from_xyz_rpy([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]).unwrap();
        let b = Pose3::from_xyz_rpy([4.0, 5.0, 6.0], [0.1 + 1e-11, 0.2, 0.3]).unwrap();

        assert_pose_close(&a.slerp(&b, 0.0), &a, 1e-12);
        assert_pose_close(&a.slerp(&b, 1.0), &b, 1e-12);
        let mid = a.slerp(&b, 0.5);
        assert_vec3_close(mid.translation, [2.5, 3.5, 4.5], 1e-12);
    }

    #[test]
    fn test_pose3_bytemuck_pod_roundtrip() {
        let pose = Pose3::from_xyz_rpy([0.5, -0.25, 1.0], [0.1, -0.2, 0.3]).unwrap();
        let bytes: &[u8] = bytemuck::bytes_of(&pose);
        assert_eq!(bytes.len(), 56);
        let recovered: &Pose3 = bytemuck::from_bytes(bytes);
        assert_eq!(*recovered, pose);
        assert_eq!(Pose3::zeroed().translation, [0.0, 0.0, 0.0]);
    }
}
