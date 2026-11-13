"""SE(3) rigid-body kinematics, Lie algebra exp/log, and 6-DoF poses."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix [v]_x of a 3-vector."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def unskew(S: np.ndarray) -> np.ndarray:
    """Extract the 3-vector from a 3x3 skew-symmetric matrix."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map from so(3) rotation vector (rad) to SO(3) 3x3 matrix."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        # First-order + second-order Taylor expansion near theta = 0
        K = skew(omega)
        return np.eye(3, dtype=np.float64) + K + 0.5 * (K @ K)
    axis = omega / theta
    K = skew(axis)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map from SO(3) 3x3 matrix to so(3) rotation vector (rad)."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-12:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    if np.pi - theta < 1e-6:
        # Near pi rotation: extract axis from symmetric part (R + I) / 2
        diag = np.clip(0.5 * (np.diag(R) + 1.0), 0.0, 1.0)
        idx = int(np.argmax(diag))
        col = R[:, idx].copy()
        col[idx] += 1.0
        axis = col / max(float(np.linalg.norm(col)), 1e-12)
        return theta * axis
    factor = theta / (2.0 * np.sin(theta))
    return factor * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map from se(3) twist [rho(3), omega(3)] to 4x4 SE(3) matrix."""
    xi = np.asarray(xi, dtype=np.float64)
    rho = xi[:3]
    omega = xi[3:]
    theta = float(np.linalg.norm(omega))
    R = so3_exp(omega)
    if theta < 1e-12:
        K = skew(omega)
        V = np.eye(3, dtype=np.float64) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    else:
        K = skew(omega / theta)
        V = (
            np.eye(3, dtype=np.float64)
            + ((1.0 - np.cos(theta)) / theta) * K
            + ((theta - np.sin(theta)) / theta) * (K @ K)
        )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """Logarithmic map from 4x4 SE(3) matrix to se(3) twist [rho(3), omega(3)]."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    omega = so3_log(R)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        K = skew(omega)
        V_inv = np.eye(3, dtype=np.float64) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    else:
        K = skew(omega / theta)
        half_cot = 0.5 * theta / np.tan(0.5 * theta)
        V_inv = (
            np.eye(3, dtype=np.float64)
            - 0.5 * skew(omega)
            + ((1.0 - half_cot) / (theta * theta)) * (skew(omega) @ skew(omega))
        )
    rho = V_inv @ t
    return np.concatenate([rho, omega])


def euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Convert intrinsic/extrinsic XYZ Euler angles (rad) Rz @ Ry @ Rx to 3x3 matrix."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def matrix_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """Extract XYZ Euler angles (rx, ry, rz) in rad from SO(3) matrix R = Rz @ Ry @ Rx."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = float(np.arcsin(sy))
    if abs(abs(sy) - 1.0) > 1e-9:
        rx = float(np.arctan2(R[2, 1], R[2, 2]))
        rz = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        rx = float(np.arctan2(-R[1, 2], R[1, 1]))
        rz = 0.0
    return rx, ry, rz


@dataclass
class Pose6D:
    """6-DoF rigid-body pose in millimeters and radians (XYZ Euler)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    def to_matrix(self) -> np.ndarray:
        """Return 4x4 homogeneous transformation matrix T in SE(3)."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = euler_xyz_to_matrix(self.rx, self.ry, self.rz)
        T[:3, 3] = [self.x, self.y, self.z]
        return T

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> "Pose6D":
        """Construct Pose6D from 4x4 homogeneous transformation matrix."""
        T = np.asarray(T, dtype=np.float64)
        rx, ry, rz = matrix_to_euler_xyz(T[:3, :3])
        return cls(
            x=float(T[0, 3]),
            y=float(T[1, 3]),
            z=float(T[2, 3]),
            rx=rx,
            ry=ry,
            rz=rz,
        )

    def apply_right_twist(self, xi: np.ndarray) -> "Pose6D":
        """Return updated Pose6D via right-multiplicative Lie perturbation T @ exp(xi)."""
        T_new = self.to_matrix() @ se3_exp(xi)
        return Pose6D.from_matrix(T_new)

    def translation(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def rotation_matrix(self) -> np.ndarray:
        return euler_xyz_to_matrix(self.rx, self.ry, self.rz)

    def to_dict(self) -> dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "rx": float(self.rx),
            "ry": float(self.ry),
            "rz": float(self.rz),
        }
