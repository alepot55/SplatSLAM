"""Rigid transforms and the pinhole camera, on NumPy arrays.

A pose is a 4x4 matrix that takes world points to the camera (`Tcw`), unless the name says otherwise.
A pose update is a 6-vector, translation then rotation, applied on the left.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion: tuple = ()  # k1 k2 p1 p2 k3, as OpenCV
    depth_noise: float = 0.01  # standard deviation of the depth at one metre; it grows with the square
    readout: float = 0.0  # share of the time between two frames in which a rolling shutter reads the rows

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def undistort(self, uv):
        if not any(self.distortion) or len(uv) == 0:
            return uv
        d = np.array(self.distortion, dtype=np.float64)
        return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), self.K, d, P=self.K).reshape(-1, 2)

    def back_project(self, uv, z):
        return np.stack([(uv[:, 0] - self.cx) / self.fx * z, (uv[:, 1] - self.cy) / self.fy * z, z], 1)


def skew(v):
    v = np.asarray(v)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def se3_exp(xi):
    """(..., 6) to (..., 4, 4)."""
    xi = np.asarray(xi, dtype=np.float64)
    rho, phi = xi[..., :3], xi[..., 3:]
    th2 = (phi * phi).sum(-1)[..., None, None]
    th = np.sqrt(th2)
    small = th < 1e-4
    safe = np.where(small, 1.0, th)
    a = np.where(small, 1 - th2 / 6, np.sin(safe) / safe)
    b = np.where(small, 0.5 - th2 / 24, (1 - np.cos(safe)) / safe**2)
    c = np.where(small, 1 / 6 - th2 / 120, (safe - np.sin(safe)) / safe**3)
    W = skew(phi)
    W2 = W @ W
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = np.eye(3) + a * W + b * W2
    T[..., :3, 3] = ((np.eye(3) + b * W + c * W2) @ rho[..., None])[..., 0]
    T[..., 3, 3] = 1
    return T


def so3_log(R):
    """(..., 3, 3) to (..., 3)."""
    q = quaternion(R)
    v, w = q[..., :3], q[..., 3:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(n < 1e-8, 2.0, 2 * np.arctan2(n, w) / np.where(n < 1e-8, 1, n))
    return k * v


def se3_log(T):
    """(..., 4, 4) to (..., 6)."""
    phi = so3_log(T[..., :3, :3])
    th2 = (phi * phi).sum(-1)[..., None, None]
    th = np.sqrt(th2)
    small = th < 1e-4
    safe = np.where(small, 1.0, th)
    k = np.where(small, 1 / 12, 1 / safe**2 - (1 + np.cos(safe)) / (2 * safe * np.where(small, 1, np.sin(safe))))
    W = skew(phi)
    rho = (np.eye(3) - 0.5 * W + k * (W @ W)) @ T[..., :3, 3:]
    return np.concatenate([rho[..., 0], phi], -1)


def inverse(T):
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = R
    out[..., :3, 3] = -(R @ T[..., :3, 3:])[..., 0]
    out[..., 3, 3] = 1
    return out


def adjoint(T):
    R, t = T[..., :3, :3], T[..., :3, 3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = A[..., 3:, 3:] = R
    A[..., :3, 3:] = skew(t) @ R
    return A


def quaternion(R):
    """Rotations (..., 3, 3) to unit quaternions x y z w, with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    m = R.reshape(-1, 3, 3)
    t = np.trace(m, axis1=1, axis2=2)
    d = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], t], 1)
    k = d.argmax(1)
    q = np.zeros((len(m), 4))
    for a in range(3):
        i = np.flatnonzero(k == a)
        b, c = (a + 1) % 3, (a + 2) % 3
        q[i, a] = 1 + m[i, a, a] - m[i, b, b] - m[i, c, c]
        q[i, b] = m[i, b, a] + m[i, a, b]
        q[i, c] = m[i, c, a] + m[i, a, c]
        q[i, 3] = m[i, c, b] - m[i, b, c]
    i = np.flatnonzero(k == 3)
    q[i] = np.stack([m[i, 2, 1] - m[i, 1, 2], m[i, 0, 2] - m[i, 2, 0], m[i, 1, 0] - m[i, 0, 1], 1 + t[i]], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 3] < 0] *= -1
    return q.reshape(R.shape[:-2] + (4,))


def rotation(q):
    """Quaternions x y z w (..., 4) to rotations (..., 3, 3)."""
    x, y, z, w = np.moveaxis(np.asarray(q, float) / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1,
    ).reshape(x.shape + (3, 3))  # fmt: skip
