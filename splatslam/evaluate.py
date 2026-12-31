"""Error of a trajectory against the ground truth."""

import numpy as np

from .geometry import quaternion, rotation


def align(a, b):
    """The rotation and translation that take the points `a` closest to `b`. No scale."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, mb - R @ ma


def associate(times, truth, max_gap=0.02):
    """For each time, the index of the nearest pose of the ground truth, or -1 if none is within `max_gap` seconds."""
    k = np.clip(np.searchsorted(truth[0], times), 1, len(truth[0]) - 1)
    k -= (times - truth[0][k - 1]) < (truth[0][k] - times)
    return np.where(np.abs(truth[0][k] - times) <= max_gap, k, -1)


def ate(times, poses, truth):
    """Absolute trajectory error in centimetres, root mean square, after one rigid alignment."""
    k = associate(times, truth)
    ok = k >= 0
    if ok.sum() < 3:
        raise ValueError("fewer than three poses have a ground truth")
    p, g = poses[ok, :3, 3], truth[1][k[ok], :3, 3]
    R, t = align(p, g)
    e = np.linalg.norm(p @ R.T + t - g, axis=1) * 100
    return {"rmse_cm": float(np.sqrt((e**2).mean())), "max_cm": float(e.max()), "frames": int(ok.sum())}


def write_tum(path, times, poses):
    q = quaternion(poses[:, :3, :3])
    np.savetxt(path, np.column_stack([times, poses[:, :3, 3], q]), fmt="%.6f")


def read_tum(path):
    g = np.loadtxt(path).reshape(-1, 8)
    poses = np.tile(np.eye(4), (len(g), 1, 1))
    poses[:, :3, 3], poses[:, :3, :3] = g[:, 1:4], rotation(g[:, 4:8])
    return g[:, 0], poses
