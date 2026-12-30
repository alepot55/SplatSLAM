"""Least squares on poses and points: one pose, a bundle of both, a graph of poses.

An observation is a pixel and, where the sensor gave one, a depth. The depth enters as a third residual whose
standard deviation grows with the square of the distance, as for every sensor that triangulates.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .geometry import adjoint, inverse, se3_exp, se3_log

CHI2_PIXEL, CHI2_DEPTH = 5.991, 7.815  # 95% of a chi-square with two and three degrees of freedom


def residuals(cam, P, uv, z, sigma, jacobian=True):
    """Whitened residuals of the camera-frame points P, and their derivative by P."""
    X, Y, Z = P.T
    front = Z > 0.05
    iz = 1 / np.where(front, Z, 1.0)
    w = 1 / sigma
    has = z > 0
    wd = np.where(has, 1 / (cam.depth_noise * np.where(has, z, 1.0) ** 2), 0.0)
    r = np.stack([(cam.fx * X * iz + cam.cx - uv[:, 0]) * w, (cam.fy * Y * iz + cam.cy - uv[:, 1]) * w, (Z - z) * wd], 1)
    r[~front] = 1e3
    if not jacobian:
        return r
    J = np.zeros((len(P), 3, 3))
    J[:, 0, 0], J[:, 0, 2] = cam.fx * iz * w, -cam.fx * X * iz * iz * w
    J[:, 1, 1], J[:, 1, 2] = cam.fy * iz * w, -cam.fy * Y * iz * iz * w
    J[:, 2, 2] = wd
    J[~front] = 0
    return r, J


def by_pose(J, P):
    """Chain rule: from the derivative by the point to the one by a left update of the pose."""
    out = np.empty((len(P), 3, 6))
    out[:, :, :3] = J
    x, y, z = P[:, 0, None], P[:, 1, None], P[:, 2, None]
    out[:, :, 3] = J[:, :, 2] * y - J[:, :, 1] * z
    out[:, :, 4] = J[:, :, 0] * z - J[:, :, 2] * x
    out[:, :, 5] = J[:, :, 1] * x - J[:, :, 0] * y
    return out


def huber(c2, d2):
    """Weight and cost of the squared residuals c2, with the bend at d2."""
    s = np.sqrt(np.maximum(c2, 1e-12) / d2)
    return np.where(s > 1, 1 / s, 1.0), np.where(s > 1, d2 * (2 * s - 1), c2)


def bounds(z):
    return np.where(z > 0, CHI2_DEPTH, CHI2_PIXEL)


def refine_pose(cam, T, X, uv, z, sigma, rounds=4, steps=6):
    """The pose that best explains the points X seen at uv. Returns it with the mask of the points that agree."""
    d2 = bounds(z)
    ok = np.ones(len(X), bool)
    for k in range(rounds):
        x, u, d, s, b = X[ok], uv[ok], z[ok], sigma[ok], d2[ok]
        if len(x) < 6:
            return T, np.zeros(len(X), bool)
        for _ in range(steps):
            P = x @ T[:3, :3].T + T[:3, 3]
            r, J = residuals(cam, P, u, d, s)
            w = huber((r * r).sum(1), b)[0] if k < rounds - 1 else np.ones(len(x))
            J = by_pose(J, P).reshape(-1, 6)
            Jw = J * np.repeat(w, 3)[:, None]
            step = np.linalg.solve(Jw.T @ J + 1e-6 * np.eye(6), -Jw.T @ r.reshape(-1))
            T = se3_exp(step) @ T
            if np.abs(step).max() < 1e-6:
                break
        r = residuals(cam, X @ T[:3, :3].T + T[:3, 3], uv, z, sigma, jacobian=False)
        ok = (r * r).sum(1) < d2
    return T, ok


def bundle(cam, poses, points, kf, pt, uv, z, sigma, fixed, steps=10, robust=True):
    """Bundle adjustment. Observation i is the point pt[i] seen by the camera kf[i]; cameras in `fixed` stay still.

    Returns the poses, the points and the squared residual of each observation.
    """
    poses, points = poses.copy(), points.copy()
    C, N = len(poses), len(points)
    free = np.flatnonzero(~fixed)
    slot = np.full(C, -1)
    slot[free] = np.arange(len(free))
    c = slot[kf]
    moving = np.flatnonzero(c >= 0)
    d2 = bounds(z)
    n = 6 * len(free)

    def camera_points(T, X):
        return np.einsum("nij,nj->ni", T[kf, :3, :3], X[pt]) + T[kf, :3, 3]

    def cost(T, X):
        r = residuals(cam, camera_points(T, X), uv, z, sigma, jacobian=False)
        c2 = (r * r).sum(1)
        return (huber(c2, d2)[1] if robust else c2).sum(), c2

    # The coupling block of each observation has a fixed place in a sparse matrix: only its values change.
    rows = (6 * c[moving, None, None] + np.arange(6)[None, :, None]).repeat(3, 2).ravel()
    cols = (3 * pt[moving, None, None] + np.arange(3)[None, None, :]).repeat(6, 1).ravel()

    lam, (now, c2) = 1e-4, cost(poses, points)
    for _ in range(steps):
        P = camera_points(poses, points)
        r, J = residuals(cam, P, uv, z, sigma)
        w = huber((r * r).sum(1), d2)[0] if robust else np.ones(len(r))
        Jp = J @ poses[kf, :3, :3]
        wJp = Jp * w[:, None, None]
        V = _sum(pt, np.einsum("nki,nkj->nij", wJp, Jp), N)
        gp = _sum(pt, np.einsum("nki,nk->ni", wJp, r), N)
        Jc = by_pose(J[moving], P[moving])
        wJc = Jc * w[moving, None, None]
        U = _sum(c[moving], np.einsum("nki,nkj->nij", wJc, Jc), len(free))
        gc = _sum(c[moving], np.einsum("nki,nk->ni", wJc, r[moving]), len(free))
        W = sparse.csr_matrix((np.einsum("nki,nkj->nij", wJc, Jp[moving]).ravel(), (rows, cols)), shape=(n, 3 * N))
        better = False
        for _ in range(5):
            Vi = np.linalg.inv(V + (lam * np.einsum("nii->n", V)[:, None, None] / 3 + 1e-9) * np.eye(3))
            Vs = sparse.bsr_matrix((Vi, np.arange(N), np.arange(N + 1)), shape=(3 * N, 3 * N)).tocsr()
            WV = W @ Vs
            S = -(WV @ W.T).toarray()
            i = np.arange(len(free))
            S.reshape(len(free), 6, len(free), 6)[i, :, i, :] += U
            S[np.arange(n), np.arange(n)] *= 1 + lam
            S[np.arange(n), np.arange(n)] += 1e-9
            try:
                dc = -cho_solve(cho_factor(S, overwrite_a=True, check_finite=False), gc.ravel() - WV @ gp.ravel())
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            dp = -(Vs @ (gp.ravel() + W.T @ dc)).reshape(N, 3)
            T = poses.copy()
            T[free] = se3_exp(dc.reshape(-1, 6)) @ poses[free]
            X = points + dp
            new, new_c2 = cost(T, X)
            if new < now:
                better = True
                break
            lam *= 10
        if not better:
            break
        gain, poses, points, now, c2 = (now - new) / max(now, 1e-12), T, X, new, new_c2
        lam = max(lam / 10, 1e-9)
        if gain < 1e-4:
            break
    return poses, points, c2


def _sum(index, values, size):
    """Sum of the rows of `values` that share an index."""
    flat = values.reshape(len(values), -1)
    m = sparse.csr_matrix((np.ones(len(index)), index, np.arange(len(index) + 1)), shape=(len(index), size))
    return (m.T @ flat).reshape((size,) + values.shape[1:])


def pose_graph(poses, i, j, relative, weight, fixed=0, steps=20):
    """Poses `Tcw` that best agree with the measured `relative[k] = T[i] @ inv(T[j])`."""
    poses = poses.copy()
    n = len(poses)
    for _ in range(steps):
        E = inverse(relative) @ poses[i] @ inverse(poses[j])
        r = se3_log(E)
        # Left updates of both poses; the derivative of the logarithm is taken as the identity, true near agreement.
        A = adjoint(inverse(relative))
        B = -adjoint(E)
        H = np.zeros((n, 6, n, 6))
        g = np.zeros((n, 6))
        w = weight[:, None, None]
        for a, Ja in ((i, A), (j, B)):
            np.add.at(g, a, (weight[:, None] * np.einsum("nki,nk->ni", Ja, r)))
            for b, Jb in ((i, A), (j, B)):
                np.add.at(H.transpose(0, 2, 1, 3), (a, b), w * np.einsum("nki,nkj->nij", Ja, Jb))
        keep = np.delete(np.arange(n), fixed)
        H = H[keep][:, :, keep].reshape(6 * len(keep), -1)
        step = np.linalg.solve(H + 1e-9 * np.eye(len(H)), -g[keep].ravel()).reshape(-1, 6)
        poses[keep] = se3_exp(step) @ poses[keep]
        if np.abs(step).max() < 1e-6:
            break
    return poses
