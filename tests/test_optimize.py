import numpy as np
import pytest

from splatslam.geometry import adjoint, inverse, quaternion, rotation, se3_exp, se3_log
from splatslam.optimize import bundle, by_pose, pose_graph, refine_pose, residuals


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def scene(camera, rng, cameras=6, points=200, pixel=0.3):
    T = se3_exp(rng.normal(size=(cameras, 6)) * 0.08)
    X = rng.uniform([-1, -0.7, 2], [1, 0.7, 4], (points, 3))
    kf, pt = np.repeat(np.arange(cameras), points), np.tile(np.arange(points), cameras)
    P = np.einsum("nij,nj->ni", T[kf, :3, :3], X[pt]) + T[kf, :3, 3]
    uv = np.stack([camera.fx * P[:, 0] / P[:, 2] + camera.cx, camera.fy * P[:, 1] / P[:, 2] + camera.cy], 1)
    z = P[:, 2] + rng.normal(size=len(P)) * camera.depth_noise * P[:, 2] ** 2
    return T, X, kf, pt, uv + rng.normal(size=uv.shape) * pixel, z


def far(A, B):
    return np.abs(se3_log(A @ inverse(B))).max()


def test_exp_and_log_undo_each_other(rng):
    xi = np.concatenate([rng.uniform(-1.7, 1.7, (50, 6)), rng.normal(size=(10, 6)) * 1e-7, np.zeros((1, 6))])
    np.testing.assert_allclose(se3_log(se3_exp(xi)), xi, atol=1e-9)
    T = se3_exp(xi)
    np.testing.assert_allclose(inverse(T) @ T, np.tile(np.eye(4), (len(T), 1, 1)), atol=1e-12)
    np.testing.assert_allclose(rotation(quaternion(T[:, :3, :3])), T[:, :3, :3], atol=1e-12)


def test_adjoint(rng):
    T, xi = se3_exp(rng.normal(size=6)), rng.normal(size=6) * 0.3
    np.testing.assert_allclose(T @ se3_exp(xi) @ inverse(T), se3_exp(adjoint(T) @ xi), atol=1e-9)


def test_derivatives_match_finite_differences(camera, rng):
    P = rng.uniform([-1, -1, 1], [1, 1, 4], (20, 3))
    uv, z, sigma = rng.uniform(0, 200, (20, 2)), np.where(np.arange(20) % 3, 2.0, 0.0), np.full(20, 0.7)
    r, J = residuals(camera, P, uv, z, sigma)
    J = by_pose(J, P)
    for k in range(6):
        step = np.zeros(6)
        step[k] = 1e-6
        E = se3_exp(step)
        moved = residuals(camera, P @ E[:3, :3].T + E[:3, 3], uv, z, sigma, jacobian=False)
        np.testing.assert_allclose((moved - r) / 1e-6, J[:, :, k], rtol=1e-3, atol=1e-2)


def test_pose_with_a_third_of_the_points_wrong(camera, rng):
    T, X, kf, pt, uv, z = scene(camera, rng, cameras=1)
    wrong = rng.permutation(len(X))[: len(X) // 3]
    uv[wrong] += rng.uniform(15, 60, (len(wrong), 2))
    got, ok = refine_pose(camera, se3_exp(rng.normal(size=6) * 0.02) @ T[0], X, uv, z, np.full(len(X), 0.5))
    assert far(got, T[0]) < 0.004
    assert not ok[wrong].any()


def test_bundle_recovers_poses_and_points(camera, rng):
    T, X, kf, pt, uv, z = scene(camera, rng)
    start = T.copy()
    start[1:] = se3_exp(rng.normal(size=(len(T) - 1, 6)) * 0.02) @ T[1:]
    fixed = np.arange(len(T)) == 0
    A, Y, _ = bundle(camera, start, X + rng.normal(size=X.shape) * 0.02, kf, pt, uv, z, np.full(len(uv), 0.3), fixed, 20)
    assert far(start, T) > 0.03
    assert far(A, T) < 0.003
    np.testing.assert_array_equal(A[0], T[0])
    assert np.median(np.linalg.norm(Y - X, axis=1)) < 0.005


def test_pose_graph_spreads_the_error_of_a_loop(rng):
    n = 12
    T = np.array([se3_exp([0, 0, 0, 0, 2 * np.pi * i / n, 0]) @ se3_exp([1.0, 0, 0, 0, 0, 0]) for i in range(n)])
    drift = T.copy()
    for i in range(1, n):
        drift[i] = se3_exp([0.01, 0, 0.01, 0, 0.01, 0]) @ T[i] @ inverse(T[i - 1]) @ drift[i - 1]
    i, j = np.arange(1, n), np.arange(n - 1)
    relative = drift[i] @ inverse(drift[j])
    i, j = np.append(i, n - 1), np.append(j, 0)
    relative = np.concatenate([relative, (T[-1] @ inverse(T[0]))[None]])
    got = pose_graph(drift, i, j, relative, np.ones(n))
    assert far(got, T) < 0.5 * far(drift, T)
    assert far(got[-1] @ inverse(got[0]), T[-1] @ inverse(T[0])) < 0.3 * far(drift[-1], T[-1])
