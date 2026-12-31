import dataclasses

import numpy as np

from splatslam.evaluate import align, ate, read_tum, write_tum
from splatslam.geometry import inverse, se3_exp, se3_log
from splatslam.tracker import Settings, Tracker


def path(n, turn=2 * np.pi):
    """Around the room and back to the start, looking outwards."""
    a = np.linspace(0, turn, n)
    W = np.tile(np.eye(4), (n, 1, 1))
    W[:, :3, :3] = se3_exp(np.stack([0 * a, 0 * a, 0 * a, 0 * a, a, 0 * a], 1))[:, :3, :3]
    W[:, :3, 3] = np.stack([0.5 * np.sin(a), 0.1 * np.sin(2 * a), 0.5 * np.cos(a)], 1)
    return inverse(W)


def error(tracker, T, poses=None):
    t = np.arange(len(T)) / 30
    return ate(t, tracker.poses() if poses is None else poses, (t, inverse(T)))["rmse_cm"]


def follow(camera, frames, **settings):
    tracker = Tracker(camera, Settings(features=500, **settings))
    for rgb, depth in frames:
        tracker.track(rgb, depth)
    return tracker


def test_follows_the_camera_around_a_room_and_closes_the_loop(camera, room):
    T = path(120)
    tracker = follow(camera, [room(p) for p in T])
    tracker.adjust_all()
    assert all(f.tracked for f in tracker.frames)
    assert tracker.loops, "the last frames see the place of the first ones"
    assert error(tracker, T) < 0.5
    assert len(tracker.keyframes) < 80


def test_finds_itself_again_after_dark_frames(camera, room):
    T = path(40, turn=np.pi / 2)
    frames = [room(p) for p in T]
    for i in range(20, 24):
        frames[i] = np.zeros_like(frames[i][0]), np.zeros_like(frames[i][1])
    tracker = follow(camera, frames)
    lost = [i for i, f in enumerate(tracker.frames) if not f.tracked]
    assert lost == [20, 21, 22, 23]
    seen = np.setdiff1d(np.arange(40), lost)
    p, g = tracker.poses()[seen, :3, 3], inverse(T)[seen, :3, 3]
    R, t = align(p, g)
    assert np.abs(p @ R.T + t - g).max() < 0.02


def test_undoes_a_rolling_shutter(camera, room):
    a = np.linspace(0, 4 * np.pi, 80)

    def pose(a):
        return se3_exp(np.stack([0.15 * np.sin(a), 0 * a, 0 * a, 0.1 * np.cos(a), 0.4 * np.sin(a), 0 * a], 1))

    half = (a[1] - a[0]) / 2
    T, speed = pose(a), se3_log(pose(a + half) @ inverse(pose(a - half)))
    frames = [room(p, late=(0.8, v)) for p, v in zip(T, speed)]
    ignored = error(follow(camera, frames), T)
    undone = error(follow(dataclasses.replace(camera, readout=0.8), frames), T)
    assert undone < 0.6 * ignored


def test_a_video_with_nothing_to_see(camera):
    black = np.zeros((240, 320, 3), np.uint8), np.zeros((240, 320), np.float32)
    tracker = follow(camera, [black] * 5)
    assert len(tracker.poses()) == 5


def test_error_does_not_depend_on_the_frame_of_reference_but_does_on_scale(tmp_path):
    t, W = np.arange(30) / 30, inverse(path(30))
    M = se3_exp([1, 2, 3, 0.3, -0.5, 1])
    assert ate(t, M @ W, (t, W))["rmse_cm"] < 1e-9
    larger = W.copy()
    larger[:, :3, 3] *= 1.1
    assert ate(t, larger, (t, W))["rmse_cm"] > 1
    write_tum(tmp_path / "a.txt", t, W)
    t2, W2 = read_tum(tmp_path / "a.txt")
    np.testing.assert_allclose(W2, W, atol=1e-5)
