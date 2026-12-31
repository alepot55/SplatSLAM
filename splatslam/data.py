"""Recorded RGB-D videos: TUM RGB-D and Replica (the sequences rendered for NICE-SLAM)."""

from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

from .geometry import Camera, rotation

# The calibration of each TUM camera, from the page of the dataset. fr3 images are already undistorted.
# The readout is measured here, not in that page: these cameras read the picture row by row, see docs/tracking.md.
READOUT = 0.6
TUM_CAMERAS = {
    "freiburg1": Camera(517.3, 516.5, 318.6, 255.3, 640, 480, (0.2624, -0.9531, -0.0054, 0.0026, 1.1633), readout=READOUT),
    "freiburg2": Camera(520.9, 521.0, 325.1, 249.7, 640, 480, (0.2312, -0.7849, -0.0033, -0.0001, 0.9172), readout=READOUT),
    "freiburg3": Camera(535.4, 539.2, 320.1, 247.6, 640, 480, readout=READOUT),
}
# Units of the depth images in a metre. The page of the dataset says 5000 for all; ORB-SLAM2 found that fr2 needs 5208.
TUM_DEPTH = {"freiburg1": 5000.0, "freiburg2": 5208.0, "freiburg3": 5000.0}
REPLICA_CAMERA = Camera(600.0, 600.0, 599.5, 339.5, 1200, 680, depth_noise=0.0005)


class Sequence:
    """Frames in time order. `sequence[i]` is (time, rgb uint8, depth float32 in metres, 0 where unknown)."""

    def __init__(self, name, camera, times, rgb, depth, depth_scale, truth=None):
        self.name, self.camera, self.times = name, camera, np.asarray(times)
        self.rgb, self.depth, self.depth_scale = rgb, depth, depth_scale
        self.truth = truth  # (times, camera-to-world poses), only for the evaluation

    def __len__(self):
        return len(self.times)

    def __getitem__(self, i):
        rgb = cv2.imread(str(self.rgb[i]), cv2.IMREAD_COLOR_RGB)
        depth = cv2.imread(str(self.depth[i]), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise FileNotFoundError(f"cannot read frame {i}: {self.rgb[i]} or {self.depth[i]}")
        return self.times[i], rgb, depth.astype(np.float32) / self.depth_scale

    def cut(self, start=0, stop=None, step=1):
        s = slice(start, stop, step)
        return Sequence(self.name, self.camera, self.times[s], self.rgb[s], self.depth[s], self.depth_scale, self.truth)


def _rows(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip() and line[0] != "#"]


def load_tum(folder, max_gap=0.02):
    folder = Path(folder)
    which = next((k for k in TUM_CAMERAS if k in folder.name), None)
    if which is None:
        raise ValueError(f"no known calibration for {folder.name}: the name must hold one of {list(TUM_CAMERAS)}")
    rgb, depth = _rows(folder / "rgb.txt"), _rows(folder / "depth.txt")
    dt = [float(r[0]) for r in depth]
    times, a, b = [], [], []
    last = -1
    for t, name in rgb:
        k = bisect_left(dt, float(t))
        near = min((j for j in (k - 1, k) if last < j < len(dt)), key=lambda j: abs(dt[j] - float(t)), default=None)
        if near is not None and abs(dt[near] - float(t)) < max_gap:
            last = near
            times.append(float(t)), a.append(folder / name), b.append(folder / depth[near][1])
    truth = None
    if (folder / "groundtruth.txt").exists():
        g = np.array(_rows(folder / "groundtruth.txt"), dtype=float)
        poses = np.tile(np.eye(4), (len(g), 1, 1))
        poses[:, :3, 3], poses[:, :3, :3] = g[:, 1:4], rotation(g[:, 4:8])
        truth = (g[:, 0], poses)
    return Sequence(folder.name, TUM_CAMERAS[which], times, a, b, TUM_DEPTH[which], truth)


def load_replica(folder):
    folder = Path(folder)
    rgb, depth = sorted((folder / "results").glob("frame*.jpg")), sorted((folder / "results").glob("depth*.png"))
    poses = np.loadtxt(folder / "traj.txt").reshape(-1, 4, 4)
    times = np.arange(len(rgb)) / 30.0
    return Sequence(folder.name, REPLICA_CAMERA, times, rgb, depth, 6553.5, (times, poses[: len(rgb)]))


def load(folder):
    folder = Path(folder)
    if (folder / "traj.txt").exists() and (folder / "results").is_dir():
        return load_replica(folder)
    if (folder / "rgb.txt").exists() and (folder / "depth.txt").exists():
        return load_tum(folder)
    raise ValueError(f"{folder} is neither a TUM RGB-D folder (rgb.txt, depth.txt) nor a Replica one (traj.txt, results/)")
