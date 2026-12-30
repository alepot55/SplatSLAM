import cv2
import numpy as np
import pytest

from splatslam.geometry import Camera, inverse, se3_exp

cv2.setRNGSeed(0)


class Room:
    """A box with random texture on its walls, seen by a pinhole camera: the pictures are exact, so is the depth."""

    def __init__(self, camera, seed=0):
        rng = np.random.default_rng(seed)
        self.camera = camera
        self.half = np.array([2.0, 1.5, 2.5])
        noise = rng.integers(0, 256, (6, 64, 64, 3)).astype(np.uint8)
        self.walls = np.stack([cv2.GaussianBlur(cv2.resize(n, (512, 512), interpolation=cv2.INTER_NEAREST), (0, 0), 1.5) for n in noise])

    def __call__(self, Tcw, late=None):
        """With `late`, the pose of each row is exp(late * twist) after Tcw: a rolling shutter."""
        c = self.camera
        v, u = np.mgrid[: c.height, : c.width].astype(float)
        d = np.stack([(u - c.cx) / c.fx, (v - c.cy) / c.fy, np.ones_like(u)], -1)
        if late is None:
            W = np.broadcast_to(inverse(Tcw), (c.height, 4, 4))
        else:
            rows = ((np.arange(c.height) / c.height - 0.5) * late[0])[:, None] * late[1]
            W = inverse(se3_exp(rows) @ Tcw)
        d = np.einsum("hij,hwj->hwi", W[:, :3, :3], d)
        o = W[:, None, :3, 3]
        with np.errstate(divide="ignore"):
            s = np.where(d > 0, (self.half - o) / d, (-self.half - o) / d)
        axis = s.argmin(-1)
        z = np.take_along_axis(s, axis[..., None], -1)[..., 0]
        P = (o + d * z[..., None]) / self.half
        other = np.array([[1, 2], [0, 2], [0, 1]])[axis]
        ab = np.take_along_axis(P, other, -1)
        side = np.take_along_axis(d, axis[..., None], -1)[..., 0] > 0
        px = np.clip(((ab + 1) / 2 * 511), 0, 511).astype(np.float32)
        out = np.zeros((c.height, c.width, 3), np.uint8)
        for k in range(6):
            m = (axis == k // 2) & (side == k % 2)
            if m.any():
                out[m] = cv2.remap(self.walls[k], px[..., 0], px[..., 1], cv2.INTER_LINEAR)[m]
        return out, z.astype(np.float32)


@pytest.fixture(scope="session")
def camera():
    return Camera(260.0, 260.0, 159.5, 119.5, 320, 240, depth_noise=0.002)


@pytest.fixture(scope="session")
def room(camera):
    return Room(camera)
