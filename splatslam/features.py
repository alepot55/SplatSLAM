"""Keypoints with a descriptor and a depth, and how they are matched."""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Keypoints:
    uv: np.ndarray  # (n, 2) pixels, without the distortion of the lens
    z: np.ndarray  # (n,) metres, 0 where the sensor says nothing
    sigma: np.ndarray  # (n,) standard deviation of uv, in pixels
    desc: np.ndarray  # (n, 128) float32, unit length

    def __len__(self):
        return len(self.uv)

    @cached_property
    def tree(self):
        return cKDTree(self.uv)


class Detector:
    """SIFT with the square root of the descriptor (RootSIFT), so that a dot product compares two of them."""

    def __init__(self, camera, count=1200, contrast=0.004):
        self.camera = camera
        self.sift = cv2.SIFT_create(nfeatures=count, contrastThreshold=contrast)

    def __call__(self, rgb, depth):
        kp, desc = self.sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if not kp:
            return Keypoints(np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros((0, 128), np.float32))
        uv = np.array([k.pt for k in kp])
        size = np.array([k.size for k in kp])
        # A corner with two orientations comes twice: one is enough.
        _, first = np.unique(np.round(uv, 2), axis=0, return_index=True)
        uv, size, desc = uv[first], size[first], desc[first]
        desc = np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-9))
        return Keypoints(self.camera.undistort(uv), sample_depth(depth, uv), np.maximum(size / 4, 1.0), desc)


def sample_depth(depth, uv, edge=0.05):
    """Depth at each pixel, 0 where it is unknown or where the surface breaks around it."""
    h, w = depth.shape
    x, y = np.round(uv).astype(int).T
    d = np.stack([depth[np.clip(y + b, 0, h - 1), np.clip(x + a, 0, w - 1)] for a in (-2, 0, 2) for b in (-2, 0, 2)])
    z = d[4]
    known = np.where(d > 0, d, z)
    return np.where((z > 0) & (known.max(0) - known.min(0) < edge * z), z, 0.0).astype(np.float64)


def match(a, b, distance=0.55, ratio=0.85):
    """Pairs (i, j) of descriptors that choose each other in the two whole sets."""
    if len(a) == 0 or len(b) < 2:
        return np.zeros((2, 0), int)
    s = a @ b.T
    i, j = np.arange(len(a)), s.argmax(1)
    best = s[i, j]
    back = s.argmax(0)[j] == i
    s[i, j] = -1
    return _choose(i, j, best, s.max(1), back, distance, ratio)


def match_near(a, b, near, distance=0.55, ratio=0.85):
    """The same, among the pairs `near = (i, j)` alone, in the order of i."""
    i, j = near
    if len(i) == 0:
        return np.zeros((2, 0), int)
    s = np.einsum("nk,nk->n", a[i], b[j])
    order = np.lexsort((-s, i))
    i, j, s = i[order], j[order], s[order]
    first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    after = np.minimum(first + 1, len(i) - 1)
    second = np.where((after > first) & (i[after] == i[first]), s[after], -1.0)
    top = np.full(len(b), -1.0)
    np.maximum.at(top, j, s)
    return _choose(i[first], j[first], s[first], second, s[first] >= top[j[first]], distance, ratio)


def _choose(i, j, best, second, back, distance, ratio):
    d1, d2 = np.sqrt(np.maximum(2 - 2 * best, 0)), np.sqrt(np.maximum(2 - 2 * second, 0))
    ok = back & (d1 < distance) & (d1 < ratio * d2)
    return np.stack([i[ok], j[ok]])


class Places:
    """Which keyframes look alike: a VLAD vector for each, on words learnt from the first keyframes."""

    def __init__(self, words=64, learn_from=8):
        self.words, self.learn_from = words, learn_from
        self.centres, self.vectors, self.waiting = None, [], []

    def add(self, desc):
        if self.centres is None:
            self.waiting.append(desc)
            if len(self.waiting) < self.learn_from:
                return
            x = np.concatenate(self.waiting)
            if len(x) < 4 * self.words:
                return
            cv2.setRNGSeed(0)
            stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4)
            self.centres = cv2.kmeans(x, self.words, None, stop, 1, cv2.KMEANS_PP_CENTERS)[2]
            self.vectors = [self._vlad(d) for d in self.waiting]
            self.waiting = []
        else:
            self.vectors.append(self._vlad(desc))

    def _vlad(self, desc):
        v = np.zeros_like(self.centres)
        if len(desc):
            k = (desc @ self.centres.T * 2 - (self.centres**2).sum(1)).argmax(1)
            np.add.at(v, k, desc - self.centres[k])
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        v = v.ravel()
        return v / max(np.linalg.norm(v), 1e-9)

    def similar(self, desc, exclude, count):
        if self.centres is None or not self.vectors:
            return []
        s = np.array(self.vectors) @ self._vlad(desc)
        s[exclude[: len(s)]] = -1
        order = np.argsort(-s)[:count]
        return [int(k) for k in order if s[k] > 0]
