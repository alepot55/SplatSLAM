"""Where the camera is, frame by frame.

Each frame is matched against the points of the nearby keyframes. When too little of it is known it becomes a
keyframe: its unknown points enter the map, and the keyframes around it are adjusted together. A keyframe that
looks like an old one closes a loop, which corrects every pose in between.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .features import Detector, Keypoints, Places, match, match_near
from .geometry import inverse, se3_exp, se3_log
from .optimize import bounds, bundle, pose_graph, refine_pose


@dataclass
class Settings:
    features: int = 1200
    contrast: float = 0.004
    window: int = 10  # keyframes adjusted together after each new one
    local: int = 20  # keyframes whose points a frame is matched against
    keep: float = 0.7  # a frame becomes a keyframe when it sees less than this share of the points the best frame saw since the last
    max_gap: int = 30  # frames between two keyframes, at most
    min_inliers: int = 30
    loop_inliers: int = 40
    max_depth: float = 8.0
    loops: bool = True


@dataclass
class Keyframe:
    frame: int
    T: np.ndarray
    kp: Keypoints
    pt: np.ndarray  # for each keypoint, its point of the map or -1


@dataclass
class Frame:
    keyframe: int
    relative: np.ndarray  # from the camera of the keyframe to this one
    online: np.ndarray  # the pose as it was known when the frame was read
    tracked: bool = True


@dataclass
class Tracker:
    camera: object
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self):
        s = self.settings
        self.detect = Detector(self.camera, s.features, s.contrast)
        self.places = Places()
        self.keyframes, self.frames = [], []
        self.X = np.zeros((0, 3))
        self.desc = np.zeros((0, 128), np.float32)
        self.local = np.zeros(0, int)
        self.motion = np.eye(4)
        self.loops = []
        self.last_loop = -100

    # ---- one frame

    def track(self, rgb, depth, keypoints=None):
        """Reads a frame and returns its pose, world to camera. `keypoints` are its keypoints, if already found."""
        kp = self.detect(rgb, depth) if keypoints is None else keypoints
        if not self.keyframes:
            self._insert(kp, np.eye(4), np.full(len(kp), -1))
            self.T, self.last = np.eye(4), kp
            self.frames.append(Frame(0, np.eye(4), np.eye(4)))
            return self.T
        s = self.settings
        raw = kp
        known = np.flatnonzero(self.last.z > 0)
        i, j = match(self.last.desc[known], kp.desc)
        guess = self._guess(kp, known[i], j)
        if self.camera.readout:
            for _ in range(2):
                kp = self._still(raw, se3_log(guess @ inverse(self.T)))
                guess = self._guess(kp, known[i], j)
        T, pt = self._locate(kp, guess)
        self.last = kp
        ok = (pt >= 0).sum() >= s.min_inliers
        if not ok:
            T, pt = self._relocate(kp)
            ok = (pt >= 0).sum() >= s.min_inliers
        if ok:
            step = T @ inverse(self.T)
            self.motion = step if self.frames[-1].tracked else np.eye(4)
            self.T = T
            seen = (pt >= 0).sum()
            gap = len(self.frames) - self.keyframes[-1].frame
            self.most = max(self.most, seen)
            if seen < s.keep * self.most or gap >= s.max_gap:
                self._insert(kp, T, pt)
        else:
            self.motion = np.eye(4)
        k = self.reference
        self.frames.append(Frame(k, self.T @ inverse(self.keyframes[k].T), self.T, bool(ok)))
        return self.T

    def _still(self, kp, step):
        """The keypoints where a camera that takes the whole picture at once would have them. A rolling shutter reads
        the rows one after the other, and `step` says how the camera moves meanwhile."""
        c = self.camera
        z = np.where(kp.z > 0, kp.z, np.median(kp.z[kp.z > 0]) if (kp.z > 0).any() else 1.0)
        late = (kp.uv[:, 1] / c.height - 0.5) * c.readout
        back = se3_exp(-late[:, None] * step)
        P = np.einsum("nij,nj->ni", back[:, :3, :3], c.back_project(kp.uv, z)) + back[:, :3, 3]
        uv = np.stack([c.fx * P[:, 0] / P[:, 2] + c.cx, c.fy * P[:, 1] / P[:, 2] + c.cy], 1)
        return Keypoints(uv, np.where(kp.z > 0, P[:, 2], 0.0), kp.sigma, kp.desc)

    def _guess(self, kp, i, j):
        """The pose from the frame before alone, whose keypoints i are the keypoints j of this one. Those matches come
        from the whole image, so that a sudden turn does not matter; matches looked for around a guess agree with the
        guess, right or wrong."""
        a = self.last
        if len(i) >= 20:
            X = self.camera.back_project(a.uv[i], a.z[i])
            step, ok = refine_pose(self.camera, np.eye(4), X, kp.uv[j], kp.z[j], kp.sigma[j])
            if ok.sum() < max(20, 0.4 * len(i)):
                step, ok = self._pnp(X, kp, j)
            if ok.sum() >= 20:
                return step @ self.T
        return self.motion @ self.T

    def _locate(self, kp, guess):
        """Pose of the frame, starting from a guess, with the point of the map that each keypoint sees."""
        pt = np.full(len(kp), -1)
        for radius in (8, 25):
            i, j = self._match_projected(self.local, kp, guess, radius)
            if len(i) >= self.settings.min_inliers:
                T, ok = refine_pose(self.camera, guess, self.X[i], kp.uv[j], kp.z[j], kp.sigma[j])
                if ok.sum() >= self.settings.min_inliers:
                    i, j = self._match_projected(self.local, kp, T, 4)
                    T, ok = refine_pose(self.camera, T, self.X[i], kp.uv[j], kp.z[j], kp.sigma[j], rounds=3)
                    pt[j[ok]] = i[ok]
                    return T, pt
        return guess, pt

    def _match_projected(self, points, kp, T, radius):
        P = self.X[points] @ T[:3, :3].T + T[:3, 3]
        c = self.camera
        z = np.maximum(P[:, 2], 1e-6)
        u, v = c.fx * P[:, 0] / z + c.cx, c.fy * P[:, 1] / z + c.cy
        see = np.flatnonzero((P[:, 2] > 0.1) & (u > 0) & (u < c.width) & (v > 0) & (v < c.height))
        if len(see) == 0:
            return np.zeros((2, 0), int)
        radius = radius * c.width / 640
        near = cKDTree(np.stack([u[see], v[see]], 1)).sparse_distance_matrix(kp.tree, radius, output_type="ndarray")
        i, j = near["i"], near["j"]
        z = P[see, 2][i]
        ok = (kp.z[j] == 0) | (np.abs(z - kp.z[j]) < 0.15 * z)
        i, j = match_near(self.desc[points[see]], kp.desc, (i[ok], j[ok]))
        return points[see][i], j

    def _relocate(self, kp, candidates=None):
        """Pose of a frame with no guess, from the keyframes that look like it."""
        best = (self.T, np.full(len(kp), -1))
        if candidates is None:
            old = self.places.similar(kp.desc, np.zeros(len(self.keyframes), bool), 5)
            candidates = list(dict.fromkeys([self.reference, len(self.keyframes) - 1] + old))
        for k in candidates:
            f = self.keyframes[k]
            known = np.flatnonzero(f.pt >= 0)
            i, j = match(f.kp.desc[known], kp.desc)
            ids = f.pt[known[i]]
            T, ok = self._pnp(self.X[ids], kp, j)
            if ok.sum() > (best[1] >= 0).sum():
                pt = np.full(len(kp), -1)
                pt[j[ok]] = ids[ok]
                best = (T, pt)
        return best

    def _pnp(self, X, kp, j):
        none = np.zeros(len(j), bool)
        if len(j) < 12:
            return self.T, none
        done, r, t, inl = cv2.solvePnPRansac(
            X, kp.uv[j], self.camera.K, None, iterationsCount=500, reprojectionError=4.0, flags=cv2.SOLVEPNP_AP3P
        )
        if not done or inl is None or len(inl) < 12:
            return self.T, none
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
        return refine_pose(self.camera, T, X, kp.uv[j], kp.z[j], kp.sigma[j])

    # ---- the map

    def _insert(self, kp, T, pt):
        k = len(self.keyframes)
        self.keyframes.append(Keyframe(len(self.frames), T, kp, pt))
        self._grow(k)
        self.places.add(kp.desc)
        self.reference = k
        if k:
            self._adjust(k)
            if self.settings.loops:
                self._close(k)
        self._refresh()
        self.T = self.keyframes[k].T

    def _grow(self, k):
        f = self.keyframes[k]
        new = np.flatnonzero((f.pt < 0) & (f.kp.z > 0) & (f.kp.z < self.settings.max_depth))
        P = self.camera.back_project(f.kp.uv[new], f.kp.z[new])
        f.pt = f.pt.copy()
        f.pt[new] = len(self.X) + np.arange(len(new))
        W = inverse(f.T)
        self.X = np.concatenate([self.X, P @ W[:3, :3].T + W[:3, 3]])
        self.desc = np.concatenate([self.desc, f.kp.desc[new]])

    def _shared(self, k):
        """How many points each keyframe shares with keyframe k."""
        mark = np.zeros(len(self.X) + 1, bool)
        mark[self.keyframes[k].pt] = True
        mark[-1] = False
        return np.array([mark[f.pt].sum() for f in self.keyframes])

    def _refresh(self):
        """The points that the next frames may see."""
        shared = self._shared(self.reference)
        near = [k for k in np.argsort(-shared, kind="stable")[: self.settings.local] if shared[k] >= 10]
        ids = np.concatenate([self.keyframes[k].pt for k in {*near, self.reference}])
        self.local = np.unique(ids[ids >= 0])
        self.most = 0

    def _observations(self, ks):
        """Every observation of the keyframes ks: position in ks, point, pixel, depth, deviation, keypoint."""
        a, p, uv, z, s, n = [], [], [], [], [], []
        for i, k in enumerate(ks):
            f = self.keyframes[k]
            j = np.flatnonzero(f.pt >= 0)
            a.append(np.full(len(j), i)), p.append(f.pt[j]), uv.append(f.kp.uv[j])
            z.append(f.kp.z[j]), s.append(f.kp.sigma[j]), n.append(j)
        return tuple(np.concatenate(x) for x in (a, p, uv, z, s, n))

    def _bundle(self, moving, still, steps):
        ks = np.array(list(moving) + list(still))
        a, p, uv, z, s, n = self._observations(ks)
        mark = np.zeros(len(self.X), bool)
        mark[p[a < len(moving)]] = True
        count = np.bincount(p, minlength=len(self.X))
        o = mark[p] & (count[p] > 1)
        a, p, uv, z, s, n = a[o], p[o], uv[o], z[o], s[o], n[o]
        ids, p = np.unique(p, return_inverse=True)
        poses = np.array([self.keyframes[k].T for k in ks])
        fixed = np.arange(len(ks)) >= len(moving)
        before = poses.copy()
        for robust, it in ((True, steps), (False, max(steps // 2, 2))):
            poses, X, c2 = bundle(self.camera, poses, self.X[ids], a, p, uv, z, s, fixed, it, robust)
            self.X[ids] = X
            bad = c2 > bounds(z)
            for i in np.unique(a[bad]):
                self.keyframes[ks[i]].pt[n[bad & (a == i)]] = -1
            a, p, uv, z, s, n = a[~bad], p[~bad], uv[~bad], z[~bad], s[~bad], n[~bad]
        for i, k in enumerate(ks):
            self.keyframes[k].T = poses[i]
        # A point seen by one keyframe alone was left out: it follows that keyframe.
        self._carry(ks, before, poses, np.setdiff1d(np.flatnonzero(mark), ids))

    def _carry(self, ks, before, after, only):
        mark = np.zeros(len(self.X) + 1, bool)
        mark[only] = True
        for i, k in enumerate(ks):
            q = self.keyframes[k].pt
            q = q[mark[q] & (q >= 0)]
            M = inverse(after[i]) @ before[i]
            self.X[q] = self.X[q] @ M[:3, :3].T + M[:3, 3]
            mark[q] = False

    def _adjust(self, k):
        shared = self._shared(k)
        shared[0] = 0
        shared[k] = 0
        moving = [k] + [i for i in np.argsort(-shared, kind="stable")[: self.settings.window - 1] if shared[i] >= 15]
        # Every other keyframe that sees one of their points holds it in place.
        ids = np.concatenate([self.keyframes[i].pt for i in moving])
        mark = np.zeros(len(self.X) + 1, bool)
        mark[ids] = True
        mark[-1] = False
        seen = np.array([mark[f.pt].sum() for f in self.keyframes])
        seen[moving] = 0
        still = [i for i in np.argsort(-seen, kind="stable")[:30] if seen[i] > 0]
        if not still:
            still = [moving.pop()]
        self._bundle(moving, still, 5)

    def adjust_all(self, steps=20):
        """Every keyframe and every point together. The first keyframe is the origin."""
        if len(self.keyframes) > 1:
            self._bundle(range(1, len(self.keyframes)), [0], steps)
            self._refresh()

    # ---- loops

    def _close(self, k):
        s = self.settings
        if k - self.last_loop < 5:
            return
        f = self.keyframes[k]
        shared = self._shared(k)
        near = shared > 0
        near[max(0, k - 10) :] = True
        for c in self.places.similar(f.kp.desc, near, 3):
            T, pt = self._relocate(f.kp, [c])
            if (pt >= 0).sum() < 20:
                continue
            # Look again around that pose, with the points of all the keyframes near the old one.
            around = self._shared(c)
            ids = np.concatenate([self.keyframes[i].pt for i in np.argsort(-around, kind="stable")[:10] if around[i] >= 15 or i == c])
            i, j = self._match_projected(np.unique(ids[ids >= 0]), f.kp, T, 8)
            if len(i) < s.loop_inliers:
                continue
            T, ok = refine_pose(self.camera, T, self.X[i], f.kp.uv[j], f.kp.z[j], f.kp.sigma[j])
            if ok.sum() < s.loop_inliers:
                continue
            drift = se3_log(T @ inverse(f.T))
            self._correct(k, c, T, i[ok], j[ok])
            self.loops.append((f.frame, self.keyframes[c].frame, float(np.linalg.norm(drift[:3])), int(ok.sum())))
            self.last_loop = k
            return

    def _correct(self, k, c, T, ids, j):
        """Bends the path so that keyframe k lands on T, joins the points seen twice, adjusts everything."""
        before = np.array([f.T for f in self.keyframes])
        a, b, w = [], [], []
        for i in range(1, k + 1):
            shared = self._shared(i)[:i]
            top = [m for m in np.argsort(-shared, kind="stable")[:5] if shared[m] >= 30]
            for m in {*top, i - 1}:
                a.append(i), b.append(m), w.append(max(shared[m], 10) / 100)
        relative = before[a] @ inverse(before[b])
        a.append(k), b.append(c), w.append(max(len(ids), 100) / 100)
        relative = np.concatenate([relative, (T @ inverse(before[c]))[None]])
        after = pose_graph(before, np.array(a), np.array(b), relative, np.array(w))
        self._carry(range(k + 1), before, after, np.arange(len(self.X)))
        for i, f in enumerate(self.keyframes):
            f.T = after[i]
        self._join(self.keyframes[k].pt[j], ids, k, j)
        around = np.argsort(-self._shared(c), kind="stable")[:10]
        old = np.concatenate([self.keyframes[i].pt for i in around])
        old = np.unique(old[old >= 0])
        for i in np.argsort(-self._shared(k), kind="stable")[:10]:
            f = self.keyframes[i]
            m, n = self._match_projected(old, f.kp, f.T, 8)
            self._join(f.pt[n], m, i, n)
        self.adjust_all(10)

    def _join(self, mine, theirs, k, j):
        """The keypoints j of keyframe k see the points `theirs`: where they had another point, the two become one."""
        f = self.keyframes[k]
        f.pt[j[mine < 0]] = theirs[mine < 0]
        two = (mine >= 0) & (mine != theirs)
        name = np.arange(len(self.X) + 1)
        name[-1] = -1
        name[mine[two]] = theirs[two]
        for g in self.keyframes:
            pt = name[g.pt]
            # Two keypoints of one image cannot be the same point: the second lets go.
            order = np.argsort(pt, kind="stable")
            twice = order[1:][(pt[order[1:]] == pt[order[:-1]]) & (pt[order[1:]] >= 0)]
            pt[twice] = -1
            g.pt = pt

    # ---- the result

    def poses(self):
        """Camera to world for every frame, with the keyframes where they are now."""
        T = np.array([f.relative @ self.keyframes[f.keyframe].T for f in self.frames])
        return inverse(T)

    def online_poses(self):
        """Camera to world for every frame, as it was known at that moment: no later correction."""
        return inverse(np.array([f.online for f in self.frames]))
