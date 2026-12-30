"""The Gaussian map, built from the keyframes of the tracker.

Every Gaussian belongs to the keyframe that created it. When the tracker corrects its keyframes, at a loop or at
the end, the Gaussians move with them: the map is bent, not built again.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .raster import render

SH0 = 0.28209479177387814


@dataclass
class MapSettings:
    stride: int = 6  # a new Gaussian every so many pixels, where the map is empty
    cap: int = 400_000
    sh_degree: int = 1
    live_steps: int = 30  # after each keyframe
    window: int = 8  # latest keyframes that the live steps look at, with as many older ones
    final_steps: int = 7000
    depth_weight: float = 0.2
    ssim_weight: float = 0.2
    max_depth: float = 8.0
    exposure: bool = True  # a gain and an offset for each image and colour: webcams change them on their own
    seed: int = 0


@dataclass
class View:
    rgb: torch.Tensor  # (h, w, 3) uint8
    depth: torch.Tensor  # (h, w) float, 0 where unknown
    T: torch.Tensor  # world to camera
    time: float


RATES = {"means": 1.6e-4, "sh0": 2.5e-3, "shN": 1.25e-4, "opacities": 5e-2, "scales": 5e-3, "quats": 1e-3}


@dataclass
class Mapper:
    camera: object
    settings: MapSettings = field(default_factory=MapSettings)
    device: str = "cuda"

    def __post_init__(self):
        n = (self.settings.sh_degree + 1) ** 2 - 1
        shapes = {"means": (3,), "sh0": (1, 3), "shN": (n, 3), "opacities": (), "scales": (3,), "quats": (4,)}
        self.g = {k: torch.nn.Parameter(torch.zeros((0,) + s, device=self.device)) for k, s in shapes.items()}
        self.opt = {k: torch.optim.Adam([self.g[k]], lr=r, eps=1e-15) for k, r in RATES.items()}
        self.owner = torch.zeros(0, dtype=torch.long, device=self.device)
        self.views, self.exposure, self.exposure_opt = [], [], []
        # The tracker counts pixels from the centre of the first one, the renderer from its corner.
        K = self.camera.K + [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]]
        self.K = torch.tensor(K, dtype=torch.float32, device=self.device)
        self.rng = np.random.default_rng(self.settings.seed)
        self.undistort = None
        if any(self.camera.distortion):
            import cv2

            d = np.array(self.camera.distortion)
            size = (self.camera.width, self.camera.height)
            self.undistort = cv2.initUndistortRectifyMap(self.camera.K, d, None, self.camera.K, size, cv2.CV_32FC1)

    def __len__(self):
        return len(self.g["means"])

    # ---- pictures in, pictures out

    def view(self, rgb, depth, T, time=0.0):
        """The picture as a camera without distortion would take it. A pixel with no source gets depth -1: unused."""
        if self.undistort is not None:
            import cv2

            rgb = cv2.remap(rgb, *self.undistort, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *self.undistort, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        return View(
            torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device),
            torch.from_numpy(np.ascontiguousarray(depth)).float().to(self.device),
            torch.as_tensor(T, dtype=torch.float32, device=self.device),
            float(time),
        )

    def render(self, T):
        g = self.g
        return render(
            g["means"], g["quats"], g["scales"].exp(), g["opacities"].sigmoid(), torch.cat([g["sh0"], g["shN"]], 1),
            T, self.K, self.camera.width, self.camera.height, self.settings.sh_degree,
        )  # fmt: skip

    def exposed(self, rgb, e):
        return rgb * e[0].exp() + e[1]

    def picture(self, T, time=None):
        """The map seen from T. With a time, the exposure is the one of the two keyframes around it."""
        with torch.no_grad():
            rgb = self.render(torch.as_tensor(T, dtype=torch.float32, device=self.device)).rgb
            if time is not None and self.settings.exposure and self.views:
                t = np.array([v.time for v in self.views])
                b = int(np.clip(np.searchsorted(t, time), 0, len(t) - 1))
                a = max(b - 1, 0)
                w = 0.0 if a == b or t[b] <= t[a] else float(np.clip((t[b] - time) / (t[b] - t[a]), 0, 1))
                rgb = self.exposed(rgb, w * self.exposure[a] + (1 - w) * self.exposure[b])
            return rgb.clamp(0, 1)

    # ---- the map grows

    def add(self, rgb, depth, T, time=0.0):
        """A new keyframe: Gaussians where the map has nothing, or has something behind what the camera sees."""
        v = self.view(rgb, depth, T, time)
        s = self.settings
        o = int(self.rng.integers(s.stride))
        want = torch.zeros_like(v.depth, dtype=torch.bool)
        want[o :: s.stride, o :: s.stride] = True
        want &= (v.depth > 0) & (v.depth < s.max_depth)
        if len(self):
            with torch.no_grad():
                r = self.render(v.T)
            want &= (r.alpha < 0.5) | (v.depth < 0.95 * r.depth)
        y, x = want.nonzero(as_tuple=True)
        room = s.cap - len(self)
        if len(y) > room:
            pick = torch.as_tensor(self.rng.permutation(len(y))[: max(room, 0)], device=self.device)
            y, x = y[pick], x[pick]
        z, c = v.depth[y, x], self.camera
        P = torch.stack([(x + 0.5 - self.K[0, 2]) / c.fx * z, (y + 0.5 - self.K[1, 2]) / c.fy * z, z], 1)
        R, t = v.T[:3, :3], v.T[:3, 3]
        n = len(z)
        size = (z * s.stride / (2 * c.fx)).clamp(min=1e-4).log()
        new = {
            "means": (P - t) @ R,
            "sh0": ((v.rgb[y, x].float() / 255 - 0.5) / SH0)[:, None],
            "shN": torch.zeros((n,) + self.g["shN"].shape[1:], device=self.device),
            "opacities": torch.full((n,), 0.0, device=self.device),
            "scales": size[:, None].repeat(1, 3),
            "quats": torch.tensor([1.0, 0, 0, 0], device=self.device).repeat(n, 1),
        }
        self.owner = torch.cat([self.owner, torch.full((n,), len(self.views), device=self.device)])
        self._replace(lambda k, p: torch.cat([p, new[k]]), lambda k, m: torch.cat([m, torch.zeros_like(new[k])]))
        self.views.append(v)
        e = torch.nn.Parameter(torch.zeros(2, 3, device=self.device))
        self.exposure.append(e)
        self.exposure_opt.append(torch.optim.Adam([e], lr=2e-3))

    def _replace(self, values, memory):
        """Changes the number of Gaussians, and with them what the optimiser remembers of each."""
        for k, opt in self.opt.items():
            old = self.g[k]
            new = torch.nn.Parameter(values(k, old.detach()))
            state = opt.state.pop(old, None)
            if state:
                opt.state[new] = {n: memory(k, v) if v.dim() and len(v) == len(old) else v for n, v in state.items()}
            opt.param_groups[0]["params"] = [new]
            self.g[k] = new

    def prune(self, keep):
        self._replace(lambda k, p: p[keep], lambda k, m: m[keep])
        self.owner = self.owner[keep]

    def move(self, poses):
        """The keyframes are now at `poses`: each takes its Gaussians along."""
        new = torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self.device)
        old = torch.stack([v.T for v in self.views])
        if torch.equal(new, old):
            return
        R0, t0, R1, t1 = old[:, :3, :3], old[:, :3, 3], new[:, :3, :3], new[:, :3, 3]
        R = R1.transpose(1, 2) @ R0
        t = (R1.transpose(1, 2) @ (t0 - t1)[..., None])[..., 0]
        with torch.no_grad():
            self.g["means"].copy_((R[self.owner] @ self.g["means"][..., None])[..., 0] + t[self.owner])
            from .geometry import quaternion

            q = torch.as_tensor(quaternion(R.cpu().numpy()), dtype=torch.float32, device=self.device)[self.owner]
            self.g["quats"].copy_(_multiply(q[:, [3, 0, 1, 2]], self.g["quats"]))
        for v, T in zip(self.views, new):
            v.T = T

    # ---- the map learns

    def loss(self, r, v, e):
        s = self.settings
        truth = v.rgb.float() / 255
        used = (v.depth >= 0).float()
        rgb = self.exposed(r.rgb, e) if s.exposure else r.rgb
        rgb, truth = rgb * used[..., None], truth * used[..., None]
        out = (1 - s.ssim_weight) * (rgb - truth).abs().mean() + s.ssim_weight * (1 - ssim(rgb, truth))
        known = (v.depth > 0) & (v.depth < s.max_depth) & (r.alpha > 0.5)
        if s.depth_weight and known.any():
            out = out + s.depth_weight * (r.depth[known] - v.depth[known]).abs().mean()
        return out

    def step(self, k, strategy=None, state=None, i=0):
        v, e = self.views[k], self.exposure[k]
        r = self.render(v.T)
        if strategy:
            strategy.step_pre_backward(self.g, self.opt, state, i, r.info)
        loss = self.loss(r, v, e)
        loss.backward()
        for o in [*self.opt.values(), self.exposure_opt[k]]:
            o.step()
            o.zero_grad(set_to_none=True)
        if strategy:
            strategy.step_post_backward(self.g, self.opt, state, i, r.info, lr=self.opt["means"].param_groups[0]["lr"])
        return float(loss.detach())

    def live(self, steps=None):
        """A few steps on the latest keyframes and on as many of the older ones."""
        s, n = self.settings, len(self.views)
        for _ in range(s.live_steps if steps is None else steps):
            recent = self.rng.random() < 0.5 or n <= s.window
            self.step(int(self.rng.integers(max(0, n - s.window), n) if recent else self.rng.integers(n - s.window)))
        with torch.no_grad():
            keep = self.g["opacities"].sigmoid() > 0.02
        if not keep.all():
            self.prune(keep)

    def refine(self, steps=None, report=None):
        """The last pass, with every keyframe in its final place. On a GPU the Gaussians also move to where they are
        needed, by the Monte Carlo rule of gsplat."""
        s = self.settings
        steps = s.final_steps if steps is None else steps
        strategy = state = None
        if self.device.startswith("cuda") and steps >= 1000:
            from gsplat import MCMCStrategy

            strategy = MCMCStrategy(cap_max=s.cap, refine_start_iter=200, refine_stop_iter=int(0.8 * steps), refine_every=100)
            state = strategy.initialize_state()
        first = self.opt["means"].param_groups[0]["lr"]
        order = []
        for i in range(steps):
            order = order or list(self.rng.permutation(len(self.views)))
            self.opt["means"].param_groups[0]["lr"] = first * 0.01 ** (i / max(steps, 1))
            loss = self.step(int(order.pop()), strategy, state, i)
            if report and i % 500 == 0:
                report(i, loss, len(self.g["means"]))
        self.opt["means"].param_groups[0]["lr"] = first
        # The rule moves Gaussians from place to place: they no longer have an owner to follow.
        if strategy:
            self.owner = None

    # ---- to a file

    def save_ply(self, path):
        """The format that every viewer of Gaussian Splatting opens."""
        g = {k: v.detach().cpu().numpy() for k, v in self.g.items()}
        rest = g["shN"].transpose(0, 2, 1).reshape(len(g["means"]), -1)
        names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
        names += [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"]
        names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
        q = g["quats"] / np.linalg.norm(g["quats"], axis=1, keepdims=True)
        parts = [g["means"], np.zeros_like(g["means"]), g["sh0"][:, 0], rest, g["opacities"][:, None], g["scales"], q]
        head = "".join(f"property float {n}\n" for n in names)
        with open(path, "wb") as f:
            f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(q)}\n{head}end_header\n".encode())
            f.write(np.concatenate(parts, 1).astype("<f4").tobytes())


def _multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
         aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1,
    )  # fmt: skip


def ssim(a, b, size=11, sigma=1.5):
    """Structural similarity of two (h, w, 3) pictures between 0 and 1."""
    x = torch.arange(size, device=a.device, dtype=a.dtype) - size // 2
    w = torch.exp(-(x**2) / (2 * sigma**2))
    w = w / w.sum()
    a, b = a.permute(2, 0, 1)[:, None], b.permute(2, 0, 1)[:, None]

    def blur(t):
        return F.conv2d(F.conv2d(t, w[None, None, None], padding=(0, size // 2)), w[None, None, :, None], padding=(size // 2, 0))

    ma, mb = blur(a), blur(b)
    va, vb, ab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * ma * mb + c1) * (2 * ab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean()


def psnr(a, b, used=None):
    e = (a - b) ** 2
    e = e.mean() if used is None else e[used].mean()
    return float(-10 * torch.log10(e.clamp(min=1e-12)))
