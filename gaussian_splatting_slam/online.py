"""Incremental RGB-D mapping with one persistent SplatSLAM model and Adam state."""

from collections import deque
from copy import deepcopy

import torch
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.models.splatfacto import RGB2SH

from .metric import MetricMethod


@torch.no_grad()
def candidates(camera, batch, rendered=None, stride=8):
    """Backproject a sparse grid of missing surfaces in the supplied metric pose."""
    depth = batch["depth_image"][..., 0]
    v, u = torch.meshgrid(
        *(torch.arange(stride // 2, n, stride, device=depth.device) for n in depth.shape),
        indexing="ij",
    )
    z = depth[v, u]
    valid = torch.isfinite(z) & (z > 0)
    if rendered is not None and "accumulation" in rendered:
        alpha = rendered["accumulation"][v, u, 0]
        predicted = rendered["depth"][v, u, 0]
        # Include newly visible foreground but avoid inserting behind existing geometry.
        valid &= (alpha < 0.5) | (z < 0.8 * predicted)
    v, u, z = v[valid], u[valid], z[valid]
    x = (u + 0.5 - camera.cx.item()) * z / camera.fx.item()
    y = (v + 0.5 - camera.cy.item()) * z / camera.fy.item()
    pose = camera.camera_to_worlds[0]
    points = torch.stack((x, -y, -z), dim=1) @ pose[:, :3].T + pose[:, 3]
    colors = batch["image"][v, u]
    scales = (stride * z / camera.fx.item()).log()[:, None].expand(-1, 3)
    return points, colors, scales


@torch.no_grad()
def resize_map(model, optimizer, keep, additions):
    """Apply the same row selection to every parameter and both Adam moments."""
    for group in optimizer.param_groups:
        name = group["name"]
        (old,) = group["params"]
        extra = additions[name]
        new = torch.nn.Parameter(torch.cat((old[keep], extra)))
        state = optimizer.state.pop(old, None)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = torch.cat((state[key][keep], torch.zeros_like(extra)))
            optimizer.state[new] = state
        setattr(model, name, new)
        group["params"] = [new]


@torch.no_grad()
def observation_masks(means, camera, batch):
    """Count support and free-space contradictions without punishing occlusion."""
    pose = camera.camera_to_worlds[0]
    xyz = (means - pose[:, 3]) @ pose[:, :3] * means.new_tensor([1, -1, -1])
    x, y, z = xyz.unbind(1)
    u = (camera.fx.flatten()[0] * x / z + camera.cx.flatten()[0]).floor().long()
    v = (camera.fy.flatten()[0] * y / z + camera.cy.flatten()[0]).floor().long()
    depth = batch["depth_image"][..., 0]
    h, w = depth.shape
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    observed = depth[v.clamp(0, h - 1), u.clamp(0, w - 1)]
    valid = inside & torch.isfinite(observed) & (observed > 0)
    tolerance = 0.15 * observed + 0.05
    return valid & ((z - observed).abs() <= tolerance), valid & (z < observed - tolerance)


class OnlineMapper:
    """Consume one estimated camera and one RGB-D batch at a time."""

    def __init__(self, window=5, max_points=60000):
        self.window = deque(maxlen=window)
        self.max_points = max_points
        self.step = 0
        self.model = None
        self.support = self.conflicts = None
        self.config = deepcopy(MetricMethod.config)
        if window < 1 or max_points < 100:
            raise ValueError("Expected a positive window and capacity for at least 100 Gaussians")

    def initialize(self, points, colors):
        if len(points) < 100:
            raise ValueError("Insufficient depth for first-frame initialization")
        self.model = self.config.pipeline.model.setup(
            scene_box=SceneBox(aabb=torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])),
            num_train_data=1,
            metadata={},
            device="cuda",
            seed_points=(points.cpu(), colors.cpu()),
        ).cuda()
        # The separate raster tracker supplies poses. The original tracker's single offset stays zero.
        self.model.tracker.pose_adjustment.requires_grad_(False)
        groups = []
        for key, (param,) in self.model.get_gaussian_param_groups().items():
            name = next(n for n, p in self.model.named_parameters() if p is param)
            cfg = self.config.optimizers[key]["optimizer"]
            groups.append(dict(name=name, params=[param], lr=cfg.lr, eps=cfg.eps))
        self.optimizer = torch.optim.Adam(groups)

    @torch.no_grad()
    def extend(self, camera, batch):
        rendered = None if self.model is None else self.model.eval()(camera)
        points, colors, scales = candidates(camera, batch, rendered)
        count = 0
        if self.model is not None:
            supported, conflict = observation_masks(self.model.means, camera, batch)
            self.support += supported.int()
            self.conflicts += conflict.int()
            unsupported = (self.conflicts >= 3) & (self.support < 2)
            opaque = self.model.opacities.sigmoid().flatten() >= 0.01
            keep = opaque & ~unsupported
            self.unsupported_pruned = int((opaque & unsupported).sum())
            count = int(keep.sum())
            if count < 100:
                raise RuntimeError("Too few surviving Gaussians to continue mapping")
            # Leave capacity for arriving surfaces even after a long replay fills the map.
            excess = count + len(points) - self.max_points
            if excess > 0:
                drop = min(excess, self.max_points // 10)
                scores = self.model.opacities.flatten().masked_fill(~keep, torch.inf)
                keep[scores.topk(drop, largest=False).indices] = False
                count -= drop
        room = self.max_points - count
        if len(points) > room:
            ids = torch.randperm(len(points), device=points.device)[:room]
            points, colors, scales = points[ids], colors[ids], scales[ids]
        n = len(points)
        if self.model is None:
            self.initialize(points, colors)
            self.support = torch.zeros(n, dtype=torch.int32, device=points.device)
            self.conflicts = torch.zeros_like(self.support)
            self.unsupported_pruned = 0
            return n, 0
        removed = self.model.num_points - count
        if n or removed:
            self.support = torch.cat((self.support[keep], self.support.new_zeros(n)))
            self.conflicts = torch.cat((self.conflicts[keep], self.conflicts.new_zeros(n)))
            quats = points.new_zeros(n, 4)
            quats[:, 0] = 1
            resize_map(
                self.model,
                self.optimizer,
                keep,
                {
                    "means": points,
                    "scales": scales,
                    "quats": quats,
                    "features_dc": RGB2SH(colors.float() / 255),
                    "features_rest": points.new_zeros(n, *self.model.features_rest.shape[1:]),
                    "opacities": torch.logit(points.new_full((n, 1), 0.1)),
                },
            )
        return n, removed

    def update(self, camera, batch, iterations):
        if iterations < 1:
            raise ValueError("Every mapping frame requires at least one RGB-D update")
        added, removed = self.extend(camera, batch)
        self.window.append((camera, batch))
        self.model.train()
        for i in range(iterations):
            # Always optimize the incoming frame first, then interleave older views.
            offset = (
                0 if i % 2 == 0 or len(self.window) == 1 else 1 + (i // 2) % (len(self.window) - 1)
            )
            view, sample = self.window[-1 - offset]
            self.model.step_cb(self.step)
            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(view)
            losses = self.model.get_loss_dict(outputs, sample)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite RGB-D loss at update {self.step}")
            loss.backward()
            self.optimizer.step()
            self.step += 1
        return dict(
            step=self.step,
            added=added,
            removed=removed,
            unsupported_pruned=self.unsupported_pruned,
            gaussians=self.model.num_points,
            window=len(self.window),
            rgb_loss=losses["main_loss"].item(),
            weighted_depth_loss=losses["depth_loss"].item(),
        )
