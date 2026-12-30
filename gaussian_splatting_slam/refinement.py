"""Online density control for the RGB-D mapper."""

import math

import torch
from gsplat._torch_impl import quat_to_rotmat
from scipy.spatial import cKDTree

from .tracking_raster import constants


@torch.no_grad()
def adaptive_scales(points, depth, grid_scales):
    """Use RMS spacing within the new cloud and bound isolated seeds by one grid cell."""
    if len(points) < 4:
        return grid_scales
    xyz = points.cpu().numpy()
    distances = cKDTree(xyz).query(xyz, 4)[0][:, 1:]
    spacing2 = points.new_tensor((distances**2).mean(axis=1)).clamp_min_(1e-7)
    valid = depth[torch.isfinite(depth) & (depth > 0)]
    factor = (0.01 * valid.median()).clamp_max(0.05)
    return torch.minimum((spacing2 * factor).log()[:, None] * 0.5, grid_scales)


class DensityControl:
    """Collect per-Gaussian screen gradients over the actual mapping views."""

    def __init__(self, points, densify, prune, *, native=False):
        self.native = native
        self.densify = densify
        self.prune = prune
        # Gradient sum, view count, max radius, birth step and last visible step.
        self.stats = points.new_zeros(len(points), 5)

    def resize(self, keep, count, step):
        new = self.stats.new_zeros(count, 5)
        new[:, 3:] = step
        self.stats = torch.cat((self.stats[keep], new))

    @torch.no_grad()
    def observe(self, model, step, height, width, depth_xy):
        xy, radii = model.xys, model.radii.flatten()
        if xy.grad is None:
            return
        visible = radii > 0
        # gsplat returns a derivative per pixel. Express it in normalized image units.
        # RGB and depth have separate projection graphs. Sum their signed
        # derivatives before measuring the gradient magnitude of a center.
        total = xy.grad
        if depth_xy is not None and depth_xy.grad is not None:
            total = total + depth_xy.grad
        grad = (total * constants((width * 0.5, height * 0.5), xy.device)).norm(dim=-1)
        self.stats[:, 0] += torch.where(visible, grad, 0.0)
        self.stats[:, 1] += visible
        self.stats[:, 2] = torch.maximum(self.stats[:, 2], radii.float())
        self.stats[:, 4].masked_fill_(visible, step)

    @staticmethod
    def _supported(support, conflicts):
        # These counts come from live depth frames, independent of window replays.
        return (support >= 3) & (support >= conflicts)

    @torch.no_grad()
    def reset(self, model, optimizer, step, initial, support, conflicts):
        due = step == 500 if initial else step % 2001 == 0
        if not self.prune or not due:
            return 0
        # Retain visible detail after bootstrap. Never raise a faded opacity.
        mask = (
            torch.ones_like(self.stats[:, 4], dtype=torch.bool)
            if initial
            else (step - self.stats[:, 4] >= 150) & ~self._supported(support, conflicts)
        )
        limit = 0.01 if initial else 0.4
        param = model.opacities
        if self.native:
            param.grad = None
            if not initial:
                mask = self.stats[:, 4] != step
                # Reproduce the pinned MonoGS reset literally. Its visible
                # entries receive probabilities in the raw logit parameter.
                param[~mask] = param[~mask].sigmoid()
        else:
            mask &= param[:, 0].sigmoid() > limit
        param[mask] = math.log(limit / (1 - limit))
        state = optimizer.state.get(param)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                if self.native:
                    state[key].zero_()
                else:
                    state[key][mask] = 0
        return len(mask) if self.native else int(mask.sum())

    @torch.no_grad()
    def plan(self, model, step, initial, capacity, support, conflicts, *, return_parents=False):
        """Choose deletions, exact clones and two-child splits.

        With return_parents, also return the original row indices used to
        gather the appended parameters, including the retired split parents.
        """
        gradient, views, radius, birth, _ = self.stats.unbind(1)
        score = gradient / views.clamp_min(1)
        size = model.scales.exp().amax(dim=1)
        keep = torch.ones_like(views, dtype=torch.bool)
        if self.prune:
            opacity = model.opacities[:, 0].sigmoid()
            if initial:
                weak = opacity < 0.005
            elif self.native:
                # The original densification postfix clears projected radii
                # before the size test. Its world-space cutoff is 0.1 * 6 m.
                weak = (opacity < 0.7) | (size > 0.6)
            else:
                # Require time and observations to recover after a reset or insertion.
                suspect = (opacity < 0.7) | (size > 0.1) | (radius > 20)
                unconfirmed = ~self._supported(support, conflicts)
                weak = (
                    (step - birth >= 150)
                    & (views >= 3)
                    & ((opacity < 0.05) | (suspect & unconfirmed))
                )
            # Bound changes in support per maintenance pass, even on a camera cut.
            budget = min(len(keep) // (10 if initial else 50), len(keep) - 100)
            if self.native:
                budget = len(keep) - 100
            if budget > 0:
                idx = torch.where(weak)[0]
                if len(idx) > budget:
                    idx = idx[opacity[idx].topk(budget, largest=False).indices]
                keep[idx] = False
        pruned = len(keep) - int(keep.sum())
        slots = min(capacity - len(keep) + pruned, len(keep) // 10)
        if self.native:
            slots = capacity - len(keep) + pruned
        active = (
            torch.where(keep & (score >= 0.0002) & (views >= (1 if self.native else 2)))[0]
            if self.densify
            else keep.new_empty(0, dtype=torch.long)
        )
        if len(active) > slots:
            active = active[score[active].topk(slots).indices]
        self.stats[:, :3].zero_()
        # MonoGS scales the configured extent by the six-metre scene radius.
        boundary = (0.3 if initial else 0.01) * (6 if self.native else 1)
        large = size[active] > boundary
        split, clone = active[large], active[~large]
        keep[split] = False
        # Parents are retired only when both children fit in the map.
        source = torch.cat((split, split, clone))
        extra = {
            name: getattr(model, name)[source]
            for name in ("means", "quats", "scales", "features_dc", "features_rest", "opacities")
        }
        n = len(split)
        if n:
            scales = model.scales[split].exp()
            axes = quat_to_rotmat(torch.nn.functional.normalize(model.quats[split]))
            if self.native:
                # Two independent local Gaussian offsets, rotated into world axes.
                offsets = torch.randn_like(extra["means"][: 2 * n]) * scales.repeat(2, 1)
                extra["means"][: 2 * n] += torch.bmm(
                    axes.repeat(2, 1, 1), offsets[..., None]
                ).squeeze(-1)
            else:
                major = scales.argmax(1)
                direction = axes[torch.arange(n, device=split.device), :, major]
                shift = direction * (size[split, None] * 0.5)
                extra["means"][:n] += shift
                extra["means"][n : 2 * n] -= shift
            extra["scales"][: 2 * n] -= math.log(1.6)
        result = keep, extra, len(clone), n, pruned
        return (*result, source) if return_parents else result
