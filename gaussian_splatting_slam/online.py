"""Incremental RGB-D mapping with one persistent SplatSLAM model and Adam state."""

import math
import random
from collections import deque
from copy import deepcopy

import torch
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.models.splatfacto import RGB2SH

from .joint_raster import render_joint
from .metric import MetricMethod
from .refinement import DensityControl, adaptive_scales
from .tracking_raster import raster_visibility
from .tracking_loss import apply_exposure
from .window_adjustment import WindowAdjustment, rgbd_losses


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
def keyframe_seeds(camera, batch, initial):
    """Sample the full predicted RGB-D keyframe using MonoGS TUM ratios."""
    depth = batch["depth_image"][..., 0]
    rgb = batch["image"].float() / 255
    valid = torch.isfinite(depth) & (depth > 0) & (depth < 100) & (rgb.sum(-1) > 0.01)
    v, u = torch.where(valid)
    count = len(v) // (32 if initial else 128)
    ids = torch.randperm(len(v), device=v.device)[:count]
    v, u = v[ids], u[ids]
    z = depth[v, u]
    x = (u - camera.cx.item()) * z / camera.fx.item()
    y = (v - camera.cy.item()) * z / camera.fy.item()
    pose = camera.camera_to_worlds[0]
    xyz = torch.stack((x, -y, -z), dim=1) @ pose[:, :3].T + pose[:, 3]
    color = apply_exposure(rgb[v, u], batch.get("exposure")).clamp(0, 1)
    # Irregular samples have no insertion grid to bound the neighbor estimate.
    fallback = ((z / camera.fx.item()).log()[:, None]).expand(-1, 3)
    scales = torch.full_like(fallback, torch.inf) if count >= 4 else fallback
    return xyz, (255 * color).byte(), scales


@torch.no_grad()
def resize_map(model, optimizer, keep, additions):
    """Apply the same row selection to every parameter and both Adam moments."""
    for group in optimizer.param_groups:
        name = group["name"]
        (old,) = group["params"]
        extra = additions[name]
        new = torch.nn.Parameter(torch.cat((old[keep], extra)), requires_grad=old.requires_grad)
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

    def __init__(
        self,
        window=5,
        max_points=60000,
        *,
        keyframe_mode=False,
        keyframe_steps=0,
        joint_window=False,
        seed_spacing=8,
        rotation_keyframes=False,
        adaptive_seeds=False,
        densify=False,
        raster_overlap=False,
        scheduled_pruning=False,
        near_plane=0.01,
        exposure=False,
        local_ba=False,
        rgbd_preset=False,
    ):
        if keyframe_steps < 0 or (keyframe_steps and not keyframe_mode):
            raise ValueError(
                "Extra keyframe steps require keyframe mapping and must be nonnegative"
            )
        if joint_window and not keyframe_mode:
            raise ValueError("Joint window mapping requires keyframe mode")
        if rotation_keyframes and not keyframe_mode:
            raise ValueError("Rotation keyframes require a keyframe profile")
        if not keyframe_mode and any((adaptive_seeds, densify, raster_overlap, scheduled_pruning)):
            raise ValueError("Density and overlap options require a keyframe profile")
        if (exposure or local_ba or rgbd_preset) and not joint_window:
            raise ValueError("Camera adjustment requires joint window mapping")
        if rgbd_preset and not all(
            (exposure, local_ba, densify, adaptive_seeds, scheduled_pruning, raster_overlap)
        ):
            raise ValueError("Incomplete SplatSLAM RGB-D preset")
        self.exposure = exposure
        self.local_ba = local_ba
        self.rgbd_preset = rgbd_preset
        self.adjustment = None
        self.adaptive_seeds = adaptive_seeds
        self.densify = densify
        self.raster_overlap = raster_overlap
        self.scheduled_pruning = scheduled_pruning
        self.near_plane = near_plane
        self.density = None
        self.rotation_keyframes = rotation_keyframes
        if type(seed_spacing) is not int or seed_spacing < 1:
            raise ValueError("Gaussian seed spacing must be a positive integer")
        self.seed_spacing = seed_spacing
        self.joint_window = joint_window
        self.keyframe_mode = keyframe_mode
        self.keyframe_steps = keyframe_steps
        self.window = deque(maxlen=8 if keyframe_mode else window)
        self.keyframes = 0
        self.frames_since_keyframe = 0
        self.history = []
        self.max_points = max_points
        self.step = 0
        self.model = None
        self.support = self.conflicts = None
        self.config = deepcopy(MetricMethod.config)
        if keyframe_mode:
            self.config.pipeline.model.background_color = "black"
            self.config.pipeline.model.depth_loss_weight = 0.1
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
            if self.keyframe_mode and name == "scales":
                groups[-1]["lr"] = 0.006
        self.optimizer = torch.optim.Adam(groups)

    @torch.no_grad()
    def extend(self, camera, batch):
        if self.rgbd_preset:
            points, colors, scales = keyframe_seeds(camera, batch, self.model is None)
        else:
            rendered = None if self.model is None else self.model.eval()(camera)
            points, colors, scales = candidates(camera, batch, rendered, stride=self.seed_spacing)
        count = 0
        if self.model is not None:
            if self.rgbd_preset:
                keep = torch.ones_like(self.support, dtype=torch.bool)
            else:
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
        if self.adaptive_seeds:
            scales = adaptive_scales(points, batch["depth_image"], scales)
        if self.model is None:
            self.initialize(points, colors)
            if self.rgbd_preset:
                self.model.opacities.zero_()
                self.model.quats.zero_()
                self.model.quats[:, 0] = 1
            if self.adaptive_seeds:
                self.model.scales.copy_(scales)
            if self.densify or self.scheduled_pruning:
                self.model.collect_screen_gradients = self.densify
                self.density = DensityControl(
                    points, self.densify, self.scheduled_pruning, native=self.rgbd_preset
                )
            self.support = torch.zeros(n, dtype=torch.int32, device=points.device)
            self.conflicts = torch.zeros_like(self.support)
            self.unsupported_pruned = 0
            return n, 0
        removed = self.model.num_points - count
        if n or removed:
            quats = points.new_zeros(n, 4)
            quats[:, 0] = 1
            self._resize(
                keep,
                {
                    "means": points,
                    "scales": scales,
                    "quats": quats,
                    "features_dc": RGB2SH(colors.float() / 255),
                    "features_rest": points.new_zeros(n, *self.model.features_rest.shape[1:]),
                    "opacities": torch.logit(
                        points.new_full((n, 1), 0.5 if self.rgbd_preset else 0.1)
                    ),
                },
            )
        return n, removed

    @torch.no_grad()
    def _resize(self, keep, additions, *, parents=None, split_count=0):
        """Resize Gaussian rows and expose their lineage to auxiliary map state.

        New observations have no parents. Density control appends two blocks of
        split_count children, then clones, all indexed into the original rows.
        """
        n = len(additions["means"])
        self.support = torch.cat((self.support[keep], self.support.new_zeros(n)))
        self.conflicts = torch.cat((self.conflicts[keep], self.conflicts.new_zeros(n)))
        if self.density is not None:
            self.density.resize(keep, n, self.step)
        resize_map(self.model, self.optimizer, keep, additions)

    def _visibility(self, camera, batch):
        if self.raster_overlap:
            return raster_visibility(self.model, camera, self.near_plane)
        return observation_masks(self.model.means, camera, batch)[0]

    @torch.no_grad()
    def _select_keyframe(self, camera, batch):
        """Adapt MonoGS RGB-D overlap and motion tests to predicted depth."""
        if self.window:
            self.frames_since_keyframe += 1
            building = len(self.window) < self.window.maxlen
            # On widely spaced observations the initial window can lose
            # overlap before five frames. Keep the visibility test below.
            if (
                building
                and self.frames_since_keyframe < 5
                and not batch.get("early_keyframe", False)
            ):
                return False

            # Reproject both views using the same surviving rows. Cached IDs
            # would be stale after pruning, splitting or insertion.
            current = self._visibility(camera, batch)
            previous = self._visibility(*self.window[-1])
            overlap = (current & previous).sum() / (current | previous).sum().clamp_min(1)
            if building:
                accept = overlap < 0.9
            else:
                depth = batch["depth_image"]
                median = (
                    batch["rendered_median_m"]
                    if self.rgbd_preset
                    else depth[torch.isfinite(depth) & (depth > 0)].median()
                )
                center = camera.camera_to_worlds[0, :, 3]
                last = self.window[-1][0].camera_to_worlds[0, :, 3]
                distance = (center - last).norm()
                accept = (distance > 0.08 * median) | ((overlap < 0.9) & (distance > 0.05 * median))
                if self.rotation_keyframes and self.frames_since_keyframe >= 5:
                    # Pure turns can expose new surfaces with negligible translation.
                    # trace(R_last.T @ R_now) = 1 + 2 cos(angle). Use a 0.1 rad
                    # threshold (about 51 pixels near the centre at fx = 512).
                    previous_axes = self.window[-1][0].camera_to_worlds[0, :, :3]
                    axes = camera.camera_to_worlds[0, :, :3]
                    accept |= (previous_axes * axes).sum() < 1 + 2 * math.cos(0.1)
            if not accept:
                return False
            if len(self.window) > 1:
                self._evict_keyframe(current, camera)

        self.window.append((camera, batch))
        self.keyframes += 1
        self.frames_since_keyframe = 0
        return True

    @torch.no_grad()
    def _evict_keyframe(self, current, camera):
        # Protect the incoming view and its immediate predecessor. Prefer
        # removing old views with little overlap, then spatially redundant ones.
        candidates = list(self.window)[:-1]
        masks = torch.stack([self._visibility(*view) for view in candidates])
        denominator = torch.minimum(masks.sum(1), current.sum()).clamp_min(1)
        overlap = (masks & current).sum(1) / denominator
        stale = (overlap <= 0.3).tolist()
        if any(stale):
            index = stale.index(True)
        elif len(self.window) == self.window.maxlen:
            centers = torch.stack([v.camera_to_worlds[0, :, 3] for v, _ in candidates])
            distances = torch.cdist(centers, centers)
            distances.fill_diagonal_(torch.inf)
            redundancy = (distances + 1e-6).reciprocal().sum(1)
            distance = (centers - camera.camera_to_worlds[0, :, 3]).norm(dim=1)
            index = int((distance.sqrt() * redundancy).argmax())
        else:
            return

        old = self.window[index]
        del self.window[index]
        if self.rgbd_preset:
            # Sample from every past keyframe without parking the entire video on the GPU.
            view, sample = old
            sample.pop("observed", None)
            self.history.append(
                (
                    view,
                    dict(
                        sample, image=sample["image"].cpu(), depth_image=sample["depth_image"].cpu()
                    ),
                )
            )
            return
        # Uniform reservoir over all evicted keyframes, bounded to 16 RGB-D
        # pairs even on full-length runs. Each keyframe leaves the window once.
        if len(self.history) < 16:
            self.history.append(old)
        else:
            slot = random.randrange(self.keyframes - len(self.window))
            if slot < len(self.history):
                self.history[slot] = old

    def _mapping_views(self, camera, batch, keyframe, iterations):
        # Use one view per update so the gradient graph stays small. Always
        # supervise the incoming RGB-D frame, including non-keyframes.
        yield camera, batch
        active = list(self.window)
        if keyframe:
            active.pop()
        random.shuffle(active)
        for i in range(1, iterations):
            if self.history and i % 4 == 3:
                yield random.choice(self.history)
            else:
                if not active:
                    active = list(self.window)
                    if not keyframe:
                        active.append((camera, batch))
                    random.shuffle(active)
                yield active.pop()

    def _window_views(self):
        # The newest keyframe is at the end of the deque. Re-sample up to
        # two distinct evicted views for each optimizer step.
        yield from reversed(self.window)
        for view, sample in random.sample(self.history, min(2, len(self.history))):
            if self.rgbd_preset:
                device = self.model.means.device
                sample = dict(
                    sample,
                    image=sample["image"].to(device),
                    depth_image=sample["depth_image"].to(device),
                )
            yield view, sample

    def _rgbd_losses(self, outputs, sample):
        raw_z = outputs["depth"] * outputs["depth_alpha"]
        return rgbd_losses(outputs["rgb"], raw_z, sample)

    def _backward_views(self, views, *, bootstrap=False):
        # Accumulate the sum of view gradients with one render graph live at
        # a time. The shape regularizer applies once per optimizer step.
        photo = geometry = 0
        for count, (view, sample) in enumerate(views, 1):
            depth_xy = None
            if self.rgbd_preset:
                pose = self.adjustment.poses.get(sample["frame_index"]) if self.adjustment else None
                rgb, z = render_joint(self.model, view, pose, self.near_plane)
                losses = rgbd_losses(rgb, z, sample)
                del rgb, z
            else:
                outputs = self.model(view)
                losses = self._rgbd_losses(outputs, sample)
                depth_xy = outputs.get("depth_xy")
                del outputs
            sum(losses.values()).backward()
            if self.density is not None:
                self.density.observe(
                    self.model, self.step + 1, *sample["image"].shape[:2], depth_xy
                )
            photo = photo + losses["main_loss"].detach()
            geometry = geometry + losses["depth_loss"].detach()
        penalty = photo.new_zeros(())
        if not bootstrap:
            scales = self.model.scales.exp()
            penalty = 10 * (scales - scales.mean(dim=1, keepdim=True)).abs().mean()
        if not torch.isfinite(photo + geometry + penalty):
            raise RuntimeError(f"Non-finite RGB-D loss at update {self.step}")
        if not bootstrap:
            penalty.backward()
        return dict(main_loss=photo / count, depth_loss=geometry / count), count

    def update(self, camera, batch, iterations):
        if iterations < 1:
            raise ValueError("Every mapping frame requires at least one RGB-D update")
        initial = self.model is None
        adjustment = None
        if self.exposure or self.local_ba or self.rgbd_preset:
            # Keep refinement state private to each view even if the caller
            # reuses its input dictionary on subsequent frames.
            batch = dict(batch)
            index = batch["frame_index"]
            if type(index) is not int or index < 0 or (index == 0) != initial:
                raise ValueError("Camera adjustment needs zero-based frame indices")
            if self.exposure:
                ab = [0.0, 0.0] if initial else batch.get("exposure", [0.0, 0.0])
                batch["exposure"] = batch["depth_image"].new_tensor(ab)
            else:
                batch.pop("exposure", None)
        cloned = split = pruned = reset = 0
        if self.rgbd_preset:
            # Compute overlap before inserting points. Every visibility mask
            # must refer to the same rows as the map used during tracking.
            keyframe = self._select_keyframe(camera, batch)
            added, removed = self.extend(camera, batch) if keyframe else (0, 0)
            if keyframe and not initial:
                self.density.stats[:, :3].zero_()
        else:
            added, removed = self.extend(camera, batch)
        if self.keyframe_mode:
            # Keep the checkpoint layout compatible with Splatfacto while
            # reproducing view-independent colour (zero higher SH orders).
            self.model.features_rest.requires_grad_(False)
            if not self.rgbd_preset:
                keyframe = self._select_keyframe(camera, batch)
            if keyframe and self.keyframes > 1:
                iterations += self.keyframe_steps
            joint = self.joint_window and (keyframe or self.rgbd_preset) and self.keyframes > 1
            if joint and (self.local_ba or self.exposure):
                if keyframe:
                    self.adjustment = WindowAdjustment(self.window, self.local_ba, self.exposure)
                adjustment = self.adjustment
                adjustment.begin()
            views = self._mapping_views(camera, batch, keyframe, iterations)
        else:
            self.window.append((camera, batch))
        self.model.train()
        rendered = 0
        bootstrap = self.rgbd_preset and initial
        for i in range(iterations):
            self.model.step_cb(self.step)
            self.optimizer.zero_grad(set_to_none=True)
            if self.keyframe_mode:
                for group in self.optimizer.param_groups:
                    if group["name"] == "means":
                        group["lr"] = (
                            0.00096 if bootstrap else 0.00096 * 0.01 ** min(self.step / 30000, 1.0)
                        )
                replay = joint or (self.rgbd_preset and not initial)
                selected = self._window_views() if replay else (next(views),)
                losses, count = self._backward_views(selected, bootstrap=bootstrap)
                rendered += count
            else:
                # Always optimize the incoming frame first, then interleave older views.
                offset = (
                    0
                    if i % 2 == 0 or len(self.window) == 1
                    else 1 + (i // 2) % (len(self.window) - 1)
                )
                view, sample = self.window[-1 - offset]
                losses = self.model.get_loss_dict(self.model(view), sample)
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite RGB-D loss at update {self.step}")
                loss.backward()
            if adjustment is not None:
                adjustment.step(self.model, self.near_plane, joint_render=self.rgbd_preset)
            if not self.rgbd_preset:
                self.optimizer.step()
            self.step += 1
            if self.density is not None:
                due = self.step % 100 == int(self.rgbd_preset) if initial else self.step % 150 == 50
                if due:
                    keep, extra, nc, ns, deletions, parents = self.density.plan(
                        self.model,
                        self.step,
                        initial,
                        self.max_points,
                        self.support,
                        self.conflicts,
                        return_parents=True,
                    )
                    if self.rgbd_preset or nc or ns or deletions:
                        self._resize(keep, extra, parents=parents, split_count=ns)
                        added += nc + 2 * ns
                        removed += ns + deletions
                        cloned += nc
                        split += ns
                        pruned += deletions
                reset += self.density.reset(
                    self.model, self.optimizer, self.step, initial, self.support, self.conflicts
                )
            if self.rgbd_preset:
                # The original mapper replaces densified tensors before Adam,
                # so a new row cannot receive a gradient computed for its parent.
                self.optimizer.step()
        stats = dict(
            step=self.step,
            added=added,
            removed=removed,
            unsupported_pruned=self.unsupported_pruned,
            gaussians=self.model.num_points,
            window=len(self.window),
            rgb_loss=losses["main_loss"].item(),
            weighted_depth_loss=losses["depth_loss"].item(),
        )
        if self.density is not None:
            stats.update(cloned=cloned, split=split, density_pruned=pruned, opacity_reset=reset)
        if self.keyframe_mode:
            stats.update(
                keyframe=keyframe,
                keyframes=self.keyframes,
                mapping_iterations=iterations,
                mapping_views=rendered,
            )
        if self.local_ba or self.exposure or self.rgbd_preset:
            stats["active_keyframes"] = [s["frame_index"] for _, s in reversed(self.window)]
        if adjustment is not None:
            stats["keyframe_updates"] = adjustment.finish()
        return stats
