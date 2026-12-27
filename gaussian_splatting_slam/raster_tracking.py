"""Direct RGB-D pose optimization using gsplat projection and a frozen map."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from gsplat._torch_impl import quat_to_rotmat
from gsplat.project_gaussians import project_gaussians
from gsplat.sh import spherical_harmonics
from nerfstudio.models.splatfacto import projection_matrix
from scipy.spatial.transform import Rotation

from .tracking_raster import rasterize


class _PoseProjection(torch.autograd.Function):
    """Use gsplat's forward with a pose-only adjoint of its clamped footprint."""

    @staticmethod
    def forward(ctx, delta, means, quats, scales, projection, near_plane):
        import _splatslam_rgbd as cuda

        xyz, rotated = cuda.pose_forward(means, quats, delta)
        xy, z, radii, conics, hits, cov = project_gaussians(
            xyz, scales, 1, rotated, *projection, clip_thresh=near_plane
        )
        view, _, fx, fy, _, _, h, w, _ = projection
        ctx.save_for_backward(xyz, cov, radii, conics, view, delta)
        ctx.camera = fx, fy, h, w
        return xy, z, radii, conics, hits

    @staticmethod
    def backward(ctx, gxy, gz, _gr, gq, _gh):
        import _splatslam_rgbd as cuda

        grad = cuda.projection_backward(*ctx.saved_tensors, *ctx.camera, gxy, gz, gq)
        return grad, None, None, None, None, None


class _ProjectionGrad(torch.autograd.Function):
    """Adapt the backward pass of gsplat 0.1.3 to the pinhole projection."""

    @staticmethod
    def forward(ctx, xy, z, conics, principal):
        ctx.save_for_backward(xy, z, principal)
        return xy, z, conics

    @staticmethod
    def backward(ctx, grad_xy, grad_z, grad_conics):
        xy, z, principal = ctx.saved_tensors
        # project_pix_vjp omits the homogeneous denominator's contribution.
        # For xy = f * XY / (Z + eps) + principal, route it through Z.
        grad_z = grad_z - ((xy - principal) * grad_xy).sum(-1) / (z + 1e-6)
        # gsplat expands the conic VJP into a symmetric 2x2 matrix.
        conics = grad_conics.clone()
        conics[:, 1].mul_(0.5)
        return grad_xy, grad_z, conics, None


class _PoseTransform(torch.autograd.Function):
    """Move the frozen map by the inverse camera motion. Only delta is trainable."""

    @staticmethod
    def forward(ctx, means, quats, delta):
        import _splatslam_rgbd as cuda

        xyz, rotated = cuda.pose_forward(means, quats, delta)
        ctx.save_for_backward(xyz, rotated, delta)
        return xyz, rotated

    @staticmethod
    def backward(ctx, grad_xyz, grad_rotated):
        import _splatslam_rgbd as cuda

        return None, None, cuda.pose_backward(*ctx.saved_tensors, grad_xyz, grad_rotated)


class FrozenMap:
    """Render pose changes by applying the inverse motion to detached splats.

    gsplat 0.1.3 differentiates Gaussian centers and quaternions, but does
    not propagate gradients into its view matrix. Rotate about the initial
    camera center to keep rotation and translation updates independent.
    """

    @torch.no_grad()
    def __init__(
        self,
        model,
        pose,
        intrinsics,
        height,
        width,
        downsample=2,
        *,
        near_plane=0.01,
        stable_projection=False,
    ):
        if not math.isfinite(near_plane) or near_plane <= 0:
            raise ValueError("Expected a positive tracking near plane in metres")
        self.near_plane = near_plane
        self.stable_projection = stable_projection
        self.pose = pose
        self.center = pose[:3, 3]
        self.means = model.means.detach() - self.center
        # Calculate order groups before projection. Culled points can share a
        # zero sentinel depth even if they lie on entirely different surfaces.
        initial_z = self.means @ pose[:3, 2]
        unique, self.order_groups = torch.unique(initial_z, return_inverse=True)
        self.group_count = len(unique)
        self.quats = F.normalize(model.quats.detach())
        self.scales = model.scales.exp()
        self.opacity = model.opacities.sigmoid()
        degree = min(model.step // model.config.sh_degree_interval, model.config.sh_degree)
        features = torch.cat((model.features_dc[:, None], model.features_rest), 1)
        self.colors = (
            spherical_harmonics(degree, F.normalize(self.means), features) + 0.5
        ).clamp_min(0)
        self.h, self.w = height // downsample, width // downsample
        fx, fy, cx, cy = [float(x) / downsample for x in intrinsics]
        self.principal = pose.new_tensor([cx - 0.5, cy - 0.5])
        # Means have already been translated to the initial camera center.
        view = torch.eye(4, device=pose.device)
        view[:3, :3] = pose[:3, :3].T
        proj = projection_matrix(
            0.001,
            1000,
            2 * math.atan(self.w / (2 * fx)),
            2 * math.atan(self.h / (2 * fy)),
            pose.device,
        )
        self.projection = (
            view[:3],
            proj @ view,
            fx,
            fy,
            cx,
            cy,
            self.h,
            self.w,
            ((self.w + 15) // 16, (self.h + 15) // 16, 1),
        )

    def render(self, delta, *, normalize=True):
        # Delta is a local world-axis rotation vector plus translation in metres.
        if self.stable_projection:
            xy, z, radii, conics, hits = _PoseProjection.apply(
                delta, self.means, self.quats, self.scales, self.projection, self.near_plane
            )
        else:
            xyz, rotated = _PoseTransform.apply(self.means, self.quats, delta)
            xy, z, radii, conics, hits, _ = project_gaussians(
                xyz, self.scales, 1, rotated, *self.projection, clip_thresh=self.near_plane
            )
            xy, z, conics = _ProjectionGrad.apply(xy, z, conics, self.principal)
        # Rasterize z as a feature to differentiate axial depth as well as screen motion.
        features = torch.cat((self.colors, z[:, None]), dim=1)
        # Exactly coplanar splats have no unique visibility order. Keep each
        # initial tie group together for this local solve only. The feature
        # above always uses the actual, differentiable camera-axis depth.
        sort_depth = z
        if self.group_count < len(z):
            with torch.no_grad():
                if self.stable_projection:
                    xyz, _ = _PoseTransform.apply(self.means, self.quats, delta)
                full_z = xyz @ self.pose[:3, 2]
                order = z.new_zeros(self.group_count)
                order.scatter_reduce_(0, self.order_groups, full_z, "mean", include_self=False)
                sort_depth = order[self.order_groups]
        image, alpha = rasterize(
            xy,
            sort_depth,
            radii,
            conics,
            hits,
            features,
            self.opacity,
            self.h,
            self.w,
        )
        if not normalize:
            return image[..., :3], image[..., 3], alpha
        normalized = image / alpha[..., None].clamp_min(1e-5)
        return normalized[..., :3], normalized[..., 3], alpha

    @torch.no_grad()
    def camera_pose(self, delta):
        q = F.normalize(torch.cat((delta.new_ones(1), delta[:3] * 0.5)), dim=0)
        inverse = quat_to_rotmat(q[None])[0].T
        pose = self.pose.clone()
        pose[:3, :3] = inverse @ self.pose[:3, :3]
        pose[:3, 3] = self.center - inverse @ delta[3:]
        return pose


def track(model, initial_pose, intrinsics, batch, iterations):
    """Return the best estimated camera-to-world pose, without a mapping update."""
    if iterations < 1:
        raise ValueError("Tracking requires at least one pose update")
    depth = batch["depth_image"][..., 0]
    scene = FrozenMap(model, initial_pose, intrinsics, *depth.shape)
    target = F.avg_pool2d(batch["image"].float().permute(2, 0, 1), 2).permute(1, 2, 0) / 255
    depth = depth[1::2, 1::2]
    valid = torch.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("Tracking requires valid predicted depth")
    depth = torch.where(valid, depth, 0)
    delta = initial_pose.new_zeros(6, requires_grad=True)
    optimizer = torch.optim.Adam([delta], fused=True)
    best_loss = math.inf
    for step in range(iterations + 1):
        # Score the last update without constructing another gradient graph.
        with torch.set_grad_enabled(step < iterations):
            rgb, z, alpha = scene.render(delta)
            # Differentiate normalized RGB and depth, but do not let the
            # camera hide difficult pixels by lowering the support weight.
            weight = alpha.detach().square() * valid
            support = weight.sum()
            photo = (rgb - target).abs().mean(-1)
            geometric = (z - depth).abs().clamp(max=0.5)
            loss = ((photo + 0.2 * geometric) * weight).sum() / support.clamp_min(1e-8)
        stats = [loss.detach().view(1), support.view(1)]
        if step < iterations:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            stats.append(delta.grad)
        # A single host read checks support, score and all pose
        # gradients. Empty bins produce zero coverage, never an opaque image.
        score, mass, *gradients = torch.cat(stats).tolist()
        if mass < 0.025 * weight.numel():
            if step == 0:
                raise RuntimeError("Insufficient map coverage for RGB-D tracking")
            break
        if not math.isfinite(score) or not math.isfinite(mass):
            raise RuntimeError("Non-finite tracking objective")
        if step == 0:
            start = score
        if score < best_loss:
            best_loss = score
            best_delta = delta.detach().clone()
            coverage = mass / weight.numel()
        if step == iterations:
            break
        if not all(map(math.isfinite, gradients)):
            raise RuntimeError("Invalid camera gradient")
        optimizer.param_groups[0]["lr"] = 0.003 * (1 - 0.9 * step / iterations)
        optimizer.step()
    return scene.camera_pose(best_delta), dict(
        tracking_initial=start, tracking_loss=best_loss, tracking_support=coverage
    )


def camera_increment(twist):
    """SE(3) exponential in camera coordinates, ordered rotation then translation."""
    omega, rho = twist[:3], twist[3:]
    angle = np.linalg.norm(omega)
    if angle < 1e-5:
        a, b = 0.5, 1.0 / 6.0
    else:
        a = (1 - np.cos(angle)) / angle**2
        b = (angle - np.sin(angle)) / angle**3
    cross = np.cross(omega, rho)
    return Rotation.from_rotvec(omega), rho + a * cross + b * np.cross(omega, cross)


def motion_penalty(rotation, translation, weight):
    """Quadratic displacement from the initial camera, in radians and metres.

    For a left increment the translation also rotates, preserving its norm.
    The log-rotation norm has radial derivative equal to the rotation vector
    for the half-squared cost. Both derivatives are in the local camera frame.
    """
    offset = np.concatenate((rotation.as_rotvec(), translation))
    return 0.5 * weight * (offset @ offset), weight * offset


def track_monogs(
    model,
    initial_pose,
    intrinsics,
    batch,
    iterations,
    *,
    motion_weight=0.0,
    near_plane=0.01,
    stable_projection=False,
    exposure=False,
    monogs_native=False,
):
    """Optimize pose and optional per-frame exposure against a frozen RGB-D map."""
    from .tracking_loss import TrackingLoss

    if iterations < 1:
        raise ValueError("Tracking requires at least one pose update")
    if not math.isfinite(motion_weight) or motion_weight < 0:
        raise ValueError("Invalid motion penalty weight")
    objective = TrackingLoss(batch)
    scene = FrozenMap(
        model,
        initial_pose,
        intrinsics,
        *batch["image"].shape[:2],
        downsample=1,
        near_plane=near_plane,
        stable_projection=stable_projection,
    )
    original = scene.means, scene.quats
    # The camera basis is fixed for projection. Transform a fresh copy of the
    # original splats for each accumulated pose, then differentiate at zero.
    origin = initial_pose.detach().cpu().double().numpy()
    basis = Rotation.from_matrix(origin[:3, :3])
    rotation, translation = Rotation.identity(), np.zeros(3)
    local = initial_pose.new_zeros(6, requires_grad=True)
    # Adam state persists across retractions. Update the affine coefficients
    # alongside the twist to keep one device-to-host synchronization per step.
    rates = np.array([0.003] * 3 + [0.001] * 3 + ([0.01, 0.01] if exposure else []))
    first, second = np.zeros_like(rates), np.zeros_like(rates)
    affine = np.zeros(2)
    accepted_score = math.inf
    converged = False
    for step in range(iterations + 1):
        final = step == iterations or converged
        with torch.set_grad_enabled(not final):
            correction = local.new_tensor(affine, requires_grad=not final) if exposure else None
            rgb, z, alpha = scene.render(local, normalize=False)
            loss, support = objective(rgb, z, alpha, correction)
        values = [loss.detach().view(1), support.view(1)]
        if not final:
            variables = (local, correction) if exposure else (local,)
            values.extend(torch.autograd.grad(loss, variables))
        metrics = torch.cat(values).cpu().double().numpy()
        if not np.isfinite(metrics).all():
            raise RuntimeError("Non-finite camera objective or gradient")
        score, mass = metrics[:2]
        if motion_weight:
            penalty, prior_gradient = motion_penalty(rotation, translation, motion_weight)
            score += penalty
        if mass < 0.025:
            if not step:
                raise RuntimeError("Insufficient map coverage for RGB-D tracking")
            break
        if not step:
            start = score
        # MonoGS returns the last iterate. Legacy profiles retain the lowest
        # supported loss, always taking pose and exposure from the same step.
        if monogs_native or score < accepted_score:
            accepted_score, coverage = score, mass
            accepted_rotation, accepted_translation = rotation, translation
            accepted_affine = affine.copy()
            if monogs_native:
                rendered_z, rendered_alpha = z.detach(), alpha.detach()
        if final:
            break

        # A left camera-frame twist corresponds to rotating both world-axis
        # gradients back through the constant projection basis.
        gradient = metrics[2:]
        gradient[:6] = basis.inv().apply(gradient[:6].reshape(2, 3)).reshape(6)
        if motion_weight:
            gradient[:6] += prior_gradient
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        m = first / (1 - 0.9 ** (step + 1))
        v = second / (1 - 0.999 ** (step + 1))
        increment = -rates * m / (np.sqrt(v) + 1e-8)
        if exposure:
            affine += increment[6:]
        twist = increment[:6]
        converged = np.linalg.norm(twist) < 1e-4
        dr, dt = camera_increment(twist)
        rotation, translation = dr * rotation, dr.apply(translation) + dt
        # Encode the cumulative transform for the frozen-map CUDA kernel.
        q = (basis * rotation * basis.inv()).as_quat()
        update = np.concatenate((2 * q[:3] / q[3], basis.apply(translation)))
        scene.means, scene.quats = _PoseTransform.apply(*original, local.new_tensor(update))

    pose = np.eye(4)
    corrected = basis * accepted_rotation.inv()
    pose[:3, :3] = corrected.as_matrix()
    pose[:3, 3] = origin[:3, 3] - corrected.apply(accepted_translation)
    stats = dict(
        tracking_initial=float(start),
        tracking_loss=float(accepted_score),
        tracking_support=float(coverage),
        tracking_iterations=step,
        tracking_converged=bool(converged),
    )
    if exposure:
        stats["exposure"] = accepted_affine.tolist()
    if monogs_native:
        valid = (rendered_z > 0) & torch.isfinite(rendered_z) & (rendered_alpha > 0.95)
        depths = rendered_z[valid]
        if not depths.numel():
            raise RuntimeError("No supported depth for keyframe selection")
        stats["rendered_median_m"] = depths.median().item()
    return initial_pose.new_tensor(pose), stats
