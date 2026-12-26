"""Direct RGB-D pose optimization using gsplat projection and a frozen map."""

import math

import torch
import torch.nn.functional as F
from gsplat._torch_impl import quat_to_rotmat
from gsplat.project_gaussians import project_gaussians
from gsplat.sh import spherical_harmonics
from nerfstudio.models.splatfacto import projection_matrix

from .tracking_raster import rasterize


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
    def __init__(self, model, pose, intrinsics, height, width, downsample=2):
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

    def render(self, delta):
        # Delta is a local world-axis rotation vector plus translation in metres.
        xyz, rotated = _PoseTransform.apply(self.means, self.quats, delta)
        xy, z, radii, conics, hits, _ = project_gaussians(
            xyz, self.scales, 1, rotated, *self.projection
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
    exposure = initial_pose.new_zeros(2, requires_grad=True)
    optimizer = torch.optim.Adam(
        [{"params": [delta]}, {"params": [exposure], "lr": 0.005}], fused=True
    )
    best_loss = math.inf
    for step in range(iterations + 1):
        # Score the last update without constructing another gradient graph.
        with torch.set_grad_enabled(step < iterations):
            rgb, z, alpha = scene.render(delta)
            # Differentiate normalized RGB and depth, but do not let the
            # camera hide difficult pixels by lowering the support weight.
            weight = alpha.detach().square() * valid
            support = weight.sum()
            photo = (rgb * exposure[0].exp() + exposure[1] - target).abs().mean(-1)
            geometric = (z - depth).abs().clamp(max=0.5)
            loss = ((photo + 0.2 * geometric) * weight).sum() / support.clamp_min(1e-8)
            loss = loss + 0.1 * exposure.square().sum()
        stats = [loss.detach().view(1), support.view(1)]
        if step < iterations:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            stats.extend((delta.grad, exposure.grad))
        # A single host read checks support, score and all pose/exposure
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
