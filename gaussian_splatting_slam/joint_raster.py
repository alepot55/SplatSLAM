"""Single-pass, degree-zero RGB-D rendering for joint map and keyframe updates."""

import math

import torch
import torch.nn.functional as F
from gsplat.project_gaussians import project_gaussians
from nerfstudio.models.splatfacto import projection_matrix

from .raster_tracking import _ProjectionGrad
from .tracking_raster import rasterize_map


class _JointProjection(torch.autograd.Function):
    """Attach the camera tangent at the current pose to an existing map projection."""

    @staticmethod
    def forward(ctx, xy, z, conics, rotation, translation, xyz, cov, radii, view, camera):
        # LocalPose retracts each optimizer step into the camera, so the current
        # increment is always zero and the map projection already is the forward.
        ctx.save_for_backward(xyz, cov, radii, conics, view)
        ctx.camera = camera
        return xy, z, conics

    @staticmethod
    def backward(ctx, gxy, gz, gq):
        import _splatslam_rgbd as cuda

        xyz, cov, radii, conics, view = ctx.saved_tensors
        world = cuda.projection_backward(
            xyz, cov, radii, conics, view, xyz.new_zeros(6), *ctx.camera, gxy, gz, gq
        )
        # The pose VJP uses world axes about the camera center. Adam's increments
        # are camera-frame rotation and translation. Return the original packed
        # gradients unchanged for the separate gsplat map adjoint below.
        rotation, translation = (world.view(2, 3) @ view[:, :3].T).unbind()
        return gxy, gz, gq, rotation, translation, None, None, None, None, None


def render_joint(model, view, pose, near_plane):
    """Return composited RGB and unnormalized axial depth for one mapping view."""
    if pose is None:
        camera = view.camera_to_worlds[0]
        c2w = camera * camera.new_tensor([1, -1, -1, 1])
        fx, fy, cx, cy = [x.item() for x in (view.fx, view.fy, view.cx, view.cy)]
    else:
        c2w = pose.pose
        fx, fy, cx, cy = pose.intrinsics
    height, width = int(view.height.item()), int(view.width.item())
    xyz = model.means - c2w[:3, 3]
    basis = torch.eye(4, device=xyz.device, dtype=xyz.dtype)
    basis[:3, :3] = c2w[:3, :3].T
    projection = projection_matrix(
        0.001, 1000, 2 * math.atan(width / (2 * fx)), 2 * math.atan(height / (2 * fy)), xyz.device
    )
    xy, z, radii, conics, hits, cov = project_gaussians(
        xyz,
        model.scales.exp(),
        1,
        F.normalize(model.quats),
        basis[:3],
        projection @ basis,
        fx,
        fy,
        cx,
        cy,
        height,
        width,
        ((width + 15) // 16, (height + 15) // 16, 1),
        clip_thresh=near_plane,
    )
    # Apply gsplat's conic and homogeneous-coordinate corrections only on the
    # map branch. The exact camera derivative consumes the original gradients.
    principal = xyz.new_tensor([cx - 0.5, cy - 0.5])
    xy, z, conics = _ProjectionGrad.apply(xy, z, conics, principal)
    if pose is not None:
        xy, z, conics = _JointProjection.apply(
            xy,
            z,
            conics,
            pose.rotation,
            pose.translation,
            xyz.detach(),
            cov.detach(),
            radii,
            basis[:3],
            (fx, fy, height, width),
        )
    model.xys, model.radii = xy, radii
    if xy.requires_grad:
        xy.retain_grad()
    # SH degree zero is independent of the viewing direction.
    rgb = (model.features_dc * 0.28209479177387814 + 0.5).clamp_min(0)
    features = torch.cat((rgb, z[:, None]), dim=1)
    image, _ = rasterize_map(
        xy, z, radii, conics, hits, features, model.opacities.sigmoid(), height, width
    )
    return image[..., :3], image[..., 3:4]
