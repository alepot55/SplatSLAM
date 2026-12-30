"""Fused RGB and metric-depth compositing for camera tracking and joint mapping."""

import math
from functools import lru_cache

import torch
from gsplat.utils import compute_cumulative_intersects, map_gaussian_to_intersects


def pinhole(view):
    """Return fx, fy, cx, cy, height and width, read from the device once per view."""
    values = view.__dict__.get("_pinhole")
    if values is None:
        fields = torch.stack([x.double().view(()) for x in (view.fx, view.fy, view.cx, view.cy)])
        size = torch.stack([x.view(()) for x in (view.height, view.width)])
        values = view.__dict__["_pinhole"] = (*fields.tolist(), *map(int, size.tolist()))
    return values


@lru_cache(maxsize=16)
def constants(values, device):
    """Keep small constant tensors on the device instead of sending them for every view."""
    return torch.tensor(values, dtype=torch.float32, device=device)


@lru_cache(maxsize=16)
def projection(fx, fy, height, width, device):
    from nerfstudio.models.splatfacto import projection_matrix

    fov = 2 * math.atan(width / (2 * fx)), 2 * math.atan(height / (2 * fy))
    return projection_matrix(0.001, 1000, *fov, device)


def _bins(xy, sort_depth, radii, hits, height, width):
    nx, ny = (width + 15) // 16, (height + 15) // 16
    count, offsets = compute_cumulative_intersects(hits) if len(hits) else (0, None)
    if count:
        keys, ids = map_gaussian_to_intersects(
            len(xy), count, xy, sort_depth, radii, offsets, (nx, ny, 1)
        )
        keys, permutation = torch.sort(keys.view(-1), stable=True)
        ids = ids.view(-1).gather(0, permutation)
        # Index ALL image tiles, including empty tiles and a singleton at
        # the end. The high 32 bits of each key contain the tile index.
        edges = torch.arange(nx * ny + 1, device=xy.device, dtype=torch.int64) << 32
        bounds = torch.searchsorted(keys, edges, out_int32=True)
        bins = torch.stack((bounds[:-1], bounds[1:]), dim=1)
        return ids, bins
    return None, None


def _project_tiles(model, camera, near_plane):
    from gsplat.project_gaussians import project_gaussians

    xyz = model.means
    c2w = camera.camera_to_worlds[0]
    fx, fy, cx, cy, h, w = pinhole(camera)
    view = torch.eye(4, device=xyz.device)
    view[:3, :3] = (c2w[:, :3] * constants((1, -1, -1), xyz.device)).T
    view[:3, 3] = -view[:3, :3] @ c2w[:, 3]
    xy, z, radii, conics, hits, _ = project_gaussians(
        xyz,
        model.scales.exp(),
        1,
        torch.nn.functional.normalize(model.quats),
        view[:3],
        projection(fx, fy, h, w, xyz.device) @ view,
        fx,
        fy,
        cx,
        cy,
        h,
        w,
        ((w + 15) // 16, (h + 15) // 16, 1),
        clip_thresh=near_plane,
    )
    ids, bins = _bins(xy, z, radii, hits, h, w)
    return h, w, ids, bins, xy, z, conics


@torch.no_grad()
def raster_features(model, camera, near_plane, depth, grid):
    """Sum patch features and their depth-consistent alpha*T mass per Gaussian."""
    import _splatslam_rgbd as cuda

    xyz = model.means
    if len(xyz):
        h, w, ids, bins, xy, z, conics = _project_tiles(model, camera, near_plane)
        if ids is not None:
            sums, weights = cuda.features(
                h, w, ids, bins, xy, z, conics, model.opacities.sigmoid(), depth, grid
            )
            return sums, weights
    return xyz.new_zeros(len(xyz), 64), xyz.new_zeros(len(xyz))


@torch.no_grad()
def raster_visibility(model, camera, near_plane):
    """Boolean contribution per splat before the pixel becomes half opaque."""
    import _splatslam_rgbd as cuda

    xyz = model.means
    h, w, ids, bins, xy, _, conics = _project_tiles(model, camera, near_plane)
    if ids is None:
        return xyz.new_zeros(len(xyz), dtype=torch.bool)
    return cuda.visibility(
        h, w, ids, bins, xy, conics, xyz.new_zeros(len(xyz), 4), model.opacities.sigmoid()
    ).bool()


class _TrackingRaster(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, xy, sort_depth, radii, conics, hits, features, opacity, height, width, mapping
    ):
        ctx.mapping = mapping
        import _splatslam_rgbd as cuda

        ids, bins = _bins(xy, sort_depth, radii, hits, height, width)
        if ids is not None:
            image, transmittance, last = cuda.forward(
                height, width, ids, bins, xy, conics, features, opacity
            )
            ctx.save_for_backward(ids, bins, xy, conics, features, opacity, transmittance, last)
            return image, 1 - transmittance
        ctx.save_for_backward(xy, conics, features, opacity)
        return xy.new_zeros(height, width, 4), xy.new_zeros(height, width)

    @staticmethod
    def backward(ctx, grad_image, grad_alpha):
        import _splatslam_rgbd as cuda

        tensors = ctx.saved_tensors
        grad_opacity = None
        if len(tensors) == 4:
            grad_xy, grad_conics, grad_features, grad_opacity = map(torch.zeros_like, tensors)
        elif ctx.mapping:
            grad_xy, grad_conics, grad_features, grad_opacity = cuda.mapping_backward(
                *tensors, grad_image, grad_alpha
            )
        else:
            grad_xy, grad_conics, grad_features = cuda.backward(*tensors, grad_image, grad_alpha)
        return grad_xy, None, None, grad_conics, None, grad_features, grad_opacity, None, None, None


def rasterize(xy, sort_depth, radii, conics, hits, features, opacity, height, width):
    """Only the fourth feature (axial Z) is trainable. RGB and opacity are frozen."""
    return _TrackingRaster.apply(
        xy.contiguous(),
        sort_depth.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        hits.contiguous(),
        features.contiguous(),
        opacity.contiguous(),
        height,
        width,
        False,
    )


def rasterize_map(xy, sort_depth, radii, conics, hits, features, opacity, height, width):
    """Use full feature and opacity gradients in the joint RGB-D mapper."""
    return _TrackingRaster.apply(
        xy.contiguous(),
        sort_depth.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        hits.contiguous(),
        features.contiguous(),
        opacity.contiguous(),
        height,
        width,
        True,
    )
