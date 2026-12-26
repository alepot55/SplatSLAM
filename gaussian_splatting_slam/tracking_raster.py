"""Fused RGB and metric-depth compositing for a frozen Gaussian map."""

import torch
from gsplat.utils import compute_cumulative_intersects, map_gaussian_to_intersects


class _TrackingRaster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xy, sort_depth, radii, conics, hits, features, opacity, height, width):
        import _splatslam_rgbd as cuda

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
            image, transmittance, last = cuda.forward(
                height, width, ids, bins, xy, conics, features, opacity
            )
            ctx.save_for_backward(ids, bins, xy, conics, features, opacity, transmittance, last)
            return image, 1 - transmittance
        ctx.save_for_backward(xy, conics, features)
        return xy.new_zeros(height, width, 4), xy.new_zeros(height, width)

    @staticmethod
    def backward(ctx, grad_image, grad_alpha):
        import _splatslam_rgbd as cuda

        tensors = ctx.saved_tensors
        if len(tensors) == 3:
            grad_xy, grad_conics, grad_features = map(torch.zeros_like, tensors)
        else:
            grad_xy, grad_conics, grad_features = cuda.backward(*tensors, grad_image, grad_alpha)
        return grad_xy, None, None, grad_conics, None, grad_features, None, None, None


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
    )
