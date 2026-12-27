"""Full-resolution RGB-D pose objective following MonoGS's TUM settings."""

from functools import lru_cache

import torch
import torch.nn.functional as F


def apply_exposure(rgb, exposure):
    """Apply per-view log gain and bias to a render, without clipping RGB."""
    if exposure is None:
        return rgb
    log_gain, bias = torch.as_tensor(exposure, dtype=rgb.dtype, device=rgb.device).unbind()
    return log_gain.exp() * rgb + bias


@lru_cache(maxsize=4)
def _scharr(device):
    kernel = torch.tensor(
        [[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32, device=device
    )
    return torch.stack((kernel, kernel.T))[:, None] / 32


def _photo_mask(rgb):
    gray = rgb.mean(dim=-1)[None, None]
    padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    dx, dy = F.conv2d(padded, _scharr(rgb.device))[0].unbind(0)
    # Exclude edges caused by a black image boundary before taking the median.
    valid = F.max_pool2d((padded <= 0.01).float(), 3, stride=1)[0, 0] == 0
    magnitude = (dx.square() + dy.square()).sqrt() * valid
    return (rgb.sum(dim=-1) > 0.01) & (magnitude > 1.1 * magnitude.median())


class TrackingLoss:
    """Cache observation masks once per frame. Rendered RGB and axial Z are raw sums."""

    @torch.no_grad()
    def __init__(self, batch):
        self.rgb = batch["image"].float() / 255
        self.photo_mask = _photo_mask(self.rgb)
        depth = batch["depth_image"][..., 0]
        self.valid_depth = torch.isfinite(depth) & (depth > 0.01)
        self.depth = torch.where(self.valid_depth, depth, 0)

    def __call__(self, rgb, z, alpha, exposure=None):
        # MonoGS ignores grad_out_opacity. Keep the opacity weight fixed while
        # differentiating through the composited color and depth channels.
        rgb = apply_exposure(rgb, exposure)
        photo = (rgb - self.rgb).abs().mean(dim=-1) * self.photo_mask * alpha.detach()
        covered = self.valid_depth & (alpha > 0.95)
        geometry = (z - self.depth).abs() * covered
        # Both means use the entire image, independently of mask cardinality.
        return 0.9 * photo.mean() + 0.1 * geometry.mean(), covered.float().mean()
