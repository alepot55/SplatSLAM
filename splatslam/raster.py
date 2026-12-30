"""Renders Gaussians: `gsplat` on an NVIDIA GPU, a small dense version in plain PyTorch elsewhere.

The dense one costs one operation for each Gaussian and pixel. It is there for the tests and for small images.
"""

from dataclasses import dataclass

import torch


@dataclass
class Render:
    rgb: torch.Tensor  # (h, w, 3)
    depth: torch.Tensor  # (h, w), mean distance along the axis of the camera
    alpha: torch.Tensor  # (h, w)
    info: dict  # what the densification of gsplat reads


def render(means, quats, scales, opacities, colors, Tcw, K, width, height, sh_degree=None):
    """`quats` are w x y z, `scales` and `opacities` are the real ones, not their logarithms."""
    if means.is_cuda:
        from gsplat import rasterization

        out, alpha, info = rasterization(
            means, quats, scales, opacities, colors, Tcw[None], K[None], width, height,
            sh_degree=sh_degree, render_mode="RGB+ED", packed=False, near_plane=0.05,
        )  # fmt: skip
        return Render(out[0, ..., :3], out[0, ..., 3], alpha[0, ..., 0], info)
    if sh_degree is not None:
        colors = colors[:, 0] * 0.28209479177387814 + 0.5  # the part that does not depend on the viewpoint
    return dense(means, quats, scales, opacities, colors, Tcw, K, width, height)


def rotations(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1,
    ).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


def dense(means, quats, scales, opacities, colors, Tcw, K, width, height):
    R, t = Tcw[:3, :3], Tcw[:3, 3]
    P = means @ R.T + t
    keep = (P[:, 2] > 0.05).nonzero()[:, 0]
    keep = keep[P[keep, 2].argsort()]
    P, z = P[keep], P[keep, 2]
    M = R @ rotations(quats[keep]) * scales[keep, None, :]
    fx, fy = K[0, 0], K[1, 1]
    zero = torch.zeros_like(z)
    J = torch.stack([fx / z, zero, -fx * P[:, 0] / z**2, zero, fy / z, -fy * P[:, 1] / z**2], -1).reshape(-1, 2, 3)
    S = J @ M
    S = S @ S.transpose(1, 2) + 0.3 * torch.eye(2, device=z.device, dtype=z.dtype)
    uv = torch.stack([fx * P[:, 0] / z + K[0, 2], fy * P[:, 1] / z + K[1, 2]], -1)
    v, u = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
    d = torch.stack([u, v], -1).reshape(-1, 2).to(means)[None] - uv[:, None]
    a = opacities[keep, None] * torch.exp(-0.5 * ((d @ torch.linalg.inv(S)) * d).sum(-1))
    through = torch.cumprod(torch.cat([torch.ones_like(a[:1]), 1 - a]), 0)
    w = a * through[:-1]
    alpha = 1 - through[-1]
    depth = (w * z[:, None]).sum(0) / alpha.clamp(min=1e-6)
    return Render((w.T @ colors[keep]).reshape(height, width, 3), depth.reshape(height, width), alpha.reshape(height, width), {})
