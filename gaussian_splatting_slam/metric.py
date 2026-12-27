"""Metric, fixed-pose RGB-D extension for SplatSLAM with Nerfstudio 1.0.1."""

import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from gsplat.project_gaussians import project_gaussians
from gsplat.rasterize import rasterize_gaussians
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.models.splatfacto import projection_matrix

from .config import Method
from .model import MyModel, MyModelConfig


class MetricDataset(InputDataset):
    """Require registered z-depth. Never fall back to inferred pseudo-depth."""

    def __init__(self, dataparser_outputs, scale_factor=1.0):
        depths = dataparser_outputs.metadata.get("depth_filenames")
        if depths is None or len(depths) != len(dataparser_outputs.image_filenames):
            raise ValueError("Metric SplatSLAM requires depth_file_path for every view")
        if dataparser_outputs.metadata["depth_unit_scale_factor"] != 1.0:
            raise ValueError("Depth arrays must already be in metres")
        if dataparser_outputs.dataparser_scale != 1.0 or scale_factor != 1.0:
            raise ValueError("Expected unscaled metric poses and full-resolution images")
        distortion = dataparser_outputs.cameras.distortion_params
        if distortion is not None and torch.any(distortion != 0):
            raise ValueError("Rectify RGB and depth together before training")
        super().__init__(dataparser_outputs, scale_factor)

    def get_metadata(self, data):
        path = self.metadata["depth_filenames"][data["image_idx"]]
        depth = np.load(path, allow_pickle=False)
        if depth.shape != data["image"].shape[:2] or depth.dtype != np.float32:
            raise ValueError(f"Expected registered H x W float32 depth in metres at {path}")
        return {"depth_image": torch.from_numpy(depth)[..., None]}


class MetricDataManager(FullImageDatamanager[MetricDataset]):
    """Keep Nerfstudio's image index, depth map and camera together during sampling."""


def render_depth(camera, means, scales, quats, opacity, *, screen_gradients=None):
    """Render expected camera-axis depth in metres using gsplat 0.1.3.

    Splatfacto keeps its projection intermediates local and only renders depth
    in eval mode. Use a separate training pass so RGB refinement retains its
    own screen-space gradients and the original training callbacks.
    """
    h, w = int(camera.height.item()), int(camera.width.item())
    if means.numel() == 0:
        empty = means.new_zeros(h, w, 1)
        return empty, empty
    fx, fy = camera.fx.item(), camera.fy.item()
    c2w = camera.camera_to_worlds[0]
    rotation = (c2w[:, :3] * means.new_tensor([1, -1, -1])).T
    view = torch.eye(4, device=means.device, dtype=means.dtype)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ c2w[:, 3]
    projection = projection_matrix(
        0.001, 1000, 2 * math.atan(w / (2 * fx)), 2 * math.atan(h / (2 * fy)), means.device
    )
    xy, z, radii, conics, hits, _ = project_gaussians(
        means,
        scales,
        1,
        quats,
        view[:3],
        projection @ view,
        fx,
        fy,
        camera.cx.item(),
        camera.cy.item(),
        h,
        w,
        ((w + 15) // 16, (h + 15) // 16, 1),
    )
    if screen_gradients is not None and xy.requires_grad:
        xy.retain_grad()
        screen_gradients["depth_xy"] = xy
    if not hits.any():
        # gsplat 0.1.3 otherwise reports unit alpha for zero intersections.
        empty = means.new_zeros(h, w, 1)
        return empty, empty
    # The sorting key has no rasterization gradient. Passing z as color
    # makes the depth numerator differentiable with respect to Gaussian means.
    weighted, alpha = rasterize_gaussians(
        xy,
        z,
        radii,
        conics,
        hits,
        z[:, None].repeat(1, 3),
        opacity,
        h,
        w,
        background=means.new_zeros(3),
        return_alpha=True,
    )
    alpha = alpha[..., None]
    return weighted[..., :1] / alpha.clamp_min(1e-6), alpha


def depth_loss(prediction, target, alpha):
    """Mean absolute error on observed, sufficiently covered pixels."""
    if prediction.shape != target.shape or alpha.shape != target.shape:
        raise ValueError("Expected matching H x W x 1 depth and accumulation tensors")
    valid = torch.isfinite(target) & (target > 0) & (alpha >= 0.1)
    if not valid.any():
        raise ValueError("No valid depth supervision in this view")
    residual = torch.where(valid, prediction - target, 0.0)
    return residual.abs().sum() / valid.sum()


@dataclass
class MetricModelConfig(MyModelConfig):
    depth_loss_weight: float = 0.2


class MetricModel(MyModel):
    collect_screen_gradients = False

    def get_outputs(self, camera):
        outputs = super().get_outputs(camera)
        if self.training:
            if self._get_downscale_factor() != 1:
                raise ValueError("Depth supervision requires full-resolution rendering")
            outputs["depth"], outputs["depth_alpha"] = render_depth(
                camera,
                self.means,
                self.scales.exp(),
                torch.nn.functional.normalize(self.quats),
                self.opacities.sigmoid(),
                screen_gradients=outputs if self.collect_screen_gradients else None,
            )
        return outputs

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        losses = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            if (
                not math.isfinite(self.config.depth_loss_weight)
                or self.config.depth_loss_weight <= 0
            ):
                raise ValueError("RGB-D supervision requires a positive depth loss weight")
            target = batch["depth_image"].to(outputs["depth"])
            error = depth_loss(outputs["depth"], target, outputs["depth_alpha"])
            losses["depth_loss"] = self.config.depth_loss_weight * error
        return losses


def metric_method():
    spec = deepcopy(Method)
    spec.description = "Fixed-pose RGB-D mapping with aligned metric depth."
    spec.config.method_name = "gaussian_splatting_slam_rgbd"
    pipeline = spec.config.pipeline
    pipeline.model = MetricModelConfig(**vars(pipeline.model))
    pipeline.model._target = MetricModel
    pipeline.datamanager._target = MetricDataManager
    parser = pipeline.datamanager.dataparser
    parser.orientation_method = parser.center_method = "none"
    parser.auto_scale_poses = False
    parser.downscale_factor = 1
    parser.depth_unit_scale_factor = 1.0
    return spec


MetricMethod = metric_method()
