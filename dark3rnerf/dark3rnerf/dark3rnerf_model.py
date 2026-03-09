"""
Dark3RNeRF Nerfacto Model file.
"""

from dataclasses import dataclass, field

from typing import Dict, Literal, Tuple, Type, List

import numpy as np
from torch import nn
import torch

from nerfstudio.cameras.rays import RayBundle, RaySamples
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.model_components.losses import (
    distortion_loss,
    interlevel_loss,
    orientation_loss,
    pred_normal_loss,
    scale_gradients_by_distance_squared,
    depth_loss,
    DepthLossType,
)
from nerfstudio.utils import colormaps

from dark3rnerf.dark3rnerf_field import Dark3RNeRFNerfactoField


class RelativeMSELoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, target, pred):
        weight = 1.0 / (pred.detach() + self.eps)
        loss = ((pred - target) * weight) ** 2
        return loss.mean()


class Dark3RNeRFMSELoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, target, pred):
        pred_clip = torch.clamp(pred, max=1.0)
        resid_sq_clip = (pred_clip - target) ** 2
        scaling_grad = 1.0 / (pred_clip.detach() + self.eps)
        loss = resid_sq_clip * scaling_grad**2
        return loss.mean()


class Dark3RNeRFL1Loss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, target, pred):
        pred_clip = torch.clamp(pred, max=1.0)
        resid_clip = torch.abs(pred_clip - target)
        scaling_grad = 1.0 / (pred_clip.detach() + self.eps)
        loss = resid_clip * scaling_grad
        return loss.mean()


@dataclass
class Dark3RNeRFNerfactoModelConfig(NerfactoModelConfig):
    """Dark3RNeRF Nerfacto Model Config"""

    _target: Type = field(default_factory=lambda: Dark3RNeRFNerfactoModel)

    out_activation_bias: float = -5.0
    """Activation bias for the output of the model."""
    out_activation_type: Literal["exp", "relu"] = "relu"
    """Activation function for the output of the model."""
    rgb_loss_type: Literal["l1", "l2"] = "l2"
    """Type of RGB loss to use. Can be either 'l1' or 'l2'."""
    hidden_dim_transient: int = 0
    """Dimension of hidden layers for transient network"""
    use_variance_loss: bool = False
    """Whether to use weight variance regularizer as described in C.2 in Dark3RNeRF paper"""
    variance_loss_mult: float = 1e-12
    """Weight for the variance loss"""
    variance_loss_start_step: int = 8000
    """Step to start the variance loss"""
    use_spn_density_loss: bool = False
    """Whether to use Single Photon Nerf density loss"""
    spn_density_loss_mult: float = 1e-5
    """Weight for the SPN density loss"""
    spn_density_loss_start_step: int = 8000
    """Step to start the SPN density loss"""
    ### Depth supervision parameters
    supervise_with_depth: bool = True
    """Whether to supervise NeRF with depth"""
    is_euclidean_depth: bool = False
    """Whether input depth maps are Euclidean distances (or z-distances)."""
    depth_sigma: float = 0.01
    """Uncertainty around depth values in meters (defaults to 1cm)."""
    should_decay_sigma: bool = False
    """Whether to exponentially decay sigma."""
    starting_depth_sigma: float = 0.2
    """Starting uncertainty around depth values in meters (defaults to 0.2m)."""
    sigma_decay_rate: float = 0.99985
    """Rate of exponential decay."""
    depth_loss_mult: float = 1e-3
    """Lambda of the depth loss."""
    depth_loss_gamma: float = 1.0
    """Gamma of the depth loss decay."""
    depth_loss_decay_step: int = 2000
    """Steps for each gamma decay."""
    depth_loss_mult_min: float = 2e-4
    """Minimum value of the depth loss multiplier."""
    depth_loss_type: DepthLossType = DepthLossType.DS_NERF
    """Depth loss type. Note that `PairPixelSampler` has to be used for `DepthLossType.SPARSENERF_RANKING`
    to work as expected."""
    depth_sparsity: float = 1.0
    """Sparsity of the depth map. Value determines how much of the depth map is used for supervision.
    1.0 means all pixels are used, 0.0 means no pixels are used."""
    use_interlevel_loss: bool = True
    """Whether to use interlevel loss"""
    use_distortion_loss: bool = True
    """Whether to use distortion loss"""
    camera_optimizer_start_step: int = 0
    """Step to start the camera optimizer"""
    normalize_raw: bool = False
    """Normalize raw images by black level subtraction and clipping """
    bit_depth: int = 14
    """Used if normalize_raw is True. Bit depth of the raw images. Default is 14 for most cameras."""
    black_level: int = 1024
    """Used if normalize_raw is True. Black level of the raw images. Default is 1024 for most cameras."""
    direction_encoding_levels: int = 4
    """Number of levels for the direction spherical harmonics encoding. Default is 4."""
    direction_encoding_regularization_final_iteration: int = -1
    """Num iterations to take to unmask all levels of the direction encoding."""
    stochastic_preconditioning_starting_alpha: float = 1e-3
    """Starting alpha for stochastic preconditioning. This is the scale of the noise added to the frustums."""
    stochastic_preconditioning_iterations: int = 30000
    """Number of iterations to run stochastic preconditioning. At the end of this, preconditioning is disabled."""


class Dark3RNeRFNerfactoModel(NerfactoModel):
    """Build on Nerfacto model

    Args:
        config: MipNerf configuration to instantiate model
    """

    config: Dark3RNeRFNerfactoModelConfig

    def populate_modules(self):
        """Populate modules"""
        super().populate_modules()

        if self.config.disable_scene_contraction:
            scene_contraction = None
        else:
            scene_contraction = SceneContraction(order=float("inf"))

        appearance_embedding_dim = (
            self.config.appearance_embed_dim
            if self.config.use_appearance_embedding
            else 0
        )

        self.field = Dark3RNeRFNerfactoField(
            aabb=self.scene_box.aabb,
            num_images=self.num_train_data,
            hidden_dim=self.config.hidden_dim,
            num_levels=self.config.num_levels,
            max_res=self.config.max_res,
            base_res=self.config.base_res,
            features_per_level=self.config.features_per_level,
            log2_hashmap_size=self.config.log2_hashmap_size,
            hidden_dim_color=self.config.hidden_dim_color,
            hidden_dim_transient=self.config.hidden_dim_transient,
            spatial_distortion=scene_contraction,
            use_pred_normals=self.config.predict_normals,
            use_average_appearance_embedding=self.config.use_average_appearance_embedding,
            appearance_embedding_dim=appearance_embedding_dim,
            average_init_density=self.config.average_init_density,
            implementation=self.config.implementation,
            out_activation_bias=self.config.out_activation_bias,
            out_activation_type=self.config.out_activation_type,
            direction_encoding_levels=self.config.direction_encoding_levels,
        )
        # frequency regularization
        if self.config.direction_encoding_regularization_final_iteration < 0:
            # self.field.direction_encoding.unmask_all_levels()
            self.direction_encoding_unmask_interval = None
        else:
            self.direction_encoding_unmask_interval = int(
                self.config.direction_encoding_regularization_final_iteration
                / (self.config.direction_encoding_levels - 1)
            )
            self.field.direction_encoding.unmask_level()

        if self.config.rgb_loss_type.lower() == "l1":
            self.rgb_loss = Dark3RNeRFL1Loss()
        elif self.config.rgb_loss_type.lower() == "l2":
            self.rgb_loss = Dark3RNeRFMSELoss()

        if self.config.should_decay_sigma:
            self.depth_sigma = torch.tensor([self.config.starting_depth_sigma])
        else:
            self.depth_sigma = torch.tensor([self.config.depth_sigma])

        self.step = 0
        if self.config.stochastic_preconditioning_iterations > 0:
            self.stochastic_preconditioning_gamma = (
                1e-16 / self.config.stochastic_preconditioning_starting_alpha
            ) ** (1.0 / self.config.stochastic_preconditioning_iterations)
            self.stochastic_preconditioning_alpha = (
                self.config.stochastic_preconditioning_starting_alpha
            )
        else:
            self.stochastic_preconditioning_alpha = 0.0

    def get_outputs(self, ray_bundle: RayBundle):
        # apply the camera optimizer pose tweaks
        if self.training:
            self.camera_optimizer.apply_to_raybundle(ray_bundle)
        ray_samples: RaySamples
        ray_samples, weights_list, ray_samples_list = self.proposal_sampler(
            ray_bundle, density_fns=self.density_fns
        )

        # Apply stochastic preconditioning only during training
        if (
            self.training
            and self.step < self.config.stochastic_preconditioning_iterations
        ):
            ray_samples.frustums.offsets = (
                self.stochastic_preconditioning_alpha
                * torch.normal(
                    torch.zeros_like(ray_samples.frustums.origins),
                    torch.ones_like(ray_samples.frustums.origins),
                )
            )
            self.stochastic_preconditioning_alpha *= (
                self.stochastic_preconditioning_gamma
            )
        else:
            ray_samples.frustums.offsets = None
            self.stochastic_preconditioning_alpha = 0.0

        field_outputs = self.field.forward(
            ray_samples, compute_normals=self.config.predict_normals
        )
        if self.config.use_gradient_scaling:
            field_outputs = scale_gradients_by_distance_squared(
                field_outputs, ray_samples
            )

        weights = ray_samples.get_weights(field_outputs[FieldHeadNames.DENSITY])
        weights_list.append(weights)
        ray_samples_list.append(ray_samples)

        rgb = self.renderer_rgb(rgb=field_outputs[FieldHeadNames.RGB], weights=weights)

        with torch.no_grad():
            depth = self.renderer_depth(weights=weights, ray_samples=ray_samples)
        expected_depth = self.renderer_expected_depth(
            weights=weights, ray_samples=ray_samples
        )
        accumulation = self.renderer_accumulation(weights=weights)

        outputs = {
            "rgb": rgb,
            "field_outputs_rgb": field_outputs[FieldHeadNames.RGB],
            "accumulation": accumulation,
            "depth": depth,
            "expected_depth": expected_depth,
        }

        if self.config.predict_normals:
            normals = self.renderer_normals(
                normals=field_outputs[FieldHeadNames.NORMALS], weights=weights
            )
            pred_normals = self.renderer_normals(
                field_outputs[FieldHeadNames.PRED_NORMALS], weights=weights
            )
            outputs["normals"] = self.normals_shader(normals)
            outputs["pred_normals"] = self.normals_shader(pred_normals)
        # These use a lot of GPU memory, so we avoid storing them for eval.
        if self.training:
            outputs["weights_list"] = weights_list
            outputs["ray_samples_list"] = ray_samples_list
            outputs["densities_list"] = [
                field_outputs[FieldHeadNames.DENSITY].squeeze(-1)
            ]

        if self.training and self.config.predict_normals:
            outputs["rendered_orientation_loss"] = orientation_loss(
                weights.detach(),
                field_outputs[FieldHeadNames.NORMALS],
                ray_bundle.directions,
            )

            outputs["rendered_pred_normal_loss"] = pred_normal_loss(
                weights.detach(),
                field_outputs[FieldHeadNames.NORMALS].detach(),
                field_outputs[FieldHeadNames.PRED_NORMALS],
            )

        for i in range(self.config.num_proposal_iterations):
            outputs[f"prop_depth_{i}"] = self.renderer_depth(
                weights=weights_list[i], ray_samples=ray_samples_list[i]
            )

        if ray_bundle.metadata is not None and "directions_norm" in ray_bundle.metadata:
            outputs["directions_norm"] = ray_bundle.metadata["directions_norm"]
            outputs["depth_z"] = outputs["depth"] / outputs["directions_norm"]
            outputs["expected_depth_z"] = (
                outputs["expected_depth"] / outputs["directions_norm"]
            )

        self.step += 1
        return outputs

    def get_metrics_dict(self, outputs, batch):
        metrics_dict = {}
        gt_rgb = batch["image"].to(self.device)  # RGB or RGBA image
        gt_rgb = self.renderer_rgb.blend_background(gt_rgb)  # Blend if RGBA
        predicted_rgb = outputs["rgb"]
        metrics_dict["psnr"] = self.psnr(predicted_rgb, gt_rgb)

        metrics_dict["predicted_rgb_mean"] = torch.mean(predicted_rgb)
        metrics_dict["predicted_rgb_median"] = torch.median(predicted_rgb)
        metrics_dict["predicted_rgb_min"] = torch.min(predicted_rgb)
        metrics_dict["predicted_rgb_max"] = torch.max(predicted_rgb)

        field_outputs_rgb = outputs["field_outputs_rgb"]
        metrics_dict["field_outputs_rgb_mean"] = torch.mean(field_outputs_rgb)
        metrics_dict["field_outputs_rgb_median"] = torch.median(field_outputs_rgb)
        metrics_dict["field_outputs_rgb_min"] = torch.min(field_outputs_rgb)
        metrics_dict["field_outputs_rgb_max"] = torch.max(field_outputs_rgb)

        metrics_dict["stochastic_preconditioning_alpha"] = (
            self.stochastic_preconditioning_alpha
        )

        if self.training:
            metrics_dict["distortion"] = distortion_loss(
                outputs["weights_list"], outputs["ray_samples_list"]
            )

            if self.config.supervise_with_depth:
                assert self.config.depth_loss_type in (
                    DepthLossType.DS_NERF,
                    DepthLossType.URF,
                )
                metrics_dict["depth_loss"] = 0.0
                sigma = self._get_sigma().to(self.device)
                termination_depth = batch["depth_image"].to(self.device)
                # neg_conf_mask = batch["depth_conf"].to(self.device) < self.config.depth_conf_threshold
                # termination_depth[neg_conf_mask] = 0.0
                sparsity_mask = (
                    torch.rand_like(termination_depth) > self.config.depth_sparsity
                )
                termination_depth[sparsity_mask] = 0.0
                for i in range(len(outputs["weights_list"])):
                    metrics_dict["depth_loss"] += depth_loss(
                        weights=outputs["weights_list"][i],
                        ray_samples=outputs["ray_samples_list"][i],
                        termination_depth=termination_depth,
                        predicted_depth=outputs["expected_depth"],
                        sigma=sigma,
                        directions_norm=outputs["directions_norm"],
                        is_euclidean=self.config.is_euclidean_depth,
                        depth_loss_type=self.config.depth_loss_type,
                    ) / len(outputs["weights_list"])

        self.camera_optimizer.get_metrics_dict(metrics_dict)

        return metrics_dict

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = {}
        image = batch["image"].to(self.device)
        pred_rgb, gt_rgb = self.renderer_rgb.blend_background_for_loss_computation(
            pred_image=outputs["rgb"],
            pred_accumulation=outputs["accumulation"],
            gt_image=image,
        )
        if self.config.normalize_raw:
            black_level = self.config.black_level / (2**self.config.bit_depth - 1)
            print(f"black_level: {black_level} for normalizing raw | remove this later")
            gt_rgb = torch.clamp(gt_rgb, min=black_level, max=1.0)

        loss_dict["rgb_loss"] = self.rgb_loss(gt_rgb, pred_rgb)

        if self.training:
            if self.config.use_interlevel_loss:
                loss_dict["interlevel_loss"] = (
                    self.config.interlevel_loss_mult
                    * interlevel_loss(
                        outputs["weights_list"], outputs["ray_samples_list"]
                    )
                )
            if self.config.use_distortion_loss:
                assert metrics_dict is not None and "distortion" in metrics_dict
                loss_dict["distortion_loss"] = (
                    self.config.distortion_loss_mult * metrics_dict["distortion"]
                )
            if self.config.predict_normals:
                # orientation loss for computed normals
                loss_dict["orientation_loss"] = (
                    self.config.orientation_loss_mult
                    * torch.mean(outputs["rendered_orientation_loss"])
                )

                # ground truth supervision for normals
                loss_dict["pred_normal_loss"] = (
                    self.config.pred_normal_loss_mult
                    * torch.mean(outputs["rendered_pred_normal_loss"])
                )
            # Add loss from camera optimizer
            if self.step > self.config.camera_optimizer_start_step:
                self.camera_optimizer.get_loss_dict(loss_dict)
            if (
                self.config.use_variance_loss
                and self.step > self.config.variance_loss_start_step
            ):
                weights = outputs["weights_list"][-1]
                frustums = outputs["ray_samples_list"][-1].frustums
                depths = 0.5 * (frustums.starts + frustums.ends)
                variance_loss = self.get_dark3rnerf_weight_variance_loss(weights, depths)
                loss_dict["variance_loss"] = (
                    self.config.variance_loss_mult * variance_loss
                )

            if (
                self.config.use_spn_density_loss
                and self.step > self.config.spn_density_loss_start_step
            ):
                sigma = outputs["densities_list"][-1]  # [B, N]
                spn_l = self.get_spn_density_loss(sigma)
                loss_dict["spn_density_loss"] = (
                    self.config.spn_density_loss_mult * spn_l
                )

            if self.config.supervise_with_depth:
                loss_dict["depth_loss"] = (
                    self.config.depth_loss_mult * metrics_dict["depth_loss"]
                )
                if self.step % self.config.depth_loss_decay_step == 0:
                    self.config.depth_loss_mult *= self.config.depth_loss_gamma
                    self.config.depth_loss_mult = max(
                        self.config.depth_loss_mult, self.config.depth_loss_mult_min
                    )

            if (
                self.direction_encoding_unmask_interval
                and self.step > 0
                and self.step % self.direction_encoding_unmask_interval == 0
            ):
                if (
                    self.field.direction_encoding.curr_level
                    < self.config.direction_encoding_levels
                ):
                    self.field.direction_encoding.unmask_level()
                    print(
                        f"Unmasked level {self.field.direction_encoding.curr_level} of direction encoding"
                    )
        return loss_dict

    def get_dark3rnerf_weight_variance_loss(self, weights, depths):
        """
        WARNING: HAVE NOT VERIFIED THIS IS CORRECT
        weights:   Tensor of shape [B, N] – the final level weights per ray
        depths:    Tensor of shape [B, N] – the corresponding sample depths
        returns:   scalar variance loss averaged over the batch
        """
        print(f"WARNING: variance loss not verified to be correct.")
        w_norm = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
        t_mean = (w_norm * depths).sum(dim=1, keepdim=True)
        var = (w_norm * (depths - t_mean) ** 2).sum(dim=1)

        return var.mean()

    def get_spn_density_loss(self, densities):
        """
        densities: [B, N]  — the raw-density σ at each sample along each ray
        returns:       scalar SPN loss averaged across rays & samples
        """
        # compute per‐sample penalty log(1 + σ^2 / c)
        # choose the same c as in SNeRG (c=0.5)
        penalty = torch.log1p(densities.pow(2) / 0.5)  # [B, N]

        # average over all rays & samples
        return penalty.mean()

    def get_image_metrics_and_images(
        self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        """Appends ground truth depth to the depth image."""
        metrics, images = super().get_image_metrics_and_images(outputs, batch)
        if self.config.supervise_with_depth:
            ground_truth_depth = batch["depth_image"].to(self.device)
            if not self.config.is_euclidean_depth:
                ground_truth_depth = ground_truth_depth * outputs["directions_norm"]
            ground_truth_depth_colormap = colormaps.apply_depth_colormap(
                ground_truth_depth
            )
            predicted_depth_colormap = colormaps.apply_depth_colormap(
                outputs["depth"],
                accumulation=outputs["accumulation"],
                near_plane=float(torch.min(ground_truth_depth).cpu()),
                far_plane=float(torch.max(ground_truth_depth).cpu()),
            )
            images["depth"] = torch.cat(
                [ground_truth_depth_colormap, predicted_depth_colormap], dim=1
            )
            depth_mask = ground_truth_depth > 0
            metrics["depth_mse"] = float(
                torch.nn.functional.mse_loss(
                    outputs["depth"][depth_mask], ground_truth_depth[depth_mask]
                ).cpu()
            )

        return metrics, images

    def _get_sigma(self):
        if not self.config.should_decay_sigma:
            return self.depth_sigma

        self.depth_sigma = torch.maximum(
            self.config.sigma_decay_rate * self.depth_sigma,
            torch.tensor([self.config.depth_sigma]),
        )
        return self.depth_sigma

    def get_param_groups(self) -> Dict[str, List[nn.Parameter]]:
        param_groups = {}
        param_groups["proposal_networks"] = list(self.proposal_networks.parameters())
        param_groups["fields"] = list(self.field.parameters())
        self.camera_optimizer.get_param_groups(param_groups=param_groups)
        return param_groups
