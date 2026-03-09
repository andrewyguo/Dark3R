"""
Nerfstudio Template Config

Define your custom method here that registers with Nerfstudio CLI.
"""

from __future__ import annotations

from dark3rnerf.dark3rnerf_model import Dark3RNeRFNerfactoModelConfig
from dark3rnerf.dark3rnerf_datamanager import Dark3RNeRFDataManagerConfig
from dark3rnerf.dark3rnerf_dataparser import Dark3RNeRFDataParserConfig

from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig

dark3rnerf_nerfacto_method = MethodSpecification(
    TrainerConfig(
        method_name="dark3rnerf-nerfacto",
        steps_per_eval_batch=500,
        steps_per_save=2000,
        max_num_iterations=90000,
        mixed_precision=True,
        pipeline=VanillaPipelineConfig(
            datamanager=Dark3RNeRFDataManagerConfig(
                dataparser=Dark3RNeRFDataParserConfig(),
                train_num_rays_per_batch=4096,
                eval_num_rays_per_batch=4096,
            ),
            model=Dark3RNeRFNerfactoModelConfig(
                eval_num_rays_per_chunk=1 << 15,
                average_init_density=0.01,
                proposal_initial_sampler="uniform",
                camera_optimizer=CameraOptimizerConfig(
                    mode="off",
                ),
            ),
        ),
        optimizers={
            "proposal_networks": {
                "optimizer": AdamOptimizerConfig(lr=5e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=0.0001, max_steps=200000
                ),
            },
            "fields": {
                "optimizer": AdamOptimizerConfig(lr=5e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=0.0001, max_steps=200000
                ),
            },
            "camera_opt": {
                "optimizer": AdamOptimizerConfig(lr=1e-3, eps=1e-15),
                "scheduler": ExponentialDecaySchedulerConfig(
                    lr_final=1e-4, max_steps=5000
                ),
            },
        },
        viewer=ViewerConfig(num_rays_per_chunk=1 << 15, quit_on_train_completion=True),
        vis="viewer+tensorboard",
    ),
    description="Dark3RNeRF implemented with Nerfacto backbone.",
)
