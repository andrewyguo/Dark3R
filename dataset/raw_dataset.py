#!/usr/bin/env python3
import numpy as np
from torch.utils.data import Dataset

import os
from skimage import io
import glob
import json
import random

from dataset.dataset_utils import (
    convert_and_normalize,
    return_tensor,
)
from dataset.dataset_utils import visualize_noisy_images


class RawDataset(Dataset):
    def __init__(
        self,
        root_path,
        min_pair_distance=1,
        max_pair_distance=7,
        scaling_constant_range=(21.0, 23.0),
        noise_alphas=[5.96, 3.13, 6.81],
        noise_betas=[-3669, -1991, -4189],
        ds_factor=16,
        use_clean_jpg=False,
        precomputed_pairs=None,
        vis_every=None,
        save_dir=None,
        max_size=None,
        subsample=None,
    ):
        self.root_path = root_path

        self.clean_jpg_naming = "clean_jpg"
        self.clean_npy_naming = "clean_npy"
        self.clean_jpg_dir = os.path.join(self.root_path, self.clean_jpg_naming)
        self.clean_npy_dir = os.path.join(self.root_path, self.clean_npy_naming)
        self.use_clean_jpg = use_clean_jpg
        self.precomputed_pairs = precomputed_pairs

        self.ds_factor = ds_factor
        self.min_pair_distance = min_pair_distance
        self.max_pair_distance = max_pair_distance
        self.max_size = max_size
        self.subsample = subsample

        self.scaling_constant_range = scaling_constant_range

        self._setup_scenes()

        self.save_dir = save_dir
        if vis_every is None:
            self.vis_every = len(self.clean_npy_paths) // 5
        else:
            self.vis_every = vis_every
        # Noise calibration parameters
        self.B_m1 = np.array([512, 512, 512]).reshape(
            1, 1, 3
        )  # Black level for capture 1
        self.B_m2 = np.array([1024, 1024, 1024]).reshape(
            1, 1, 3
        )  # Black level for capture 2
        self.alphas = np.array(noise_alphas).reshape(1, 1, 3)  # Per-channel slopes
        self.betas = np.array(noise_betas).reshape(1, 1, 3)  # Per-channel intercepts

        self.raw_bit_depth = 14
        self.srgb_bit_depth = 8
        self.count = 0
        self.actual_noisy_paths = sorted(
            glob.glob(
                "/scratch/thirty3/ykguo/processed_5170_0325_20mm/iso102400_s1_00080_npy/downsampled_016/images_undistorted/*.npy"
            )
        )

    def _setup_scenes(self):
        scenes = sorted(os.listdir(self.clean_npy_dir))

        self.scene_scaling_info = {}
        self.scene_precomputed_pairs = {}
        images_folder_name = "images_undistorted"
        for scene in scenes:
            metadata_path = os.path.join(
                self.clean_npy_dir,
                scene,
                f"downsampled_{str(self.ds_factor).zfill(3)}",
                "scene_metadata.json",
            )
            images_path = os.path.join(
                self.clean_npy_dir,
                scene,
                f"downsampled_{str(self.ds_factor).zfill(3)}",
                images_folder_name,
            )

            with open(metadata_path, "r") as f:
                metadata = json.load(f)
                scaling_constant = np.random.uniform(
                    self.scaling_constant_range[0], self.scaling_constant_range[1]
                )
                scaling_factor = self._get_scaling_factor(
                    metadata["overall_mean"], scaling_constant, scene_black_level=512
                )
                self.scene_scaling_info[images_path] = {
                    "scaling_factor": scaling_factor,
                    "scaling_constant": scaling_constant,
                }

            if self.precomputed_pairs is not None:
                pairs_path = os.path.join(
                    self.clean_npy_dir,
                    scene,
                    f"downsampled_{str(self.ds_factor).zfill(3)}",
                    self.precomputed_pairs,
                )
                pairs = json.load(open(pairs_path, "r"))
                self.scene_precomputed_pairs[images_path] = pairs

        # save image paths in single list
        self.clean_npy_paths = []
        for scene in scenes:
            npy_dir = os.path.join(
                self.clean_npy_dir,
                scene,
                f"downsampled_{str(self.ds_factor).zfill(3)}",
                images_folder_name,
            )
            self.clean_npy_paths += sorted(glob.glob(f"{npy_dir}/*.npy"))
        if self.subsample is not None:
            self.clean_npy_paths = self.clean_npy_paths[:: self.subsample]
        elif self.max_size is not None:
            self.clean_npy_paths = random.sample(self.clean_npy_paths, self.max_size)

    def _get_scaling_factor(
        self, scene_global_mean, scene_scaling_constant, scene_black_level=512
    ):
        scaling_factor = (
            scene_global_mean - scene_black_level
        ) / scene_scaling_constant

        return scaling_factor

    def __len__(self):
        return len(self.clean_npy_paths)

    def get_image_scene_idx(self, img_path):
        image_idx = int(os.path.basename(img_path).split(".")[0])

        return image_idx

    def get_new_image_path_given_offset(self, img_path, offset):
        scene_idx = self.get_image_scene_idx(img_path)
        new_scene_idx_1 = scene_idx + offset
        new_scene_idx_2 = scene_idx - offset

        image_path_1 = img_path.replace(
            f"{str(scene_idx).zfill(6)}.", f"{str(new_scene_idx_1).zfill(6)}."
        )
        image_path_2 = img_path.replace(
            f"{str(scene_idx).zfill(6)}.", f"{str(new_scene_idx_2).zfill(6)}."
        )

        if os.path.isfile(image_path_1):
            return image_path_1
        elif os.path.isfile(image_path_2):
            return image_path_2
        else:
            raise FileNotFoundError(
                f"Could not find image at {image_path_1} or {image_path_2}. \nTried to pair {img_path}."
            )

    def _simulate_noise_raw(self, M1, scaling_factor):
        C = M1 - self.B_m1

        image_clean = C / scaling_factor + self.B_m2
        noise_variance = np.maximum(self.alphas * image_clean + self.betas, 0)
        noise_std = np.sqrt(noise_variance)

        noise = np.random.normal(0, 1, size=image_clean.shape) * noise_std

        M2 = image_clean + noise

        max_val = 2**self.raw_bit_depth - 1
        M2 = np.clip(M2, 0, max_val)
        M2 = np.round(M2).astype(np.uint16)

        return M2

    def __getitem__(self, idx):
        clean_npy_path = self.clean_npy_paths[idx]

        if self.precomputed_pairs is not None:
            scene_idx = str(self.get_image_scene_idx(clean_npy_path))
            pair_idx = random.choice(
                self.scene_precomputed_pairs[os.path.dirname(clean_npy_path)][scene_idx]
            )
            clean_npair_path = clean_npy_path.replace(
                f"{str(scene_idx).zfill(6)}.npy", f"{str(pair_idx).zfill(6)}.npy"
            )
        else:
            if self.min_pair_distance < self.max_pair_distance:
                offset = np.random.randint(
                    self.min_pair_distance, self.max_pair_distance
                )
            else:
                offset = self.min_pair_distance
            offset *= np.random.choice([-1, 1])  # randomly choose direction

            clean_npair_path = self.get_new_image_path_given_offset(
                clean_npy_path, offset
            )

        clean_npy_image = np.load(clean_npy_path)
        clean_npair_image = np.load(clean_npair_path)

        scaling_constant = self.scene_scaling_info[os.path.dirname(clean_npy_path)][
            "scaling_constant"
        ]
        scaling_factor = self.scene_scaling_info[os.path.dirname(clean_npy_path)][
            "scaling_factor"
        ]
        noisy_npy_image = self._simulate_noise_raw(clean_npy_image, scaling_factor)
        noisy_npair_image = self._simulate_noise_raw(clean_npair_image, scaling_factor)

        if self.use_clean_jpg:
            clean_jpg_path = clean_npy_path.replace(
                f"/{self.clean_npy_naming}/", f"/{self.clean_jpg_naming}/"
            )
            clean_jpg_path = clean_jpg_path.replace(".npy", ".jpg")
            clean_jpair_path = self.get_new_image_path_given_offset(
                clean_jpg_path, offset
            )

            clean_jpg_image = io.imread(clean_jpg_path)
            clean_jpair_image = io.imread(clean_jpair_path)

            clean_tensor = convert_and_normalize(
                clean_jpg_image, (2**self.srgb_bit_depth - 1)
            )
            cpair_tensor = convert_and_normalize(
                clean_jpair_image, (2**self.srgb_bit_depth - 1)
            )
        else:
            clean_tensor = convert_and_normalize(
                clean_npy_image, (2**self.raw_bit_depth - 1)
            )
            cpair_tensor = convert_and_normalize(
                clean_npair_image, (2**self.raw_bit_depth - 1)
            )
        noisy_tensor = convert_and_normalize(
            noisy_npy_image, (2**self.raw_bit_depth - 1)
        )
        npair_tensor = convert_and_normalize(
            noisy_npair_image, (2**self.raw_bit_depth - 1)
        )

        clean = return_tensor(clean_tensor, idx)
        cpair = return_tensor(cpair_tensor, idx)
        noisy = return_tensor(noisy_tensor, idx)
        npair = return_tensor(npair_tensor, idx)

        if (
            self.save_dir
            and idx % self.vis_every == 0
            and visualize_noisy_images is not None
        ):
            actual_noisy_image = np.load(random.choice(self.actual_noisy_paths))
            visualize_noisy_images(
                clean_npy_image,
                noisy_npy_image,
                actual_noisy_image,
                viz_path=os.path.join(self.save_dir, "debug/noise_simulation"),
                filename=f"{str(idx).zfill(6)}_{str(self.count).zfill(6)}.png",
                clean_vmin=512,
                clean_vmax=4096,
                noisy_vmin=700,
                noisy_vmax=1300,
                scaling_factor=scaling_factor,
                scaling_constant=scaling_constant,
            )
        self.count += 1

        return clean, cpair, noisy, npair
