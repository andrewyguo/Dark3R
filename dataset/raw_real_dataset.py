#!/usr/bin/env python3
from pathlib import Path
import numpy as np

from torch.utils.data import Dataset

import os
from skimage import io
from collections import defaultdict
import glob

from dataset.dataset_utils import convert_and_normalize, return_tensor
import json
import yaml
import random
import re


class RawRealDataset(Dataset):
    def __init__(
        self,
        root_path,
        dataset_config_yml,
        min_pair_distance=1,
        max_pair_distance=7,
        ds_factor=16,
        raw_bit_depth=14,
        precomputed_pairs=None,
        use_srgb=False,
        supervise_srgb=False,
    ):
        self.root_path = Path(root_path)
        self.supervise_srgb = supervise_srgb
        self.use_srgb = use_srgb

        if self.supervise_srgb:
            self.clean_folder_name = "images_jpg_undistorted"
        else:
            self.clean_folder_name = "images_npy_undistorted"

        if self.use_srgb:
            self.image_folder_name = "images_jpg_undistorted"
            self.image_ext = ".jpg"
        else:
            self.image_folder_name = "images_npy_undistorted"
            self.image_ext = ".npy"

        self.raw_bit_depth = raw_bit_depth
        self.precomputed_pairs = precomputed_pairs

        self.ds_factor = ds_factor
        self.min_pair_distance = min_pair_distance
        self.max_pair_distance = max_pair_distance

        self.iso_pattern = r"iso\d{6}_s\d_\d{5}"
        self.scene_pattern = r"bc\d{3}_[^/]*"

        with open(dataset_config_yml, "r") as f:
            self.dataset_config = yaml.safe_load(f)

        self._setup_scenes()

    def _setup_scenes(self):
        self.scene_scaling_info = {}
        self.scene_precomputed_pairs = {}

        self.noisy_npy_paths = []

        self.noisy2clean_iso_et = defaultdict(dict)

        for scene in self.dataset_config.keys():
            clean_iso_et = self.dataset_config[scene]["clean_iso_et"]

            for noisy_iso_et in self.dataset_config[scene]["noisy_iso_et"]:
                images_path = (
                    self.root_path
                    / scene
                    / noisy_iso_et
                    / f"downsampled_{str(self.ds_factor).zfill(3)}"
                    / self.image_folder_name
                )
                self.noisy_npy_paths += sorted(
                    glob.glob(f"{images_path}/*{self.image_ext}")
                )

                self.noisy2clean_iso_et[scene][noisy_iso_et] = clean_iso_et

                if self.precomputed_pairs is not None:
                    pairs_path = (
                        self.root_path
                        / scene
                        / clean_iso_et
                        / f"downsampled_{str(self.ds_factor).zfill(3)}"
                        / self.precomputed_pairs
                    )
                    pairs = json.load(open(pairs_path, "r"))
                    self.scene_precomputed_pairs[images_path] = pairs

    def __len__(self):
        return len(self.noisy_npy_paths)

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

    def __getitem__(self, idx):

        noisy_npy_path = self.noisy_npy_paths[idx]

        if self.precomputed_pairs:
            scene_idx = str(self.get_image_scene_idx(noisy_npy_path))
            pair_idx = random.choice(
                self.scene_precomputed_pairs[Path(noisy_npy_path).parent][scene_idx]
            )
            noisy_npair_path = noisy_npy_path.replace(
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

            noisy_npair_path = self.get_new_image_path_given_offset(
                noisy_npy_path, offset
            )

        if self.use_srgb:
            noisy_npy_image = io.imread(noisy_npy_path).astype(np.float32)
            noisy_npair_image = io.imread(noisy_npair_path).astype(np.float32)
            noisy_tensor = convert_and_normalize(noisy_npy_image, 255.0)
            npair_tensor = convert_and_normalize(noisy_npair_image, 255.0)
        else:
            noisy_npy_image = np.load(noisy_npy_path)
            noisy_npair_image = np.load(noisy_npair_path)
            noisy_tensor = convert_and_normalize(
                noisy_npy_image, (2**self.raw_bit_depth - 1)
            )
            npair_tensor = convert_and_normalize(
                noisy_npair_image, (2**self.raw_bit_depth - 1)
            )

        iso_match = re.search(self.iso_pattern, noisy_npy_path)
        iso_string = iso_match.group(0) if iso_match else None
        scene_match = re.search(self.scene_pattern, noisy_npy_path)
        scene_string = scene_match.group(0) if scene_match else None

        clean_iso_et = self.noisy2clean_iso_et[scene_string][iso_string]
        clean_npy_path = noisy_npy_path.replace(iso_string, clean_iso_et)
        clean_npair_path = noisy_npair_path.replace(iso_string, clean_iso_et)

        if self.supervise_srgb:
            clean_path = clean_npy_path.replace(
                self.image_folder_name, self.clean_folder_name
            )
            clean_pair_path = clean_npair_path.replace(
                self.image_folder_name, self.clean_folder_name
            )
            clean_path = clean_path.replace(".npy", ".jpg")
            clean_pair_path = clean_pair_path.replace(".npy", ".jpg")

            clean_image = io.imread(clean_path).astype(np.float32)
            clean_pair_image = io.imread(clean_pair_path).astype(np.float32)

            clean_tensor = convert_and_normalize(clean_image, 255.0)
            cpair_tensor = convert_and_normalize(clean_pair_image, 255.0)
        else:
            clean_npy_image = np.load(clean_npy_path)
            clean_npair_image = np.load(clean_npair_path)
            clean_tensor = convert_and_normalize(
                clean_npy_image, (2**self.raw_bit_depth - 1)
            )
            cpair_tensor = convert_and_normalize(
                clean_npair_image, (2**self.raw_bit_depth - 1)
            )

        clean = return_tensor(clean_tensor, idx)
        cpair = return_tensor(cpair_tensor, idx)
        noisy = return_tensor(noisy_tensor, idx)
        npair = return_tensor(npair_tensor, idx)

        return clean, cpair, noisy, npair
