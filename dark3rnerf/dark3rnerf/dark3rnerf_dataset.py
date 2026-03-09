from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Literal
import os
import json
import warnings

import numpy as np
import numpy.typing as npt
from jaxtyping import Float, UInt8
import rawpy
from colour_demosaicing import demosaicing_CFA_Bayer_bilinear

from torch import Tensor
from torch.utils.data import Dataset
import torch
import cv2

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs


class Dark3RNeRFDataset(Dataset):
    """Dataset that returns linear raw images.

    Args:
        dataparser_outputs: description of where and how to read input images.
        scale_factor: The scaling factor for the dataparser outputs
    """

    exclude_batch_keys_from_device: List[str] = ["image", "mask"]
    cameras: Cameras

    def __init__(
        self,
        dataparser_outputs: DataparserOutputs,
        scale_factor: float = 1.0,
        raw_bit_depth: int = 14,
    ):
        super().__init__()
        self._dataparser_outputs = dataparser_outputs
        self.scale_factor = scale_factor
        self.scene_box = deepcopy(dataparser_outputs.scene_box)
        self.metadata = deepcopy(dataparser_outputs.metadata)
        self.cameras = deepcopy(dataparser_outputs.cameras)
        self.cameras.rescale_output_resolution(scaling_factor=scale_factor)
        self.mask_color = dataparser_outputs.metadata.get("mask_color", None)
        self.bayer_pattern = "RGGB"
        self.exif_metadata_keys = [
            "FNumber",
            "ISO",
            "ExposureTime",
            "AsShotNeutral",
            "ColorMatrix2",
            "Orientation",
        ]
        self.raw_bit_depth = raw_bit_depth  # Normally, this can be found in the EXIF metadata. However, because the images were converted from .arw to .dng, the information has been overwritten.

        print(
            f"ANDREW note: temporarily disabling adding exif metadata to data inside Dark3RNeRFDataset. Will add this back as appropriate when it is time to train per exposure "
        )
        print(f"See Dark3RNeRFDataset.get_data() method")

    def __len__(self):
        return len(self._dataparser_outputs.image_filenames)

    # def get_exif_metadata_img(self, image_idx: int) -> Dict:
    #     """Returns the metadata of the image by reading the exif data.

    #     Args:
    #         image_idx: The image index in the dataset.
    #     """
    #     metadata = {}
    #     image_filename = self._dataparser_outputs.image_filenames[image_idx]

    #     with rawpy.imread(image_filename) as raw:
    #         metadata["BlackLevel"] = raw.black_level_per_channel
    #         metadata["WhiteLevel"] = raw.white_level
    #         metadata["ExposureTime"] = raw.exif_shutter_speed
    #         metadata["FNumber"] = raw.exif_fnumber
    #         metadata["ISO"] = raw.exif_iso
    #         metadata["AsShotNeutral"] = raw.camera_whitebalance
    #         metadata["ColorMatrix2"] = raw.color_matrix

    #     return metadata

    def get_exif_metadata_json(self, image_idx: int) -> Dict:
        """Returns the metadata of the image by reading the exif json file.
        To generate, run exiftool -json IMAGE_NAME.dng > IMAGE_NAME.json
        exif jsons must be stored in the same location as the raw images with the same base name.

        Args:
            image_idx: The image index in the dataset.
        """
        metadata = {}
        image_filename = self._dataparser_outputs.image_filenames[image_idx]
        exif_json_filename = os.path.join(
            os.path.dirname(image_filename),
            os.path.basename(image_filename).split(".")[0] + ".json",
        )

        if not os.path.exists(exif_json_filename):
            warnings.warn(
                f"Exif json file {exif_json_filename} does not exist. Returning empty metadata."
            )
            return metadata

        with open(exif_json_filename, "r") as f:
            exif_json = json.load(f)[0]
        for key in self.exif_metadata_keys:
            metadata[key] = exif_json[key]

        metadata["ExposureTime"] = eval(
            metadata["ExposureTime"]
        )  # special case. Written as "1/N"

        return metadata

    def normalize_raw(
        self, raw_image: npt.NDArray[np.uint16], exif_metadata: dict
    ) -> npt.NDArray[np.float32]:
        """Normalize the raw image using the black level and white level.

        Args:
            raw_image: The raw image of shape (H, W).
            exif_metadata: The exif metadata of the image.
        """
        black_levels = exif_metadata["BlackLevel"]
        assert all(
            v == black_levels[0] for v in black_levels
        ), "Black level values are not the same"
        black_level = black_levels[0]
        white_level = exif_metadata["WhiteLevel"]
        raw_image = raw_image.astype(np.float32)

        normalized_image = (raw_image - black_level) / (white_level - black_level)

        return normalized_image

    def rotate_image(self, linear_image, orientation):
        """Rotate the image based on the orientation.

        Args:
            linear_image: Demosaiced image of shape (H, W, 3).
            orientation: The orientation tag of the image.
        """

        if orientation == "Rotate 180":
            return np.rot90(linear_image, k=2)
        else:
            warnings.warn(f"Orientation (={orientation}) is not implemented.")
            return linear_image

    def simulate_higher_iso_from_raw(
        self,
        raw_dn_6400,
        *,
        iso_base=6400,
        iso_target=102400,
        black_level_dn=512,
        saturation_dn=16383,
        extra_read_noise_dn=0.0,  # set >0 only if you know target adds more read noise in DN
    ):
        g = 0.5

        # 1) black-subtract & push
        lin = np.clip(raw_dn_6400.astype(np.float32) - black_level_dn, 0, None)
        lin *= g

        # 2) (optional) add incremental read noise in DN if needed
        if extra_read_noise_dn > 0:
            lin += np.random.normal(0.0, extra_read_noise_dn, size=lin.shape).astype(
                np.float32
            )

        # 3) re-add black, clip, quantize
        dn = lin + black_level_dn
        dn = np.clip(dn, 0, saturation_dn)
        dn = np.rint(dn).astype(np.uint16)

        return dn

    def get_raw_image(
        self, image_idx: int, raw_bit_depth: int = 14
    ) -> npt.NDArray[np.float32]:
        """Returns the image of shape (H, W, 3).
        Image downsampled by self.scale_factor if it is not 1.0.

        Args:
            image_idx: The image index in the dataset.
        """
        image_filename = self._dataparser_outputs.image_filenames[image_idx]

        # with rawpy.imread(str(image_filename)) as raw:
        #     raw_image = raw.raw_image_visible.copy()

        #     exif_metadata["BlackLevel"] = raw.black_level_per_channel
        #     exif_metadata["WhiteLevel"] = raw.white_level

        #     # print(f"raw_image min and max: ", raw_image.min(), raw_image.max())
        #     raw_image = (np.clip(raw_image, 0, (2**self.bits_per_sample) - 1) / ((2**self.bits_per_sample) - 1)).astype(np.float32)

        #     linear_image = demosaicing_CFA_Bayer_bilinear(raw_image, pattern=self.bayer_pattern) # demosaic here because multinerf does this in dataloader
        #     linear_image = np.clip(linear_image, 0, 1).astype(np.float32)
        #     linear_image = self.rotate_image(linear_image, exif_metadata["Orientation"])
        linear_image = np.load(image_filename).astype(np.float32)

        # linear_image = self.simulate_higher_iso_from_raw(linear_image, iso_base=6400, iso_target=102400, extra_read_noise_dn=100).astype(np.float32)

        if self.scale_factor != 1.0:
            linear_image = cv2.resize(
                linear_image,
                dsize=(0, 0),
                fx=self.scale_factor,
                fy=self.scale_factor,
                interpolation=cv2.INTER_AREA,
            )

        linear_image = linear_image / (2**raw_bit_depth - 1)  # normalize to [0, 1]
        # linear_image = linear_image/linear_image.max()

        # print(f"mean of linear_image: {linear_image.mean():.4f} | min: {linear_image.min():.4f} | max: {linear_image.max():.4f}")
        if len(linear_image.shape) == 2:
            linear_image = linear_image[:, :, None].repeat(3, axis=2)
        assert len(linear_image.shape) == 3
        assert linear_image.dtype == np.float32
        assert linear_image.shape[2] in [
            3,
        ], f"Image shape of {linear_image.shape} is in correct."
        return linear_image  # , exif_metadata

    def get_data(
        self, image_idx: int, image_type: Literal["float32"] = "float32"
    ) -> Dict:
        """Returns the ImageDataset data as a dictionary.

        Args:
            image_idx: The image index in the dataset.
            image_type: the type of images returned
        """

        if image_type != "float32":
            raise ValueError(
                f"Image type {image_type} is not supported. Only 'float32' is supported for raw images."
            )
        image = self.get_raw_image(image_idx, raw_bit_depth=self.raw_bit_depth)
        image = torch.from_numpy(image)

        if self._dataparser_outputs.metadata["depth_filenames"] is not None:
            depth = self.get_depth(image_idx)
            depth = torch.from_numpy(depth)
        else:
            depth = None

        data = {
            "image_idx": image_idx,
            "image": image,
        }
        if depth is not None:
            data["depth_image"] = depth
            # data["depth_conf"] = conf

        if self._dataparser_outputs.mask_filenames is not None:
            warnings.warn(
                "Mask handling is not implemented in Dark3RNeRFDataset class. Mask data will be ignored.",
                UserWarning,
            )

        return data

    def get_depth(self, image_idx: int) -> np.ndarray:
        """Returns the depth of the image.

        Args:
            image_idx: The image index in the dataset.
        """
        depth_scale = self._dataparser_outputs.dataparser_scale

        depth_filename = self._dataparser_outputs.metadata["depth_filenames"][image_idx]
        if os.path.exists(depth_filename):
            depth = (
                np.load(depth_filename)[:, :, np.newaxis].astype(np.float32)
                * depth_scale
            )
        else:
            depth = np.zeros(
                (self.cameras[image_idx].height, self.cameras[image_idx].width, 1),
                dtype=np.float32,
            )

        expected_shape = (
            self.cameras[image_idx].height.item(),
            self.cameras[image_idx].width.item(),
            1,
        )
        if depth.shape != expected_shape:
            warnings.warn(f"Re-shaping depth from {depth.shape} to {expected_shape}")
            depth_resized = cv2.resize(
                depth[:, :, 0],
                dsize=(expected_shape[1], expected_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            depth = depth_resized[:, :, np.newaxis]  # Add the channel dimension back
        # conf_path = Path(str(depth_filename).replace("mast3r_depth/", "mast3r_conf/"))
        # if conf_path.exists():
        #     conf = np.load(conf_path)[:, :, np.newaxis]
        # else: # NOT USING CONF
        #     conf = torch.ones_like(depth)

        return depth  # , conf

    def __getitem__(self, image_idx: int) -> Dict:
        data = self.get_data(image_idx)
        return data

    @property
    def image_filenames(self) -> List[Path]:
        """
        Returns image filenames for this dataset.
        The order of filenames is the same as in the Cameras object for easy mapping.
        """

        return self._dataparser_outputs.image_filenames
