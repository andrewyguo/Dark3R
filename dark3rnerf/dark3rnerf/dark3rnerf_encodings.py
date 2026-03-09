from jaxtyping import Float
from typing import Literal
import torch
from torch import Tensor

from nerfstudio.field_components.encodings import SHEncoding


class Dark3RNeRFSHEncoding(SHEncoding):
    """Modified Spherical harmonic encoding that supports coarse to fine training

    Args:
        levels: Number of spherical harmonic levels to encode.
    """

    def __init__(
        self, levels: int = 4, implementation: Literal["tcnn", "torch"] = "torch"
    ) -> None:
        super().__init__(levels=levels, implementation=implementation)

        self.curr_level = 0
        self.mask = torch.zeros(1, levels**2, device="cuda")

    def unmask_level(self):
        if self.curr_level >= self.levels:
            return

        self.curr_level += 1
        self.mask[:, : self.curr_level**2] = 1

    def unmask_all_levels(self):
        self.curr_level = self.levels
        self.mask[:, :] = 1

    def forward(
        self, in_tensor: Float[Tensor, "*bs input_dim"]
    ) -> Float[Tensor, "*bs output_dim"]:
        """Encodes the input tensor x using spherical harmonics.

        Args:
            x: Input tensor of shape (batch_size, 3).
        """
        if self.tcnn_encoding is not None:
            encoding = self.tcnn_encoding(in_tensor)
        else:
            encoding = self.pytorch_fwd(in_tensor)

        with torch.no_grad():
            masked_encoding = encoding * self.mask
        return masked_encoding
