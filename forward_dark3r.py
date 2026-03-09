#!/usr/bin/env python3
"""
Dark3R Inference Script

This is the main entry point for 3D reconstruction from images.
It orchestrates the reconstruction pipeline using modular components.
"""

from config.inference_args import parse_inference_args
from inference.reconstruction import reconstruct_scene


if __name__ == "__main__":
    args = parse_inference_args()
    print(args)
    reconstruct_scene(args)
