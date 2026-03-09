#!/usr/bin/env python3
"""
Dark3R Training Script

This is the main entry point for training Dark3R models.
It orchestrates the training process using modular components.
"""

from config.training_args import parse_training_args
from training.trainer import train


if __name__ == "__main__":
    args = parse_training_args()
    train(args)
