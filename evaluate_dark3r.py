#!/usr/bin/env python3
"""
Dark3R Evaluation Script

This is the main entry point for evaluating pose estimations.
It compares predicted poses against ground truth.
"""

import os
from config.evaluation_args import parse_evaluation_args
from evaluation.pose_evaluation import evaluate_poses


if __name__ == "__main__":
    args = parse_evaluation_args()
    output = os.path.join(os.path.dirname(args.transforms), "eval_pose.txt")
    evaluate_poses(
        args.transforms,
        args.transforms_gt,
        output,
        args.rot_thresh,
        args.trans_thresh,
        args.subsample,
    )
