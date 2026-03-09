import argparse


def parse_evaluation_args():
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate pose estimations against ground truth."
    )
    parser.add_argument(
        "transforms_gt", type=str, help="Path to the ground truth transforms JSON file."
    )
    parser.add_argument(
        "transforms", type=str, help="Path to the estimated transforms JSON file."
    )
    parser.add_argument(
        "--subsample",
        type=int,
        default=1,
        help="Subsample factor for evaluating poses ",
    )
    parser.add_argument(
        "--rot_thresh",
        type=float,
        default=0.05,
        help="Rotation threshold in degrees for RRA (default: 0.05°)",
    )
    parser.add_argument(
        "--trans_thresh",
        type=float,
        default=0.01,
        help="Translation threshold (units) for RTA (default: 0.01 units)",
    )

    return parser.parse_args()
