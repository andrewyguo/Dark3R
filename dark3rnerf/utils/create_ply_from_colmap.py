import argparse
from pathlib import Path
import torch

from nerfstudio.process_data.colmap_utils import create_ply_from_colmap

if __name__ == "__main__":
    # add argument for colmap folder
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--colmap_folder",
        "-c",
        type=str,
        help="Path to the COLMAP folder containing images, database, and sparse folder",
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default=None,
        help="Path to the COLMAP folder containing images, database, and sparse folder",
    )
    args = parser.parse_args()

    applied_transform = torch.tensor(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0]], dtype=torch.float32
    )

    colmap_folder = Path(args.colmap_folder)
    assert colmap_folder.exists(), f"Colmap folder {colmap_folder} does not exist"

    if args.output_folder is None:
        output_folder = colmap_folder.parent
    else:
        output_folder = Path(args.output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

    create_ply_from_colmap(
        filename="sparse_pc.ply",
        recon_dir=colmap_folder,
        output_dir=output_folder,
        applied_transform=applied_transform,
    )

    print("Successfully created sparse point cloud ply file.")
