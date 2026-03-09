import argparse


def parse_inference_args():
    """Parse command-line arguments for inference."""
    parser = argparse.ArgumentParser(description="Process command-line arguments.")
    # Define command-line arguments
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--gradio_delete_cache", type=str, default=None)
    parser.add_argument(
        "--model", type=str, default="MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    )
    parser.add_argument(
        "--retrieval_model",
        type=str,
        default="checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--current_scene_state", type=str, default=None)
    parser.add_argument(
        "--filelist",
        type=str,
        default="/scratch/ondemand28/anagh/rawnerf/data/iso204800_s1_08000/downsampled_002/images_undistorted/*.png",
    )
    parser.add_argument("--optim_level", type=str, default="refine+depth")
    parser.add_argument("--lr1", type=float, default=0.07)
    parser.add_argument("--niter1", type=int, default=1000)
    parser.add_argument("--lr2", type=float, default=0.01)
    parser.add_argument("--niter2", type=int, default=1000)
    parser.add_argument("--min_conf_thr", type=float, default=1.5)
    parser.add_argument("--matching_conf_thr", type=float, default=0)
    parser.add_argument("--as_pointcloud", type=bool, default=True)
    parser.add_argument("--mask_sky", action="store_true")
    parser.add_argument("--clean_depth", action="store_true")
    parser.add_argument("--transparent_cams", action="store_true")
    parser.add_argument("--cam_size", type=float, default=0.2)
    parser.add_argument("--scenegraph_type", type=str, default="retrieval")
    parser.add_argument("--winsize", type=int, default=1)
    parser.add_argument("--win_cyclic", action="store_true")
    parser.add_argument("--refid", type=int, default=0)
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--images_start", type=int, default=-1)
    parser.add_argument("--images_end", type=int, default=-1)
    parser.add_argument("--subset_list", type=str, default=None)
    parser.add_argument("--TSDF_thresh", type=float, default=0)
    parser.add_argument("--debug", action="store_true", help="Debug mode.")
    parser.add_argument("--verbose", action="store_true", help="verbose mode.")
    parser.add_argument("--subsample_viz", action="store_true")
    parser.add_argument("--subsample_pc", type=int, default=10)
    parser.add_argument(
        "--finetuned_model",
        type=str,
        default=None,
        help="Path to the finetuned model. ",
    )
    parser.add_argument(
        "--pairs_pkl_path",
        type=str,
        default=None,
        help="Path to the previously saved pairs pkl file.  ",
    )
    parser.add_argument("--start_server", action="store_true")
    parser.add_argument(
        "--sim_matrix",
        type=str,
        default=None,
        help="Path to the similarity matrix npy file. If not passed in, will calculate",
    )
    parser.add_argument(
        "--init_focal",
        type=float,
        default=None,
        help="Initial focal length. Should be downscaled according to resized image for ViT encoder.",
    )
    parser.add_argument(
        "--focal_reg_w",
        type=float,
        default=10.0,
        help="Weight for focal length regularization loss.",
    )
    parser.add_argument("--plot_matches", action="store_true")
    parser.add_argument(
        "--optimizer_dtype",
        type=str,
        default="float32",
        help="Data type for the optimizer. Options: float32, float16",
        choices=["float32", "float16"],
    )

    return parser.parse_args()
