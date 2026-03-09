import argparse


def parse_training_args():
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("-o", "--save_dir", type=str, required=True)
    parser.add_argument(
        "--real_dataset_root",
        type=str,
        default="",
        help="Root directory of real dataset.",
    )
    parser.add_argument(
        "--sim_dataset_root",
        type=str,
        default="",
        help="Root directory of the simulated dataset.",
    )
    parser.add_argument(
        "--sim_real_dataset_ratio",
        type=float,
        default=0.10,
        help="Ratio of sim dataset to real dataset size. 0 means only train on real.",
    )
    parser.add_argument("--real_dataset_config", type=str)
    parser.add_argument("--resume_weights", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--losses", nargs="+", default=["encoder", "desc",])
    parser.add_argument(
        "--use_clean_jpg",
        action="store_true",
        help="Use clean jpg instead of clean npy for training",
    )
    parser.add_argument("--precomputed_pairs", type=str, default=None)
    # Losses - determines scaling
    parser.add_argument("--loss_clean_enc", type=float, default=0.1)
    parser.add_argument("--loss_clean_desc", type=float, default=0.1)
    parser.add_argument("--loss_decoder_desc", type=float, default=2.0)
    parser.add_argument("--loss_conf_regr", type=float, default=0.5)
    parser.add_argument("--loss_conf_regr_clean", type=float, default=0.3)
    parser.add_argument("--loss_encoder", type=float, default=0.5)
    parser.add_argument("--loss_decoder", type=float, default=0.5)
    parser.add_argument("--loss_desc_conf", type=float, default=0.02)
    parser.add_argument(
        "--loss_depth_silog",
        type=float,
        default=0.05,
        help="Weight for scale-ambiguous SiLog depth loss.",
    )
    # LoRA params
    parser.add_argument("--lora_rank_patch_embed_proj", type=int, default=16)
    parser.add_argument("--lora_alpha_patch_embed_proj", type=int, default=16)
    ### Encoder
    parser.add_argument("--lora_rank_encoder_attn_qkv", type=int, default=16)
    parser.add_argument("--lora_alpha_encoder_attn_qkv", type=int, default=16)
    parser.add_argument("--lora_rank_encoder_attn_proj", type=int, default=16)
    parser.add_argument("--lora_alpha_encoder_attn_proj", type=int, default=16)
    parser.add_argument("--lora_rank_encoder_mlp_fc1", type=int, default=16)
    parser.add_argument("--lora_alpha_encoder_mlp_fc1", type=int, default=16)
    parser.add_argument("--lora_rank_encoder_mlp_fc2", type=int, default=16)
    parser.add_argument("--lora_alpha_encoder_mlp_fc2", type=int, default=16)
    ### Decoder
    parser.add_argument("--lora_rank_decoder_attn_qkv", type=int, default=16)
    parser.add_argument("--lora_alpha_decoder_attn_qkv", type=int, default=16)
    parser.add_argument("--lora_rank_decoder_attn_proj", type=int, default=8)
    parser.add_argument("--lora_alpha_decoder_attn_proj", type=int, default=8)
    parser.add_argument("--lora_rank_decoder_cross_attn_projq", type=int, default=8)
    parser.add_argument("--lora_alpha_decoder_cross_attn_projq", type=int, default=8)
    parser.add_argument("--lora_rank_decoder_cross_attn_projk", type=int, default=8)
    parser.add_argument("--lora_alpha_decoder_cross_attn_projk", type=int, default=8)
    parser.add_argument("--lora_rank_decoder_cross_attn_projv", type=int, default=8)
    parser.add_argument("--lora_alpha_decoder_cross_attn_projv", type=int, default=8)
    parser.add_argument("--lora_rank_decoder_cross_attn_proj", type=int, default=8)
    parser.add_argument("--lora_alpha_decoder_cross_attn_proj", type=int, default=8)
    parser.add_argument("--lora_rank_decoder_mlp_fc1", type=int, default=-1)
    parser.add_argument("--lora_alpha_decoder_mlp_fc1", type=int, default=16)
    parser.add_argument("--lora_rank_decoder_mlp_fc2", type=int, default=-1)
    parser.add_argument("--lora_alpha_decoder_mlp_fc2", type=int, default=16)
    ### Downstream head
    parser.add_argument("--lora_rank_head_mlp_fc1", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_mlp_fc1", type=int, default=16)
    parser.add_argument("--lora_rank_head_mlp_fc2", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_mlp_fc2", type=int, default=16)
    ### Downstream Head - DPT
    parser.add_argument("--lora_rank_head_dpt_layer1_rn", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_layer1_rn", type=int, default=16)
    parser.add_argument("--lora_rank_head_dpt_layer2_rn", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_layer2_rn", type=int, default=16)
    parser.add_argument("--lora_rank_head_dpt_layer3_rn", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_layer3_rn", type=int, default=16)
    parser.add_argument("--lora_rank_head_dpt_layer4_rn", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_layer4_rn", type=int, default=16)
    parser.add_argument("--lora_rank_head_dpt_refinenet_out_conv", type=int, default=-1)
    parser.add_argument(
        "--lora_alpha_head_dpt_refinenet_out_conv", type=int, default=16
    )
    parser.add_argument("--lora_rank_head_dpt_refinenet_conv", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_refinenet_conv", type=int, default=16)
    parser.add_argument("--lora_rank_head_dpt_head_conv2d", type=int, default=-1)
    parser.add_argument("--lora_alpha_head_dpt_head_conv2d", type=int, default=16)
    ###

    parser.add_argument(
        "--min_pair_distance",
        type=int,
        default=1,
        help="Minimum distance between pairs of images within same scene. ",
    )
    parser.add_argument(
        "--max_pair_distance",
        type=int,
        default=8,
        help="Maximum distance between pairs of images within same scene. ",
    )
    parser.add_argument(
        "--scaling_constant_range", type=float, nargs=2, default=(17.0, 20.0)
    )
    parser.add_argument(
        "--noise_alphas", type=float, nargs=3, default=[5.96, 3.13, 6.81]
    )
    parser.add_argument(
        "--noise_betas", type=float, nargs=3, default=[-3669, -1991, -4189]
    )
    parser.add_argument("--lr_starting", type=float, default=0.001)
    parser.add_argument(
        "--warmup_steps",
        type=float,
        default=0.5,
        help="Number of steps (as a percentage of 1 epoch) for linear learning rate warmup",
    )
    parser.add_argument("--lr_min", type=float, default=0.00005)
    parser.add_argument("--lr_gamma", type=float, default=0.99)

    return parser.parse_args()
