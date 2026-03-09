import os
import json
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, ConcatDataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torch import optim
from pathlib import Path
import tqdm

from dataset.raw_dataset import RawDataset
from dataset.raw_real_dataset import RawRealDataset
from model.lora_model import LoRAMast3r
from mast3r.model import AsymmetricMASt3R
from losses.depth_loss import SILogLoss
from training.inference_utils import symmetric_inference_training
from training.loss_computation import compute_all_losses
from training.scheduler import (
    create_scheduler,
    update_learning_rate,
)


def setup_distributed():
    """Initialize distributed training."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo")
    device = torch.device("cuda", local_rank)
    rank = dist.get_rank()
    print(
        f"Process rank {rank}, local_rank {local_rank}, device {torch.cuda.current_device()}"
    )
    return device, rank, local_rank


def create_datasets(args):
    """Create training datasets based on configuration."""
    misc_metadata = {}

    if args.real_dataset_root and not args.sim_dataset_root:
        train_dataset = RawRealDataset(
            root_path=args.real_dataset_root,
            dataset_config_yml=args.real_dataset_config,
            min_pair_distance=args.min_pair_distance,
            max_pair_distance=args.max_pair_distance,
            precomputed_pairs=args.precomputed_pairs,
            supervise_srgb=args.use_clean_jpg,
        )

    elif not args.real_dataset_root and args.sim_dataset_root:
        train_dataset = RawDataset(
            args.sim_dataset_root,
            args.min_pair_distance,
            args.max_pair_distance,
            args.scaling_constant_range,
            noise_alphas=args.noise_alphas,
            noise_betas=args.noise_betas,
            use_clean_jpg=args.use_clean_jpg,
        )

    elif args.real_dataset_root and args.sim_dataset_root:
        real_dataset = RawRealDataset(
            root_path=args.real_dataset_root,
            dataset_config_yml=args.real_dataset_config,
            min_pair_distance=args.min_pair_distance,
            max_pair_distance=args.max_pair_distance,
            precomputed_pairs=args.precomputed_pairs,
            supervise_srgb=args.use_clean_jpg,
        )
        sim_dataset = RawDataset(
            args.sim_dataset_root,
            args.min_pair_distance,
            args.max_pair_distance,
            args.scaling_constant_range,
            noise_alphas=args.noise_alphas,
            noise_betas=args.noise_betas,
            max_size=int(len(real_dataset) * args.sim_real_dataset_ratio),
            use_clean_jpg=args.use_clean_jpg,
        )
        train_dataset = ConcatDataset([real_dataset, sim_dataset])
        misc_metadata["sim_dataset_length"] = len(sim_dataset)
        misc_metadata["real_dataset_length"] = len(real_dataset)

    else:
        raise ValueError("dataset_type must contain at least one of 'real' or 'sim'.")

    return train_dataset, misc_metadata


def setup_models(args, device, rank):
    """Setup original and training models."""
    original_model = AsymmetricMASt3R.from_pretrained(
        "naver/" + "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    ).to(device)

    for param in original_model.parameters():
        param.requires_grad = False

    model = LoRAMast3r.from_pretrained(
        "naver/" + "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    )
    if args.resume_weights and os.path.exists(args.resume_weights):
        model.load_pretrained_lora(args.resume_weights)
        starting_epoch = int(args.resume_weights.split("/")[-1].split("_")[0]) + 1
    else:
        model.setup_lora_model(args)
        starting_epoch = 0
    model = model.to(device)

    # Wrap with DDP
    local_rank = int(os.environ["LOCAL_RANK"])
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    return original_model, model, starting_epoch


def train_epoch(
    epoch,
    model,
    original_model,
    train_loader,
    train_sampler,
    optimizer,
    scheduler,
    device,
    rank,
    args,
    steps_per_epoch,
    scheduler_step,
    warmup_steps,
    silog_crit,
    writer,
    weights_dir,
    optimizer_state_dict_path,
    scheduler_state_dict_path,
    step,
):
    """Train for one epoch."""
    model.train()
    train_loss = 0
    train_sampler.set_epoch(epoch)
    progress_bar = tqdm.tqdm(
        train_loader, desc=f"Training Progress (Epoch {epoch+1})", disable=(rank != 0)
    )

    supervise_clean = any(loss.endswith("_clean") for loss in args.losses)

    for img_1, img_2, img_lowlight_1, img_lowlight_2 in progress_bar:
        step += 1

        # Clean (original) inference
        (
            clean_orig_res11,
            clean_orig_res21,
            clean_orig_res22,
            clean_orig_res12,
            clean_orig_feat1,
            clean_orig_feat2,
            clean_orig_dec11,
            clean_orig_dec21,
            clean_orig_dec22,
            clean_orig_dec12,
        ) = symmetric_inference_training(original_model, img_1, img_2, device)

        # Lowlight inference (distributed)
        (
            lowlight_res11,
            lowlight_res21,
            lowlight_res22,
            lowlight_res12,
            lowlight_feat1,
            lowlight_feat2,
            lowlight_dec11,
            lowlight_dec21,
            lowlight_dec22,
            lowlight_dec12,
        ) = symmetric_inference_training(
            model, img_lowlight_1, img_lowlight_2, device, distributed=True
        )

        # Clean fine inference (if needed)
        clean_fine_res11 = clean_fine_res21 = clean_fine_res22 = clean_fine_res12 = None
        clean_fine_feat1 = clean_fine_feat2 = None
        clean_fine_dec11 = clean_fine_dec21 = clean_fine_dec22 = clean_fine_dec12 = None

        if supervise_clean:
            (
                clean_fine_res11,
                clean_fine_res21,
                clean_fine_res22,
                clean_fine_res12,
                clean_fine_feat1,
                clean_fine_feat2,
                clean_fine_dec11,
                clean_fine_dec21,
                clean_fine_dec22,
                clean_fine_dec12,
            ) = symmetric_inference_training(
                model, img_1, img_2, device, distributed=True
            )

        # Compute losses
        loss, loss_string = compute_all_losses(
            args,
            clean_orig_res11,
            clean_orig_res21,
            clean_orig_res22,
            clean_orig_res12,
            clean_orig_feat1,
            clean_orig_feat2,
            clean_orig_dec11,
            clean_orig_dec21,
            clean_orig_dec22,
            clean_orig_dec12,
            lowlight_res11,
            lowlight_res21,
            lowlight_res22,
            lowlight_res12,
            lowlight_feat1,
            lowlight_feat2,
            lowlight_dec11,
            lowlight_dec21,
            lowlight_dec22,
            lowlight_dec12,
            clean_fine_res11,
            clean_fine_res21,
            clean_fine_res22,
            clean_fine_res12,
            clean_fine_feat1,
            clean_fine_feat2,
            clean_fine_dec11,
            clean_fine_dec21,
            clean_fine_dec22,
            clean_fine_dec12,
            silog_crit,
            device,
            writer,
            step,
        )

        # Update learning rate
        current_lr = update_learning_rate(
            optimizer,
            step,
            warmup_steps,
            args.lr_starting,
            scheduler,
            scheduler_step,
            args.lr_min,
        )

        # Update loss string with learning rate
        loss_string = f"Tot: {loss.item():.3f} (lr: {current_lr:.6f}) | " + loss_string

        progress_bar.set_description(loss_string)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if writer is not None:
            writer.add_scalar("Loss/Train", loss.item(), step)
            writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], step)

        train_loss += loss.item()

    return step, train_loss


def save_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    weights_dir,
    optimizer_state_dict_path,
    scheduler_state_dict_path,
    args,
    rank,
):
    """Save model checkpoint."""
    if rank == 0:
        model.module.save_lora_weights(
            os.path.join(weights_dir, f"{str(epoch).zfill(4)}_lora.pth")
        )

        torch.save(optimizer.state_dict(), optimizer_state_dict_path)
        torch.save(scheduler.state_dict(), scheduler_state_dict_path)


def train(args):
    """Main training function."""
    # Setup distributed training
    device, rank, local_rank = setup_distributed()

    # Create directories
    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        weights_dir = os.path.join(args.save_dir, "weights")
        os.makedirs(weights_dir, exist_ok=True)
        if not args.overwrite and os.listdir(weights_dir):
            raise ValueError(
                f"Directory {args.save_dir}/weights already exists and is not empty. "
                "Use --overwrite to overwrite."
            )
        figs_dir = os.path.join(args.save_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)

    dist.barrier()

    # Create datasets
    train_dataset, misc_metadata = create_datasets(args)

    # Create data loader
    train_sampler = DistributedSampler(train_dataset)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=train_sampler, shuffle=False
    )

    steps_per_epoch = len(train_loader)
    scheduler_step = int(steps_per_epoch / 10)
    warmup_steps = int(steps_per_epoch * args.warmup_steps)

    # Setup models
    original_model, model, starting_epoch = setup_models(args, device, rank)

    # Setup loss criterion
    silog_crit = SILogLoss().to(device)

    # Setup optimizer and scheduler
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        print("Trainable parameters:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"{name}: {param.shape}")
        print(f"===\nTotal number of trainable params: {len(trainable_params)}\n===")
        print(f"VERIFICATION: Model parameter dtype is {trainable_params[0].dtype}")
        print(f"steps per epoch: {steps_per_epoch} | scheduler_step: {scheduler_step}")

    optimizer = optim.Adam(trainable_params, lr=args.lr_starting)
    scheduler = create_scheduler(optimizer, args, steps_per_epoch)

    # Resume from checkpoint
    if args.resume_weights:
        optimizer_state_dict_path = (
            Path(args.resume_weights).parent / "optimizer_state_dict.pth"
        )
        if os.path.exists(optimizer_state_dict_path):
            optimizer.load_state_dict(
                torch.load(
                    optimizer_state_dict_path, map_location="cpu", weights_only=True
                )
            )
        scheduler_state_dict_path = (
            Path(args.resume_weights).parent / "scheduler_state_dict.pth"
        )
        if os.path.exists(scheduler_state_dict_path):
            scheduler.load_state_dict(
                torch.load(
                    scheduler_state_dict_path, map_location="cpu", weights_only=True
                )
            )
        step = starting_epoch * steps_per_epoch
        optimizer_state_dict_path = (
            Path(args.resume_weights).parent / "optimizer_state_dict.pth"
        )
        scheduler_state_dict_path = (
            Path(args.resume_weights).parent / "scheduler_state_dict.pth"
        )
    else:
        if rank == 0:
            optimizer_state_dict_path = os.path.join(
                weights_dir, "optimizer_state_dict.pth"
            )
            scheduler_state_dict_path = os.path.join(
                weights_dir, "scheduler_state_dict.pth"
            )
            args_out = vars(args)
            args_out["num_trainable_params"] = len(trainable_params)
            args_out["misc_metadata"] = misc_metadata
            with open(os.path.join(args.save_dir, "train_encoder_args.json"), "w") as f:
                json.dump(args_out, f, indent=4)
        else:
            optimizer_state_dict_path = None
            scheduler_state_dict_path = None
        step = -1

    # Setup tensorboard
    if rank == 0:
        writer = SummaryWriter(log_dir=args.save_dir)
    else:
        writer = None

    # Training loop
    for epoch in range(starting_epoch, args.num_epochs):
        step, train_loss = train_epoch(
            epoch,
            model,
            original_model,
            train_loader,
            train_sampler,
            optimizer,
            scheduler,
            device,
            rank,
            args,
            steps_per_epoch,
            scheduler_step,
            warmup_steps,
            silog_crit,
            writer,
            weights_dir,
            optimizer_state_dict_path,
            scheduler_state_dict_path,
            step,
        )

        # Save checkpoint
        save_checkpoint(
            epoch,
            model,
            optimizer,
            scheduler,
            weights_dir,
            optimizer_state_dict_path,
            scheduler_state_dict_path,
            args,
            rank,
        )

        if rank == 0:
            print(
                f"Epoch {epoch+1}/{args.num_epochs} | "
                f"Avg Train Loss: {(train_loss / steps_per_epoch):.3f}"
            )
            writer.add_scalar(
                "Loss/Train_epoch_avg", (train_loss / steps_per_epoch), epoch
            )

    if writer is not None:
        writer.close()

    dist.destroy_process_group()
