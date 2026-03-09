import torch
from losses.depth_loss import SILogLoss


def compute_all_losses(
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
    clean_fine_res11=None,
    clean_fine_res21=None,
    clean_fine_res22=None,
    clean_fine_res12=None,
    clean_fine_feat1=None,
    clean_fine_feat2=None,
    clean_fine_dec11=None,
    clean_fine_dec21=None,
    clean_fine_dec22=None,
    clean_fine_dec12=None,
    silog_crit=None,
    device=None,
    writer=None,
    step=0,
):
    """
    Compute all training losses based on the specified loss types.

    Returns:
        total_loss: Sum of all computed losses
        loss_string: String representation of losses for logging
    """
    total_loss = torch.tensor(0.0).to(device)
    loss_string = ""

    if silog_crit is None:
        silog_crit = SILogLoss().to(device)

    # Encoder loss
    if "encoder" in args.losses or "enc" in args.losses:
        encoder_loss = ((clean_orig_feat1 - lowlight_feat1) ** 2).mean()
        encoder_loss += ((clean_orig_feat2 - lowlight_feat2) ** 2).mean()
        encoder_loss *= args.loss_encoder
        total_loss += encoder_loss
        loss_string += f"Enc: {encoder_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar("Loss/encoder_loss", encoder_loss.item(), step)

    # Encoder clean loss
    if "enc_clean" in args.losses:
        if clean_fine_feat1 is None or clean_fine_feat2 is None:
            raise ValueError("enc_clean loss requires clean_fine features")
        enc_clean_loss = ((clean_orig_feat1 - clean_fine_feat1) ** 2).mean()
        enc_clean_loss += ((clean_orig_feat2 - clean_fine_feat2) ** 2).mean()
        enc_clean_loss *= args.loss_clean_enc
        total_loss += enc_clean_loss
        loss_string += f"EncClean: {enc_clean_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar("Loss/enc_clean_loss", enc_clean_loss.item(), step)

    # Decoder loss
    if "dc" in args.losses:
        decoder_loss = ((clean_orig_dec11 - lowlight_dec11) ** 2).mean()
        decoder_loss += ((clean_orig_dec21 - lowlight_dec21) ** 2).mean()
        decoder_loss += ((clean_orig_dec22 - lowlight_dec22) ** 2).mean()
        decoder_loss += ((clean_orig_dec12 - lowlight_dec12) ** 2).mean()
        decoder_loss *= args.loss_decoder
        total_loss += decoder_loss
        loss_string += f"| Dc: {decoder_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar("Loss/decoder_loss", decoder_loss.item(), step)

    # Decoder clean loss
    if "dc_clean" in args.losses:
        if clean_fine_dec11 is None:
            raise ValueError("dc_clean loss requires clean_fine decoder outputs")
        dc_clean_loss = ((clean_orig_dec11 - clean_fine_dec11) ** 2).mean()
        dc_clean_loss += ((clean_orig_dec21 - clean_fine_dec21) ** 2).mean()
        dc_clean_loss += ((clean_orig_dec22 - clean_fine_dec22) ** 2).mean()
        dc_clean_loss += ((clean_orig_dec12 - clean_fine_dec12) ** 2).mean()
        dc_clean_loss *= args.loss_clean_desc
        total_loss += dc_clean_loss
        loss_string += f"| DcClean: {dc_clean_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar("Loss/decoder_clean_loss", dc_clean_loss.item(), step)

    # Descriptor loss
    if "desc" in args.losses:
        decoder_desc_loss = (
            (clean_orig_res11["desc"] - lowlight_res11["desc"]) ** 2
        ).mean()
        decoder_desc_loss += (
            (clean_orig_res21["desc"] - lowlight_res21["desc"]) ** 2
        ).mean()
        decoder_desc_loss += (
            (clean_orig_res22["desc"] - lowlight_res22["desc"]) ** 2
        ).mean()
        decoder_desc_loss += (
            (clean_orig_res12["desc"] - lowlight_res12["desc"]) ** 2
        ).mean()
        decoder_desc_loss *= args.loss_decoder_desc
        total_loss += decoder_desc_loss
        loss_string += f"| Ds: {decoder_desc_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar("Loss/decoder_desc_loss", decoder_desc_loss.item(), step)

    # Descriptor confidence loss
    if "desc_conf" in args.losses:
        desc_conf_loss = torch.log(lowlight_res21["desc_conf"] + 1e-8).mean()
        desc_conf_loss += torch.log(lowlight_res22["desc_conf"] + 1e-8).mean()
        desc_conf_loss += torch.log(lowlight_res12["desc_conf"] + 1e-8).mean()
        desc_conf_loss += torch.log(lowlight_res11["desc_conf"] + 1e-8).mean()
        desc_conf_loss *= -args.loss_desc_conf
        total_loss += desc_conf_loss
        loss_string += f"| DecConf: {desc_conf_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar(
                "Loss/decoder_desc_conf_loss", desc_conf_loss.item(), step
            )

    # Descriptor clean loss
    if "desc_clean" in args.losses:
        if clean_fine_res11 is None:
            raise ValueError("desc_clean loss requires clean_fine results")
        desc_clean_loss = (
            (clean_orig_res11["desc"] - clean_fine_res11["desc"]) ** 2
        ).mean()
        desc_clean_loss += (
            (clean_orig_res21["desc"] - clean_fine_res21["desc"]) ** 2
        ).mean()
        desc_clean_loss += (
            (clean_orig_res22["desc"] - clean_fine_res22["desc"]) ** 2
        ).mean()
        desc_clean_loss += (
            (clean_orig_res12["desc"] - clean_fine_res12["desc"]) ** 2
        ).mean()
        desc_clean_loss *= args.loss_clean_desc
        total_loss += desc_clean_loss
        loss_string += f"| DsClean: {desc_clean_loss.item():.2f} "
        if writer is not None:
            writer.add_scalar(
                "Loss/decoder_desc_clean_loss", desc_clean_loss.item(), step
            )

    # Depth SILog loss
    if "depth_silog" in args.losses:

        def _z(res):
            return res["pts3d"][..., 2].squeeze()

        pairs = [
            (lowlight_res11, clean_orig_res11),
            (lowlight_res21, clean_orig_res21),
            (lowlight_res22, clean_orig_res22),
            (lowlight_res12, clean_orig_res12),
        ]

        silog_terms = []
        for pred_res, tgt_res in pairs:
            pred_z = _z(pred_res)
            tgt_z = _z(tgt_res)
            valid = (
                torch.isfinite(pred_z)
                & torch.isfinite(tgt_z)
                & (pred_z > 0)
                & (tgt_z > 0)
            )
            silog_terms.append(silog_crit(pred_z, tgt_z, valid))

        depth_silog_loss = torch.stack(silog_terms).mean()
        depth_silog_loss *= args.loss_depth_silog
        total_loss += depth_silog_loss
        loss_string += f"| dSI: {depth_silog_loss.item():.3f} "
        if writer is not None:
            writer.add_scalar("Loss/depth_silog", depth_silog_loss.item(), step)

    return total_loss, loss_string
