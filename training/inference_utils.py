import torch


def extract_reference_image(img1, img2):
    """Extract reference image from multi-channel input."""
    B, C, H, W = img1.shape
    ref_image_start = C // 2 - 1
    ref_image_end = ref_image_start + 3
    img1 = img1[:, ref_image_start:ref_image_end, :, :]
    img2 = img2[:, ref_image_start:ref_image_end, :, :]
    return img1, img2


def symmetric_inference_training(
    model, img1, img2, device, distributed=False, burst_mode=False
):
    """
    Perform symmetric inference for training.

    Returns:
        Tuple of (res11, res21, res22, res12, feat1, feat2, dec11, dec21, dec22, dec12)
    """
    shape1 = img1["true_shape"].to(device, non_blocking=True)
    shape2 = img2["true_shape"].to(device, non_blocking=True)
    img1 = img1["img"].to(device, non_blocking=True)
    img2 = img2["img"].to(device, non_blocking=True)

    if burst_mode and distributed:
        # Note: align_merge_images removed as NAFNet is not used
        raise NotImplementedError(
            "Burst mode requires align_merge_images which is not available without NAFNet"
        )
    elif burst_mode:
        raise NotImplementedError(
            "Burst mode requires align_merge_images which is not available without NAFNet"
        )
    elif img1.shape[1] > 3:
        img1, img2 = extract_reference_image(img1, img2)

    # compute encoder only once
    if distributed:
        feat1, feat2, pos1, pos2 = model.module._encode_image_pairs(
            img1, img2, shape1, shape2
        )
    else:
        feat1, feat2, pos1, pos2 = model._encode_image_pairs(img1, img2, shape1, shape2)

    def decoder(feat1, feat2, pos1, pos2, shape1, shape2):
        if distributed:
            dec1, dec2 = model.module._decoder(feat1, pos1, feat2, pos2)
        else:
            dec1, dec2 = model._decoder(feat1, pos1, feat2, pos2)
        with torch.amp.autocast("cuda", enabled=False):
            if distributed:
                res1 = model.module._downstream_head(
                    1, [tok.float() for tok in dec1], shape1[0]
                )
                res2 = model.module._downstream_head(
                    2, [tok.float() for tok in dec2], shape2[0]
                )
            else:
                res1 = model._downstream_head(
                    1, [tok.float() for tok in dec1], shape1[0]
                )
                res2 = model._downstream_head(
                    2, [tok.float() for tok in dec2], shape2[0]
                )
        return res1, res2, dec1[-1], dec2[-1]

    res11, res21, dec11, dec21 = decoder(feat1, feat2, pos1, pos2, shape1, shape2)
    res22, res12, dec22, dec12 = decoder(feat2, feat1, pos2, pos1, shape2, shape1)

    return (res11, res21, res22, res12, feat1, feat2, dec11, dec21, dec22, dec12)
