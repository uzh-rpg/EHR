"""
PSNR, SSIM, and perceptual metrics for rendered mesh comparisons.
Camera pose problems? Align meshes?
"""

import numpy as np
from typing import Optional
from skimage.metrics import structural_similarity


def psnr(
    img_a: np.ndarray,
    img_b: np.ndarray,
    max_val: float = 255.0,
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio.

    Args:
        img_a: First image, shape (H, W, C) or (H, W)
        img_b: Second image, shape (H, W, C) or (H, W)
        max_val: Maximum pixel value (255 for uint8, 1.0 for float)

    Returns:
        PSNR in dB (higher is better, typically 20-40 for similar images)
    """
    img_a = img_a.astype(np.float64)
    img_b = img_b.astype(np.float64)

    mse = np.mean((img_a - img_b) ** 2)
    if mse < 1e-10:
        return float('inf')

    psnr_val = 10 * np.log10(max_val ** 2 / mse)
    return psnr_val


def ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    win_size: int = 7,
    data_range: Optional[float] = None,
) -> float:
    """
    Compute Structural Similarity Index (SSIM).

    Uses a simplified implementation. For production use, consider
    skimage.metrics.structural_similarity.

    Args:
        img_a: First image
        img_b: Second image
        win_size: Window size for local statistics
        data_range: Data range (max - min). If None, inferred from data.

    Returns:
        SSIM value (1.0 = identical, 0 = no similarity)
    """
    if data_range is None:
        data_range = 255.0 if img_a.dtype == np.uint8 else 1.0

    # Handle multichannel
    channel_axis = 2 if img_a.ndim == 3 else None

    return structural_similarity(
        img_a, img_b,
        data_range=data_range,
        win_size=win_size,
        channel_axis=channel_axis,
    )

def mse(
    img_a: np.ndarray,
    img_b: np.ndarray,
) -> float:
    img_a = img_a.astype(np.float64)
    img_b = img_b.astype(np.float64)
    return np.mean((img_a - img_b) ** 2)


def mae(
    img_a: np.ndarray,
    img_b: np.ndarray,
) -> float:
    img_a = img_a.astype(np.float64)
    img_b = img_b.astype(np.float64)
    return np.mean(np.abs(img_a - img_b))


def lpips(
    img_a: np.ndarray,
    img_b: np.ndarray,
    net: str = 'alex',
) -> float: #https://github.com/richzhang/PerceptualSimilarity
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity).

    Requires the lpips package: pip install lpips

    Args:
        img_a: First image, shape (H, W, C), values in [0, 255] or [0, 1]
        img_b: Second image
        net: Network backbone ('alex', 'vgg', 'squeeze')

    Returns:
        LPIPS distance (lower is better, 0 = identical)
    """
    try:
        import torch
        import lpips as lpips_pkg

        # Initialize LPIPS model
        loss_fn = lpips_pkg.LPIPS(net=net)

        # Convert to tensor format [B, C, H, W], range [-1, 1]
        def to_tensor(img):
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            img = img * 2 - 1  # [0, 1] -> [-1, 1]
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            return torch.from_numpy(img).unsqueeze(0).float()

        tensor_a = to_tensor(img_a)
        tensor_b = to_tensor(img_b)

        with torch.no_grad():
            dist = loss_fn(tensor_a, tensor_b)

        return dist.item()

    except ImportError:
        raise ImportError("LPIPS requires: pip install lpips")
