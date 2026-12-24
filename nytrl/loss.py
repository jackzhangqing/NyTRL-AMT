"""Masked MSE and multiscale structural similarity for one-dimensional traces."""
import torch
from torch.nn import functional as F

EXPONENTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _check_pair(a, b):
    if a.shape != b.shape or a.ndim != 3 or a.size(1) != 1:
        raise ValueError("Expected paired (batch, 1, samples) tensors.")


def ms_ssim(a: torch.Tensor, b: torch.Tensor, *, rescale=False) -> torch.Tensor:
    """Return Q for each window. The four detector scales play no role here."""
    _check_pair(a, b)
    if a.size(-1) < 7 * 2 ** (len(EXPONENTS) - 1):
        raise ValueError("A five-level comparison requires at least 112 samples.")
    t = torch.arange(-3, 4, device=a.device, dtype=a.dtype)
    kernel = torch.softmax(-0.5 * (t / 1.5).square(), dim=0).view(1, 1, 7)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    q = a.new_ones(a.size(0))
    for j, alpha in enumerate(EXPONENTS):
        # Each channel of the concatenated batch uses the same valid Gaussian filter.
        moments = torch.cat((a, b, a.square(), b.square(), a * b), dim=0)
        ma, mb, aa, bb, ab = F.conv1d(moments, kernel).chunk(5, dim=0)
        va, vb = aa - ma.square(), bb - mb.square()
        cov = ab - ma * mb
        cs = (2 * cov + c2) / (va + vb + c2).clamp_min(c2)
        last = j == len(EXPONENTS) - 1
        if last:
            luminance = (2 * ma * mb + c1) / (ma.square() + mb.square() + c1)
            cs = luminance * cs
        coefficient = cs.mean(dim=(1, 2))
        if rescale:
            # Optional convention in the source utility, before fractional powers.
            coefficient = (coefficient + 1) / 2
        # Non-positive terms contribute zero with a finite derivative at zero.
        safe = torch.where(coefficient > 0, coefficient, torch.ones_like(coefficient))
        q = q * torch.where(coefficient > 0, safe.clamp_max(1).pow(alpha), 0.)
        if not last:
            a, b = F.avg_pool1d(a, 2), F.avg_pool1d(b, 2)
    return q


def masked_loss(prediction: torch.Tensor, observation: torch.Tensor, mask: torch.Tensor,
                lambda1=1.0, lambda2=1.0, *, rescale=False) -> torch.Tensor:
    """Use the same observation as input and target. Average over the full window."""
    _check_pair(observation, prediction)
    _check_pair(observation, mask)
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("The interference mask must be binary.")
    target = observation * mask
    estimate = prediction * mask
    mse = (estimate - target).square().mean(dim=(1, 2))
    q = ms_ssim(target, estimate, rescale=rescale)
    return (lambda1 * mse + lambda2 * (1 - q)).mean()
