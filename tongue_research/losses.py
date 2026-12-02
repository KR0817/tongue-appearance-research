# SPDX-License-Identifier: AGPL-3.0-only
"""Masked losses adapted from the original research; see SOURCE_PROVENANCE.json."""
import numpy as np
import torch
from torch.nn import functional as F


def weighted_masked_asl(logits, target, mask, weights, gamma_negative=4.,
                        gamma_positive=0., negative_clip=.05):
    if logits.shape != target.shape or logits.shape != mask.shape:
        raise ValueError('MASKED_LOSS_SHAPE_MISMATCH')
    if not torch.isfinite(logits).all() or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError('INVALID_LOGITS_OR_MASK')
    observed = mask.bool()
    if not observed.any():
        return logits.sum() * 0.
    if not torch.isfinite(target[observed]).all() or not torch.all(
            (target[observed] == 0) | (target[observed] == 1)):
        raise ValueError('INVALID_OBSERVED_TARGET')
    safe = torch.where(observed, target, torch.zeros_like(target)).float()
    x = logits.float()
    positive = x.sigmoid()
    negative = (1. - positive + negative_clip).clamp(max=1.)
    positive_log = F.logsigmoid(x)
    negative_log = (F.logsigmoid(-x) if negative_clip == 0 else
                    negative.clamp(min=1e-8).log())
    with torch.no_grad():
        focus = (1. - positive * safe - negative * (1. - safe)).clamp(min=0.)
        focus = focus.pow(gamma_positive * safe + gamma_negative * (1. - safe))
    loss = -(safe * weights * positive_log + (1. - safe) * negative_log) * focus
    return torch.where(observed, loss, torch.zeros_like(loss)).sum() / observed.sum()


def masked_bce(logits, target, mask, weights):
    """Unobserved targets have exactly zero contribution and output gradient."""
    if logits.shape != target.shape or logits.shape != mask.shape:
        raise ValueError('MASKED_LOSS_SHAPE_MISMATCH')
    if not torch.isfinite(logits).all() or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError('INVALID_LOGITS_OR_MASK')
    observed = mask.bool()
    if not observed.any():
        return logits.sum() * 0.
    if not torch.isfinite(target[observed]).all() or not torch.all(
            (target[observed] == 0) | (target[observed] == 1)):
        raise ValueError('INVALID_OBSERVED_TARGET')
    safe = torch.where(observed, target, torch.zeros_like(target))
    loss = F.binary_cross_entropy_with_logits(logits, safe, pos_weight=weights, reduction='none')
    return torch.where(observed, loss, torch.zeros_like(loss)).sum() / observed.sum()


def positive_weights(y, mask):
    observed = mask.astype(bool)
    safe = np.where(observed, y, 0.)
    if not np.isin(y[observed], [0, 1]).all():
        raise ValueError('OBSERVED_TARGET_INVALID')
    pos = safe.sum(0)
    neg = observed.sum(0) - pos
    result = np.minimum(np.sqrt(neg / np.maximum(pos, 1)), 5.)
    result[(neg == 0) | (observed.sum(0) == 0)] = 1.
    return result.astype(np.float32)
