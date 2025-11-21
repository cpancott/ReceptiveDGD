import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with per-class weighting, preserves legacy behaviour."""

    def __init__(self, weights_0=None, weights_1=None, reduction='sum'):
        super().__init__()
        self.weights_0 = weights_0
        self.weights_1 = weights_1
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        weights_0 = 1 if self.weights_0 is None else self.weights_0
        weights_1 = 1 if self.weights_1 is None else self.weights_1
        bce_loss = nn.functional.binary_cross_entropy_with_logits(y_pred, y_true, reduction=self.reduction)
        weights = weights_0 * (1 - y_true) + weights_1 * y_true
        weighted_loss = weights * bce_loss
        if self.reduction == 'sum':
            return weighted_loss.sum()
        if self.reduction == 'mean':
            return weighted_loss.mean()
        return weighted_loss


class Weighted_CrossEntropyLoss(nn.Module):
    """Cross-entropy for categorical logits with optional class weights."""

    def __init__(self, weights=None, reduction='sum'):
        super().__init__()
        self.weights = weights
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        logits = y_pred.permute(0, 2, 1)
        return F.cross_entropy(logits, y_true, weight=self.weights, reduction=self.reduction)


class ContinuousMSELoss(nn.Module):
    """Standard MSE loss with configurable reduction."""

    def __init__(self, reduction='sum'):
        super().__init__()
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        return F.mse_loss(y_pred, y_true, reduction=self.reduction)


def KL_Loss(_, __, mu, logvar, beta=1.0):
    """Classical KL divergence term scaled by beta."""

    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return beta * kl_loss


def get_recon_loss(data_type: str, n_classes: int, weights_1: float = 1.0, override: str = ''):
    """
    Select reconstruction loss object based on data_type or explicit override.
    Behaviours preserved:
    - binary: WeightedBCELoss on logits (no sigmoid outside)
    - categorical: Weighted_CrossEntropyLoss on logits (no softmax outside)
    - continuous: MSE (sum reduction) without weighting
    Override mapping:
      weighted_bce -> binary BCE
      cross_entropy -> categorical CE
      mse -> continuous MSE
    """
    name = override.strip().lower() if override else ''
    if name == 'weighted_bce':
        return WeightedBCELoss(weights_0=1, weights_1=weights_1)
    if name == 'cross_entropy':
        return Weighted_CrossEntropyLoss(weights=None)
    if name == 'mse':
        return ContinuousMSELoss(reduction='sum')

    # Auto-selection by data_type
    if data_type == 'binary':
        return WeightedBCELoss(weights_0=1, weights_1=weights_1)
    if data_type == 'categorical':
        return Weighted_CrossEntropyLoss(weights=None)
    # continuous
    return ContinuousMSELoss(reduction='sum')


__all__ = [
    'WeightedBCELoss',
    'Weighted_CrossEntropyLoss',
    'ContinuousMSELoss',
    'KL_Loss',
    'get_recon_loss',
]
