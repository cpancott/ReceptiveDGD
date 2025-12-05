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
        if not torch.is_tensor(weights_0):
            weights_0 = torch.tensor(weights_0, dtype=y_pred.dtype, device=y_pred.device)
        else:
            weights_0 = weights_0.to(device=y_pred.device, dtype=y_pred.dtype)
        if not torch.is_tensor(weights_1):
            weights_1 = torch.tensor(weights_1, dtype=y_pred.dtype, device=y_pred.device)
        else:
            weights_1 = weights_1.to(device=y_pred.device, dtype=y_pred.dtype)

        targets = y_true.to(dtype=y_pred.dtype)
        per_element_weights = weights_0 * (1 - targets) + weights_1 * targets
        return nn.functional.binary_cross_entropy_with_logits(
            y_pred,
            targets,
            weight=per_element_weights,
            reduction=self.reduction,
        )


class Weighted_CrossEntropyLoss(nn.Module):
    """Cross-entropy for categorical logits with optional class weights."""

    def __init__(self, weights=None, reduction='sum'):
        super().__init__()
        self.weights = weights
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        logits = y_pred.permute(0, 2, 1)
        weight = self.weights
        if weight is not None and not torch.is_tensor(weight):
            weight = torch.tensor(weight, dtype=y_pred.dtype, device=y_pred.device)
        elif weight is not None:
            weight = weight.to(device=y_pred.device, dtype=y_pred.dtype)
        return F.cross_entropy(logits, y_true, weight=weight, reduction=self.reduction)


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


def _split_binary_weights(class_weights):
    if class_weights is None:
        return None, None
    if isinstance(class_weights, dict):
        weights_0 = class_weights.get('weights_0')
        weights_0 = class_weights.get('class_0', weights_0)
        weights_0 = class_weights.get(0, weights_0)
        weights_0 = class_weights.get('0', weights_0)
        weights_1 = class_weights.get('weights_1')
        weights_1 = class_weights.get('class_1', weights_1)
        weights_1 = class_weights.get(1, weights_1)
        weights_1 = class_weights.get('1', weights_1)
        return weights_0, weights_1
    if isinstance(class_weights, (list, tuple)):
        if len(class_weights) == 2:
            return class_weights[0], class_weights[1]
        if len(class_weights) == 1:
            return None, class_weights[0]
    if torch.is_tensor(class_weights) and class_weights.numel() >= 2:
        return class_weights[0].item(), class_weights[1].item()
    return None, class_weights


def _prepare_categorical_weights(class_weights, n_classes):
    if class_weights is None:
        return None
    weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
    if weight_tensor.numel() != n_classes:
        raise ValueError(f'Expected {n_classes} class weights, got {weight_tensor.numel()} elements.')
    return weight_tensor


def get_recon_loss(data_type: str, n_classes: int, class_weights=None, override: str = ''):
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
    target = {
        'weighted_bce': 'binary',
        'cross_entropy': 'categorical',
        'mse': 'continuous',
    }.get(name, data_type)

    if target == 'binary':
        weights_0, weights_1 = _split_binary_weights(class_weights)
        return WeightedBCELoss(weights_0=weights_0, weights_1=weights_1)
    if target == 'categorical':
        weights = _prepare_categorical_weights(class_weights, n_classes)
        return Weighted_CrossEntropyLoss(weights=weights)
    if target == 'continuous':
        return ContinuousMSELoss(reduction='sum')

    raise ValueError(f'Unknown loss target type: {target}')


__all__ = [
    'WeightedBCELoss',
    'Weighted_CrossEntropyLoss',
    'ContinuousMSELoss',
    'KL_Loss',
    'get_recon_loss',
]
