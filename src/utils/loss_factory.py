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


class Weighted_sampleBCELoss(nn.Module):
    """Binary cross-entropy with per-sample weighting based on the number of ones."""

    def __init__(self, lambda_weight=0.2, reduction="sum"):
        super().__init__()
        self.lambda_weight = lambda_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        per_sample_loss = bce.sum(dim=1)  
        # mean of mutations
        s = targets.float().mean(dim=1)  
        # center and scale
        s_centered = (s - s.mean())
        s_scaled = torch.tanh(s_centered)
        #s_scaled = s_centered

        weight_per_sample = 1.0 + self.lambda_weight * s_scaled 
        weighted_loss = weight_per_sample * per_sample_loss

        if self.reduction == "mean":
            return weighted_loss.mean()
        elif self.reduction == "sum":
            return weighted_loss.sum()
        else:
            return weighted_loss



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


class BinomialN2Loss(nn.Module):
    """Binomial negative log-likelihood for diploid genotype counts x in {0,1,2}."""

    def __init__(self, reduction='sum'):
        super().__init__()
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        targets = y_true.to(dtype=y_pred.dtype)
        if torch.any(targets < 0) or torch.any(targets > 2):
            raise ValueError('BinomialN2Loss expects targets in [0, 2].')

        # -log p(x|logits) up to an additive constant independent of logits:
        # x * log(sigmoid(l)) + (2-x) * log(1-sigmoid(l)).
        nll = -(targets * F.logsigmoid(y_pred) + (2.0 - targets) * F.logsigmoid(-y_pred))

        if self.reduction == 'mean':
            return nll.mean()
        if self.reduction == 'sum':
            return nll.sum()
        return nll


def KL_Loss(_, __, mu, logvar):
    """Classical KL divergence term without beta scaling."""

    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return kl_loss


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


def get_recon_loss(data_type: str, n_classes: int, class_weights=None, override: str = '',sample_weights=None):
    """
    Select reconstruction loss object based on data_type or explicit override.
    Behaviours preserved:
    - binary: WeightedBCELoss on logits (no sigmoid outside)
    - categorical: Weighted_CrossEntropyLoss on logits (no softmax outside)
    - continuous: MSE (sum reduction) without weighting
        - 1kpg: Binomial(n=2) loss on logits for targets in {0,1,2}
    Override mapping:
      weighted_bce -> binary BCE
      cross_entropy -> categorical CE
      mse -> continuous MSE
            binomial_n2 -> 1kpg binomial loss
    """
    name = override.strip().lower() if override else ''
    target = {
        'weighted_bce': 'binary',
        'cross_entropy': 'categorical',
        'mse': 'continuous',
                'binomial_n2': '1kpg',
    }.get(name, data_type)

    if target == '1kpg_continuous':
        target = 'continuous'

    if target == 'binary':
        if sample_weights is not None:
            return Weighted_sampleBCELoss(lambda_weight=0.2)
        else:
            weights_0, weights_1 = _split_binary_weights(class_weights)
            return WeightedBCELoss(weights_0=weights_0, weights_1=weights_1)
    if target == 'categorical':
        weights = _prepare_categorical_weights(class_weights, n_classes)
        return Weighted_CrossEntropyLoss(weights=weights)
    if target == 'continuous':
        return ContinuousMSELoss(reduction='sum')
    if target == '1kpg':
        return BinomialN2Loss(reduction='sum')

    raise ValueError(f'Unknown loss target type: {target}')


__all__ = [
    'WeightedBCELoss',
    'Weighted_sampleBCELoss',
    'Weighted_CrossEntropyLoss',
    'ContinuousMSELoss',
    'BinomialN2Loss',
    'KL_Loss',
    'get_recon_loss',
]
