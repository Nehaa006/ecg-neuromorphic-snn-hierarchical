import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import config


def balanced_class_weights(targets, num_classes=None):
    """Return clipped inverse-frequency weights for the retained classes."""
    num_classes = config.NUM_CLASSES if num_classes is None else num_classes
    counts = torch.bincount(targets, minlength=num_classes).float()
    if torch.any(counts <= 0):
        raise ValueError(f"Every class needs samples, got {counts.tolist()}")
    weights = targets.numel() / (num_classes * counts.cpu().numpy())
    return torch.as_tensor(
        np.clip(weights, 0.2, 8.0),
        dtype=torch.float32,
    )


class WeightedFocalLoss(nn.Module):
    """Multi-class focal loss with per-target class weights."""

    def __init__(self, class_weights, gamma=1.5, class_priors=None, logit_adjustment_tau=0.0):
        super().__init__()
        weights = torch.as_tensor(class_weights, dtype=torch.float32)
        if weights.ndim != 1 or weights.numel() < 1:
            raise ValueError(
                "class_weights must contain at least one value"
            )
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.register_buffer("class_weights", weights)
        self.gamma = gamma
        if class_priors is None:
            class_priors = torch.ones_like(weights) / weights.numel()
        priors = torch.as_tensor(class_priors, dtype=torch.float32)
        if priors.shape != weights.shape or torch.any(priors <= 0):
            raise ValueError("class_priors must be positive and match class_weights")
        self.register_buffer("class_priors", priors / priors.sum())
        self.logit_adjustment_tau = float(logit_adjustment_tau)

    def forward(self, logits, targets):
        # Rare-class corrective convention: subtracting log priors increases
        # the effective score of classes with small train-set frequency.
        adjusted_logits = logits - self.logit_adjustment_tau * self.class_priors.to(logits.device).log()
        log_prob = F.log_softmax(adjusted_logits, dim=1)
        log_pt = log_prob.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_factor = (1.0 - pt).pow(self.gamma)
        return (
            self.class_weights.to(logits.device)[targets]
            * focal_factor
            * (-log_pt)
        ).mean()


class BinaryFocalLoss(nn.Module):
    """Binary focal loss with a positive-class weight."""

    def __init__(self, pos_weight=1.0, gamma=1.5):
        super().__init__()
        self.register_buffer(
            "pos_weight", torch.as_tensor(float(pos_weight), dtype=torch.float32)
        )
        self.gamma = gamma

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight.to(logits.device),
            reduction="none",
        )
        probabilities = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probabilities, 1 - probabilities)
        return ((1 - pt).pow(self.gamma) * bce).mean()


class NeuromorphicLoss(nn.Module):
    def __init__(self, class_weights=None, gamma=1.5):
        super(NeuromorphicLoss, self).__init__()
        if class_weights is None:
            class_weights = torch.ones(config.NUM_CLASSES)
        self.focal_loss = WeightedFocalLoss(class_weights, gamma=gamma)

    def forward(self, logits, targets, spike_record, model):
        # 1. Class-weighted focal classification loss
        clf_loss = self.focal_loss(logits, targets)

        # 2. Sparsity Loss (Target Firing Rate Regularization)
        if spike_record is not None:
            if isinstance(spike_record, torch.Tensor):
                avg_firing_rate = spike_record.mean()
            elif isinstance(spike_record, (list, tuple)) and len(spike_record) > 0:
                avg_firing_rate = torch.stack(spike_record).mean()
            else:
                avg_firing_rate = torch.tensor(0.0, device=logits.device)
            
            sparsity_loss = torch.square(avg_firing_rate - config.TARGET_FIRING_RATE)
        else:
            sparsity_loss = torch.tensor(0.0, device=logits.device)

        # 3. L1 Weight Decay Loss (Synaptic Pruning Encouragement)
        l1_loss = sum(torch.norm(p, 1) for p in model.parameters() if p.requires_grad)

        # Total Triple-Objective Loss
        total_loss = clf_loss + (config.LAMBDA_SPARSITY * sparsity_loss) + (config.LAMBDA_WEIGHT_DECAY * l1_loss)
        return total_loss
