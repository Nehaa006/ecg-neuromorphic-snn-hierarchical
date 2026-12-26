"""Shared cascade decision rule for calibration, evaluation and the viewer."""
import torch


def decide(p1, p2, thresholds):
    """Return N/S/V/F labels. p2 contains scores for all supplied beats."""
    margins = thresholds.get('stage2_class_margins', {})
    offsets = p2.new_tensor([margins.get(k, 0.0) for k in ('S', 'V', 'F')])
    confidence, index = (p2 + offsets).max(dim=1)
    accepted = ((p1[:, 1] >= float(thresholds['stage1_threshold'])) &
                (confidence >= float(thresholds['stage2_conf_threshold'])))
    return torch.where(accepted, index + 1, torch.zeros_like(index))
