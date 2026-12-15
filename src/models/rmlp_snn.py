"""Recurrent temporal LIF classifier used by training and evaluation."""

import torch
from torch import nn

import config


class _FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane: torch.Tensor, threshold: float) -> torch.Tensor:
        ctx.save_for_backward(membrane - threshold)
        return (membrane >= threshold).to(membrane.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        distance, = ctx.saved_tensors
        scale = 10.0
        grad = grad_output / (scale * distance.abs() + 1.0).square()
        return grad, None


class RecurrentLIFSNN(nn.Module):
    """Recurrent MLP with explicit, differentiable LIF dynamics over time."""

    def __init__(self, in_features: int = config.INPUT_DIM, out_features: int = 4,
                 time_steps: int = 10, threshold: float = 1.0,
                 dropout_p: float = 0.4, proj_features: int = 64,
                 recurrent_features: int = 64, hidden_features: int = 32):
        super().__init__()
        if in_features < 1 or out_features < 1 or time_steps < 1:
            raise ValueError("feature, class, and time dimensions must be positive")
        self.time_steps = time_steps
        proj_neurons = proj_features
        recurrent_neurons = recurrent_features
        hidden_neurons = hidden_features
        self.beta = config.LIF_BETA
        self.threshold = config.LIF_THRESHOLD if threshold == 1.0 else threshold
        self.num_classes = out_features
        self.dropout = nn.Dropout(p=dropout_p)
        self.in_proj = nn.Linear(in_features, proj_neurons)
        self.rec_layer = nn.Linear(
            proj_neurons + recurrent_neurons,
            recurrent_neurons,
        )
        self.hidden_layer = nn.Linear(recurrent_neurons, hidden_neurons)
        self.output_layer = nn.Linear(hidden_neurons, out_features)

    def forward(self, x: torch.Tensor, return_activity: bool = False):
        if x.ndim == 2:
            x = x.unsqueeze(1).expand(-1, self.time_steps, -1)
        elif x.ndim != 3:
            raise ValueError("Input must have shape (batch, features) or (batch, time, features)")
        if x.shape[-1] != self.in_proj.in_features:
            raise ValueError(f"Expected {self.in_proj.in_features} features, got {x.shape[-1]}")
        if x.shape[1] < self.time_steps:
            x = x[:, -1:, :].expand(-1, self.time_steps, -1)
        elif x.shape[1] > self.time_steps:
            x = x[:, :self.time_steps, :]

        batch = x.shape[0]
        mem_rec = x.new_zeros(batch, self.rec_layer.out_features)
        mem_hidden = x.new_zeros(batch, self.hidden_layer.out_features)
        spk_rec = x.new_zeros(batch, self.rec_layer.out_features)
        logits = x.new_zeros(batch, self.output_layer.out_features)
        spike_rates = []
        recurrent_rates = []
        hidden_rates = []

        for t in range(self.time_steps):
            projected = self.dropout(self.in_proj(x[:, t, :]))
            recurrent_input = torch.cat((projected, self.dropout(spk_rec)), dim=1)
            rec_current = self.rec_layer(recurrent_input)
            mem_rec = self.beta * mem_rec + rec_current
            spk_rec = _FastSigmoidSpike.apply(mem_rec, self.threshold)
            mem_rec = mem_rec * (1.0 - spk_rec)

            hidden_current = self.hidden_layer(spk_rec)
            mem_hidden = self.beta * mem_hidden + hidden_current
            spk_hidden = _FastSigmoidSpike.apply(mem_hidden, self.threshold)
            mem_hidden = mem_hidden * (1.0 - spk_hidden)
            logits = logits + self.output_layer(self.dropout(mem_hidden))
            spike_rates.append(torch.cat((spk_rec, spk_hidden), dim=1).mean())
            recurrent_rates.append(spk_rec.mean())
            hidden_rates.append(spk_hidden.mean())

        output = (logits / self.time_steps, torch.stack(spike_rates).mean())
        if return_activity:
            output += ({"recurrent": torch.stack(recurrent_rates), "hidden": torch.stack(hidden_rates)},)
        return output


# Existing scripts can keep importing this name; there is one implementation.
RecurrentMLPSNN = RecurrentLIFSNN
