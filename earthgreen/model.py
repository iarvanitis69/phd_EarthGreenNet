"""Differentiable operators and the mean objective in the supplied diagram."""
import math

import torch
from torch import nn


class EarthGreenNet(nn.Module):
    def __init__(self, s_min, s_max, s_ref, edges):
        super().__init__()
        lower, upper, reference = [torch.as_tensor(x, dtype=torch.float64) for x in
                                   (s_min, s_max, s_ref)]
        if lower.ndim != 1 or lower.numel() == 0 or not (lower.shape == upper.shape == reference.shape):
            raise ValueError('Slowness profiles must be nonempty vectors of equal shape.')
        if not all(torch.isfinite(x).all() for x in (lower, upper, reference)):
            raise ValueError('Slowness profiles must be finite.')
        if not ((lower > 0).all() and (upper > lower).all()):
            raise ValueError('Require 0 < S_min < S_max, in s/km.')
        ratio = (reference - lower) / (upper - lower)
        if not ((ratio > 0).all() and (ratio < 1).all()):
            raise ValueError('S_ref must lie strictly inside the bounds for logit initialization.')
        self.a = nn.Parameter(torch.logit(ratio))
        self.register_buffer('s_min', lower)
        self.register_buffer('s_max', upper)
        self.register_buffer('s_ref', reference)
        edges = torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2)
        if edges.numel() and (edges.min() < 0 or edges.max() >= lower.numel()):
            raise ValueError('Neighbor index outside the voxel grid.')
        self.register_buffer('edges', edges)

    def slowness(self):
        return self.s_min + (self.s_max - self.s_min) * torch.sigmoid(self.a)

    def forward(self, voxel_indices, lengths_km, frequencies_hz):
        """One sparse ray: T=sum_k L_k S_k; G=exp(-i 2 pi f T)."""
        travel_time = (lengths_km * self.slowness()[voxel_indices]).sum()
        return torch.exp(-2j * math.pi * frequencies_hz * travel_time)

    def regularization(self, reduction='mean'):
        s = self.slowness()
        spatial = (s[self.edges[:, 0]] - s[self.edges[:, 1]]).square().sum()
        prior = (s - self.s_ref).square().sum()
        if reduction == 'mean':
            spatial = spatial / max(1, len(self.edges))
            prior = prior / self.a.numel()
        elif reduction != 'sum':
            raise ValueError('reduction must be mean or sum')
        return spatial, prior


def cross_loss(d1, d2, g1, g2, weights=None, reduction='mean'):
    residual = (d1 * g2 - d2 * g1).abs().square()
    if weights is not None:
        weights = torch.as_tensor(weights, dtype=residual.dtype, device=residual.device)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Weights must be finite and nonnegative.')
        residual = residual * weights
    if reduction == 'sum':
        return residual.sum()
    if reduction == 'mean':
        return residual.sum() / max(1, residual.numel())
    raise ValueError('reduction must be mean or sum')
