"""Five-input network, preserving the original state-dictionary key names.

Architecture transcribed from cell 1 (zero-based) of
1-M81-mlp-auto-train-add-e.ipynb. This module does not train a new model.
"""

import numpy as np
from torch import nn

from .physics import AGE_GYR, G_COSMO


def build_features(data):
    """Preserve the notebook's calculation order and final float32 cast."""
    n, m, sigma, vmean = [np.asarray(data[k]) for k in ("n_subs", "tme_masses", "sigma_v", "v_means")]
    if any(x.ndim != 1 or len(x) != len(n) for x in (n, m, sigma, vmean)):
        raise ValueError("feature columns must be aligned 1D arrays")
    if not all(np.isfinite(x).all() for x in (n, m, sigma, vmean)):
        raise ValueError("features must be finite")
    if np.any(n < 1) or np.any(n != np.floor(n)) or np.any(m <= 0) or np.any(sigma < 0):
        raise ValueError("invalid tracer counts, masses or dispersions")
    r0 = ((8.0 * G_COSMO * m * AGE_GYR**2) / np.pi**2)**(1 / 3)
    return np.vstack([np.log10(n), np.log10(r0), np.log10(m), sigma, np.abs(vmean)]).T.astype(np.float32)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
        )

    def forward(self, x):
        return x + self.block(x)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(5, 256), nn.LayerNorm(256), nn.GELU())
        self.layers = nn.Sequential(ResidualBlock(256), ResidualBlock(256), ResidualBlock(256))
        self.output_proj = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.output_proj(self.layers(self.input_proj(x)))
