"""Notebook conventions, with explicit units and input checks.

Source: 1-M81-all-tracers-mass.ipynb and the five-input sections of
1-M81-mlp-auto-train[-add-e].ipynb. This module does not select tracers.
"""

import math
from statistics import fmean

G_DYN = 4.302e-9  # Mpc (km/s)^2 / Msun
G_COSMO = 4.498638185699749e-15  # Mpc^3 / (Msun Gyr^2)
AGE_GYR = 13.8
FEATURE_NAMES = (
    "log10_n_tracers",
    "log10_r0_pme_mpc",
    "log10_mass_pme_msun",
    "sigma_v_kms",
    "abs_mean_v_kms",
)


def features(n_tracers, mass_pme_msun, sigma_v_kms, mean_v_kms):
    """Return the unstandardized five inputs, in training order.

    R0 is derived from PME mass, not from true mass. The last feature is the
    absolute value of the scalar mean LOS velocity, not a 3D vector norm.
    """
    if not math.isfinite(n_tracers) or n_tracers < 1 or int(n_tracers) != n_tracers:
        raise ValueError("n_tracers must be a positive integer")
    if not math.isfinite(mass_pme_msun) or mass_pme_msun <= 0:
        raise ValueError("mass_pme_msun must be positive and finite")
    if not math.isfinite(sigma_v_kms) or sigma_v_kms < 0:
        raise ValueError("sigma_v_kms must be nonnegative and finite")
    if not math.isfinite(mean_v_kms):
        raise ValueError("mean_v_kms must be finite")
    r0 = (8 * G_COSMO * mass_pme_msun * AGE_GYR**2 / math.pi**2) ** (1 / 3)
    return (
        math.log10(n_tracers), math.log10(r0), math.log10(mass_pme_msun),
        sigma_v_kms, abs(mean_v_kms),
    )


def estimate(projected_radii_kpc, host_relative_velocities_kms):
    """Compute M = 16/(pi G N) sum(v_los^2 R_proj).

    The coefficient and velocity convention match these notebooks. Velocities
    must already be relative to the host. The mass calculation does not remove
    the tracer sample mean; sigma_v uses the population variance (ddof=0).
    """
    radii = [float(r) for r in projected_radii_kpc]
    velocities = [float(v) for v in host_relative_velocities_kms]
    if not radii or len(radii) != len(velocities):
        raise ValueError("radii and velocities must have equal, nonzero length")
    if any(not math.isfinite(r) or r < 0 for r in radii):
        raise ValueError("projected radii must be nonnegative and finite")
    if any(not math.isfinite(v) for v in velocities):
        raise ValueError("velocities must be finite")
    n = len(radii)
    mass = 16 / (math.pi * G_DYN * n) * math.fsum(
        v * v * (r / 1000) for r, v in zip(radii, velocities)
    )
    mean_v = fmean(velocities)
    sigma_v = math.sqrt(fmean((v - mean_v) ** 2 for v in velocities))
    x = features(n, mass, sigma_v, mean_v)
    return {
        "n_tracers": n, "mass_pme_msun": mass,
        "mean_v_kms": mean_v, "sigma_v_kms": sigma_v,
        "feature_names": list(FEATURE_NAMES), "features": list(x),
    }
