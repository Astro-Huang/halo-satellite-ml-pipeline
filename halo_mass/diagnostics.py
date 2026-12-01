"""Diagnostics for supplied PME/true mass pairs; no ML predictions are made."""

import csv
import math
from pathlib import Path
from statistics import fmean


def read_pairs(path):
    """Read our CSV subset or the original two-column, commented-header TXT."""
    with Path(path).open(encoding="utf-8") as handle:
        if Path(path).suffix.lower() == ".csv":
            rows = ((r["mass_pme_msun"], r["mass_true_msun"])
                    for r in csv.DictReader(handle))
        else:
            rows = (line.split() for line in handle
                    if line.strip() and not line.lstrip().startswith("#"))
        result = []
        for i, row in enumerate(rows, 1):
            if len(row) != 2:
                raise ValueError(f"data row {i}: expected two masses")
            pme, true = map(float, row)
            if not all(math.isfinite(x) and x > 0 for x in (pme, true)):
                raise ValueError(f"data row {i}: masses must be positive and finite")
            result.append((pme, true))
    if not result:
        raise ValueError("mass table is empty")
    return result


def summarize(pairs):
    residuals = [math.log10(pme) - math.log10(true) for pme, true in pairs]
    bias = fmean(residuals)
    return {
        "n_pairs": len(residuals),
        "residual_definition": "log10(M_PME/M_true)",
        "bias_dex": bias,
        "mae_dex": fmean(abs(x) for x in residuals),
        "rmse_dex": math.sqrt(fmean(x * x for x in residuals)),
        "std_dex_ddof0": math.sqrt(fmean((x - bias)**2 for x in residuals)),
        "scope": "PME baseline on supplied rows; no held-out split or ML correction",
    }


def histogram_svg(pairs, path):
    """Draw all residuals using 40 bins spanning their full finite range."""
    residuals = [math.log10(pme) - math.log10(true) for pme, true in pairs]
    lo, hi = min(residuals), max(residuals)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    bins = [0] * 40
    for r in residuals:
        bins[min(39, int((r - lo) / (hi - lo) * 40))] += 1
    peak = max(bins)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480" viewBox="0 0 800 480">',
        '<rect width="800" height="480" fill="white"/>',
        '<g font-family="sans-serif" fill="#172a3a">',
        '<text x="70" y="32" font-size="20">PME baseline: supplied mass pairs</text>',
        f'<text x="70" y="55" font-size="13">{len(pairs):,} rows; no ML correction; no held-out split</text>',
    ]
    for i, count in enumerate(bins):
        height = 300 * count / peak
        out.append(f'<rect x="{70+i*17:.2f}" y="{380-height:.2f}" width="16" height="{height:.2f}" fill="#356c9b"/>')
    out.append('<path d="M70 80 V380 H750" fill="none" stroke="#172a3a"/>')
    for j in range(6):
        x = 70 + 680 * j / 5
        value = lo + (hi - lo) * j / 5
        out.append(f'<text x="{x:.2f}" y="405" text-anchor="middle" font-size="13">{value:.2f}</text>')
    for fraction in (0, 0.5, 1):
        y = 380 - 300 * fraction
        out.append(f'<text x="60" y="{y+4:.2f}" text-anchor="end" font-size="12">{peak*fraction:g}</text>')
    out.extend([
        '<text x="410" y="440" text-anchor="middle" font-size="16">log10(M_PME / M_true) [dex]</text>',
        '<text x="20" y="235" transform="rotate(-90 20 235)" text-anchor="middle" font-size="14">Count per bin</text>',
        '</g></svg>',
    ])
    Path(path).write_text("\n".join(out), encoding="utf-8")
