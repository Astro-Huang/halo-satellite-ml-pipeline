"""Run five-input checkpoint inference from a portable CSV and JSON scaler."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .model import MLP, build_features
from .physics import FEATURE_NAMES


def predict_rows(rows, scaler, checkpoint):
    if not rows:
        raise ValueError("input CSV is empty")
    if scaler["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("scaler feature order does not match the five-input definition")
    data = {
        key: np.array([float(r[column]) for r in rows], dtype=dtype)
        for key, column, dtype in [
            ("n_subs", "n_tracers", np.float64),
            ("tme_masses", "mass_pme_msun", np.float64),
            ("sigma_v", "sigma_v_kms", np.float32),
            ("v_means", "mean_v_kms", np.float32),
        ]
    }
    if not np.all(data["n_subs"] == scaler["n_tracers"]):
        raise ValueError("CSV tracer count must match the checkpoint's training count")
    x = build_features(data)
    mean = np.array(scaler["X_mean"], dtype=np.float32)
    std = np.array(scaler["X_std_safe"], dtype=np.float32)
    if mean.shape != (5,) or std.shape != (5,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("scaler requires five finite means and positive scales")
    model = MLP()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    with torch.inference_mode():
        delta = model(torch.from_numpy(np.ascontiguousarray((x - mean) / std))).numpy().ravel()
    log_corr = np.log10(data["tme_masses"]) + delta
    mass_corr = np.power(10.0, log_corr)
    if not np.isfinite(delta).all() or not np.isfinite(mass_corr).all():
        raise ValueError("model produced a non-finite prediction")
    return delta, log_corr, mass_corr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scaler", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--check-expected", action="store_true", help="compare against the CSV's saved delta column at 1e-5 dex")
    args = parser.parse_args()
    if args.output.resolve() in (args.csv.resolve(), args.model.resolve(), args.scaler.resolve()):
        parser.error("output must be separate from input artifacts")
    try:
        with args.csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        scaler = json.loads(args.scaler.read_text(encoding="utf-8"))
        torch.set_num_threads(4)
        delta, log_corr, mass_corr = predict_rows(rows, scaler, args.model)
        summary = {"n_predictions": len(rows), "n_tracers": scaler["n_tracers"]}
        if args.check_expected:
            expected = np.array([float(r["expected_delta_log10_mass"]) for r in rows])
            if not np.isfinite(expected).all():
                raise ValueError("expected deltas must be finite")
            summary["max_abs_difference_from_saved_dex"] = float(np.max(np.abs(delta - expected)))
            summary["matches_saved_at_1e_5_dex"] = bool(np.allclose(delta, expected, rtol=0, atol=1e-5))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["row_index", "delta_log10_mass", "log10_mass_corrected_msun", "mass_corrected_msun"])
            writer.writerows((i, float(d), float(l), float(m)) for i, (d, l, m) in enumerate(zip(delta, log_corr, mass_corr)))
        print(json.dumps(summary, indent=2, allow_nan=False))
        if summary.get("matches_saved_at_1e_5_dex") is False:
            parser.exit(1, "Predictions differ from saved values; inspect the checkpoint and scaler.\n")
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.exit(2, f"Input/model error: {error}\n")


if __name__ == "__main__":
    main()
