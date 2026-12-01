"""Check synchronized five-input artifacts without rerunning training.

python -m halo_mass.reproduce ../batch/2D-NEW --output outputs/reproduction
The historical 'test' split also served early stopping; it is called holdout
here. This is inference reproducibility, not a fresh generalization experiment.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re

import numpy as np
import torch

from .model import MLP, build_features
from .physics import G_DYN, FEATURE_NAMES


def metrics(log_true, log_pred):
    residual = log_pred - log_true
    return {
        "rmse_dex": float(np.sqrt(np.mean(residual**2))),
        "bias_dex": float(np.mean(residual)),
        "std_dex": float(np.std(residual)),
        "mae_dex": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.sum(residual**2) / np.sum((log_true - np.mean(log_true))**2)),
    }


def compare(n, source):
    paths = [source / f"halo_features_2D_{n}-shape.npz",
             source / f"mlp_pme_model_2D_add_e_orb_e2.{n}.pt",
             source / f"scaler_and_model_2D_add_e_orb_e2.{n}.npz"]
    # Object-valued feature_names is deliberately not deserialized. Its stale
    # seven-name metadata is not used to construct the five numerical inputs.
    with np.load(paths[0], allow_pickle=False) as data, np.load(paths[2], allow_pickle=False) as saved:
        x = build_features(data)
        ids = data["halo_ids"]
        idx = saved["test_idx"]
        if ids.shape != (len(x),) or idx.ndim != 1 or idx.dtype.kind not in "iu":
            raise ValueError(f"N={n}: invalid ID/index arrays")
        if len(idx) == 0 or len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= len(x)):
            raise ValueError(f"N={n}: invalid holdout indices")
        mean, std = saved["X_mean"], saved["X_std_safe"]
        if mean.shape != (5,) or std.shape != (5,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError(f"N={n}: scaler must contain five finite means and positive scales")
        state = torch.load(paths[1], map_location="cpu", weights_only=True)
        if tuple(state["input_proj.0.weight"].shape) != (256, 5):
            raise ValueError(f"N={n}: checkpoint is not the expected five-input model")
        model = MLP()
        model.load_state_dict(state, strict=True)
        model.eval()
        x_eval = np.ascontiguousarray(((x - mean) / std)[idx], dtype=np.float32)
        with torch.inference_mode():
            # The notebook evaluates the entire holdout in one forward pass.
            predicted = model(torch.from_numpy(x_eval)).numpy().ravel()
        true_mass = data["true_masses"]
        if true_mass.shape != (len(x),) or not np.isfinite(true_mass).all() or np.any(true_mass <= 0):
            raise ValueError(f"N={n}: invalid reference masses")
        log_true = np.log10(true_mass[idx])
        log_pme = np.log10(data["tme_masses"][idx])
        log_corr = log_pme + predicted
        before, after = metrics(log_true, log_pme), metrics(log_true, log_corr)
        train_mask = np.ones(len(x), dtype=bool)
        train_mask[idx] = False
        shuffle_idx = np.arange(len(x))
        np.random.RandomState(42).shuffle(shuffle_idx)
        expected_idx = shuffle_idx[int(0.8 * len(x)):]
        recomputed_std = x.std(axis=0)
        recomputed_std = np.where(recomputed_std < 1e-6, 1.0, recomputed_std)
        max_prediction_diff = float(np.max(np.abs(predicted - saved["delta_pred"])))
        checks = {
            "all_rows_have_expected_tracer_count": bool(np.all(data["n_subs"] == n)),
            "holdout_ids_match_saved_ids": bool(np.array_equal(ids[idx], saved["halo_ids_test"])),
            "holdout_indices_match_seed42_80_20": bool(np.array_equal(idx, expected_idx)),
            "scaler_matches_all_row_mean": bool(np.allclose(mean, x.mean(axis=0), rtol=1e-6, atol=1e-6)),
            "scaler_matches_all_row_std": bool(np.allclose(std, recomputed_std, rtol=1e-6, atol=1e-6)),
            "log_true_matches_saved": bool(np.allclose(log_true, saved["log_M_true"], rtol=0, atol=1e-10)),
            "log_pme_matches_saved": bool(np.allclose(log_pme, saved["log_M_pme"], rtol=0, atol=1e-10)),
            "predictions_match_saved_at_1e_5_dex": bool(np.allclose(predicted, saved["delta_pred"], rtol=0, atol=1e-5)),
            "rmse_matches_saved_at_1e_6_dex": bool(abs(after["rmse_dex"] - float(saved["rmse_after"][0])) < 1e-6),
        }
        repeated_ids = int(len(ids) - len(np.unique(ids)))
        shared_ids = int(len(np.intersect1d(ids[train_mask], ids[idx])))
        # Verify the estimator from the stored per-tracer quantities (Mpc/km/s).
        r, v = data["R_proj"].astype(np.float64), data["v_los"].astype(np.float64)
        if r.shape != (len(x), n) or v.shape != r.shape or not np.isfinite(r).all() or not np.isfinite(v).all() or np.any(r < 0):
            raise ValueError(f"N={n}: invalid per-tracer positions or velocities")
        rebuilt_mass = 16 / (np.pi * G_DYN * n) * np.sum(v**2 * r, axis=1)
        mass_error = float(np.max(np.abs(rebuilt_mass / data["tme_masses"] - 1)))
        checks["pme_matches_tracer_arrays_at_rtol_1e_5"] = mass_error < 1e-5
        result = {
            "n_tracers": n, "n_rows": len(x), "n_holdout": len(idx),
            "input_dimensions": 5, "feature_names": list(FEATURE_NAMES),
            "duplicate_id_rows": repeated_ids, "shared_train_holdout_halo_ids": shared_ids,
            "checks": checks, "max_abs_delta_prediction_difference_dex": max_prediction_diff,
            "max_relative_pme_reconstruction_error": mass_error,
            "before": before, "after": after,
            "rmse_reduction_percent": 100 * (1 - after["rmse_dex"] / before["rmse_dex"]),
            "source_files": [{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
        }
        return result, (log_true, log_pme, log_corr)


def plot_results(results, arrays, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = [r["n_tracers"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for key, label, color in [("before", "PME", "#62758c"), ("after", "Five-input MLP", "#237a63")]:
        axes[0].plot(counts, [r[key]["rmse_dex"] for r in results], "o-", label=label, color=color)
    axes[0].set(xlabel="Number of tracers", ylabel="RMSE in log mass [dex]")
    axes[0].legend(frameon=False)
    chosen = 10 if 10 in arrays else counts[0]
    truth, pme, corr = arrays[chosen]
    bins = np.linspace(min((pme - truth).min(), (corr - truth).min()),
                       max((pme - truth).max(), (corr - truth).max()), 60)
    axes[1].hist(pme - truth, bins=bins, histtype="step", label="PME", color="#62758c", density=True)
    axes[1].hist(corr - truth, bins=bins, histtype="step", label="Five-input MLP", color="#237a63", density=True)
    axes[1].set(xlabel="log10(M_est / M_true) [dex]", ylabel="Probability density", title=f"N={chosen}; {len(truth):,} holdout rows")
    axes[1].legend(frameon=False)
    fig.suptitle("Recovered checkpoint inference on the historical holdout")
    fig.supxlabel("This split also served early stopping; no new independent test.", fontsize=9)
    fig.savefig(output / "checkpoint_reproduction.png", dpi=180)
    fig.savefig(output / "checkpoint_reproduction.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--counts", nargs="+", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs/reproduction"))
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents:
        parser.error("output must be outside the source directory")
    counts = args.counts or sorted(int(re.fullmatch(r"halo_features_2D_(\d+)-shape.npz", p.name)[1])
                                  for p in source.glob("halo_features_2D_*-shape.npz")
                                  if re.fullmatch(r"halo_features_2D_(\d+)-shape.npz", p.name))
    if not counts:
        parser.error("no feature files found")
    torch.set_num_threads(4)
    results, arrays = [], {}
    for n in counts:
        result, values = compare(n, source)
        results.append(result)
        arrays[n] = values
        passed = all(result["checks"].values())
        print(f"N={n:2d}: RMSE {result['before']['rmse_dex']:.6f} -> {result['after']['rmse_dex']:.6f}; checks={passed}; shared IDs={result['shared_train_holdout_halo_ids']}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "Checkpoint inference reproduced on historical early-stopping holdout; no retraining or independent test.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
        "numerical_tolerances": {"delta_predictions_dex": 1e-5, "rmse_dex": 1e-6},
        "results": results,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n_tracers", "n_holdout", "rmse_pme_dex", "rmse_mlp_dex", "reduction_percent", "shared_train_holdout_ids", "all_checks_pass"])
        for r in results:
            writer.writerow([r["n_tracers"], r["n_holdout"], r["before"]["rmse_dex"], r["after"]["rmse_dex"], r["rmse_reduction_percent"], r["shared_train_holdout_halo_ids"], all(r["checks"].values())])
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    plot_results(results, arrays, output)
    if not all(all(r["checks"].values()) for r in results):
        parser.exit(1, "One or more numerical/source checks failed; inspect report.json.\n")


if __name__ == "__main__":
    main()
