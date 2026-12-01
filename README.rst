Neural corrections to projected halo-mass estimates
===================================================

Projected halo-mass estimation and inference with a residual neural network.

This repository implements a projected mass estimator (PME), its physical
input features, and inference with the original five-input residual MLP.
A small real simulation example includes everything needed to run a trained
N=10 checkpoint. Full cosmological simulation catalogs are not required.
This release covers checkpoint inference and diagnostics; it does not rerun
training or reproduce every analysis in the paper.

Quick start: trained model
--------------------------

Tested on Python 3.12, Linux, CPU. From the repository directory::

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements-ml.txt
    .venv/bin/python -m halo_mass.predict examples/ml_n10/features.csv --model examples/ml_n10/model.pt --scaler examples/ml_n10/scaler.json --check-expected

This predicts corrections for 256 simulation halos and checks agreement with
saved predictions to 1e-5 dex. Results are written to ``outputs/predictions.csv``.
The original checkpoint is bundled; its JSON scaler contains the unchanged
numerical scaling parameters. Source hashes and selected row indices are in
``examples/ml_n10/provenance.json``.

The four input columns in the CSV are ``n_tracers``, ``mass_pme_msun``,
``sigma_v_kms`` and ``mean_v_kms``. Derived quantities expand these to the
five-column network input described below. Halo IDs, true masses and expected
corrections are reference columns and are not passed to the model. The bundled
checkpoint requires exactly ten tracers per halo.

Quick start: estimator only
---------------------------

The estimator and baseline diagnostics use only the Python standard library
(Python 3.10 or later)::

    python3 -m halo_mass estimate examples/toy_tracers.csv
    mkdir -p outputs
    python3 -m halo_mass diagnose data/mass_pairs_sample.csv --svg outputs/pme_sample.svg
    python3 -m unittest discover -s tests -v

``toy_tracers.csv`` contains five invented tracers for a unit example, not a
measured galaxy system. The separate 512-row mass-pair sample contains real
historical derived estimates, with its own source hashes and row provenance.
It is a different sample from the N=10 checkpoint example.

Physical conventions
--------------------

The projected estimator is::

    M_PME = 16 / (pi * G_dyn * N) * sum(v_los**2 * R_proj)
    G_dyn = 4.302e-9 Mpc (km/s)^2 / Msun

The tracer CSV for ``estimate`` supplies projected radii in kpc and host-relative
LOS velocities in km/s. Radii are converted to Mpc internally. The estimator
retains the sample velocity mean; sigma_v uses the population variance (ddof=0).

The checkpoint inputs, in order, are:

1. log10(N)
2. log10(R0_PME / Mpc)
3. log10(M_PME / Msun)
4. sigma_v / (km/s)
5. abs(mean(v_los)) / (km/s)

R0_PME = (8 G_cosmo M_PME t_U^2 / pi^2)^(1/3), with t_U = 13.8 Gyr and
G_cosmo = 4.498638185699749e-15 Mpc^3 / (Msun Gyr^2). At fixed age,
log10(R0_PME) is an affine function of log10(M_PME).

Each network is trained for a fixed N. The constant log10(N) column is retained
for implementation consistency; the remaining four features vary across halos.
This explains the paper's four-feature description and the checkpoint's five
input columns. The predicted quantity is delta = log10(M_true / M_PME), so
log10(M_corrected) = log10(M_PME) + delta.

Recovered checkpoint results
----------------------------

Inference was checked for ten original checkpoints, N=5,10,...,50. Predictions
agree with the original saved arrays within 1e-5 dex; the largest difference
was 5.74e-7 dex. The historical holdout RMSE decreases from 0.2821 to 0.2170 dex
at N=5 and from 0.1613 to 0.0901 dex at N=50. Metrics are in
``results/reproduced_metrics.csv``.

.. image:: results/checkpoint_reproduction.png
   :alt: Recovered PME and MLP errors across tracer counts, and N=10 residual distributions.

These are historical holdout scores. The original scaling statistics used all
rows, and the same holdout also served early stopping. The included example
checks inference reproducibility; it is not a new independent test.
See `validation notes <docs/validation.rst>`_ for scope and comparison with the paper.

Checking a complete artifact directory
--------------------------------------

With a matching external directory containing the original feature NPZ files,
checkpoint PT files and scaler/result NPZ files::

    .venv/bin/python -m halo_mass.reproduce /path/to/2D-NEW --output outputs/reproduction

Use ``--counts 10`` to check one model. This command checks saved predictions,
PME reconstruction, halo IDs and split indices, and writes JSON, CSV and
PNG/SVG diagnostics. Raw simulations, the full derived feature tables and the
other nine checkpoints are kept outside this repository.
