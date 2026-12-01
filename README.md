# Halo mass estimation with a residual neural network

Projected halo-mass estimation and inference with a residual neural network.

[Full usage guide](README.rst)

The runnable example includes **256 simulation halos, the original N=10 checkpoint, and its scaler**. No full simulation download is needed. This release covers checkpoint inference and diagnostics.

## Run the checkpoint example

Tested with Python 3.12 on Linux, using CPU PyTorch:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ml.txt
.venv/bin/python -m halo_mass.predict examples/ml_n10/features.csv --model examples/ml_n10/model.pt --scaler examples/ml_n10/scaler.json --check-expected
```

Predictions are written to `outputs/predictions.csv` and checked against the original saved values to 1e-5 dex. True masses and expected predictions in the sample are reference columns; the model does not use them as inputs. Sample provenance and source hashes are included.

## Estimator and tests

The PME estimator and baseline diagnostics use only the Python standard library (Python 3.10+):

```bash
python3 -m halo_mass estimate examples/toy_tracers.csv
python3 -m unittest discover -s tests -v
```

The toy tracer file is explicitly synthetic. The separate mass-pair sample and the checkpoint example contain real derived simulation data. With the optional ML dependencies installed, all seven tests run; otherwise the two checkpoint tests are skipped.

## Recovered results and validation scope

Inference was checked for ten original models, N=5,10,...,50. The largest prediction difference from the saved arrays was 5.74e-7 dex. Historical RMSE improves from 0.2821 to 0.2170 dex for N=5, and from 0.1613 to 0.0901 dex for N=50.

![Recovered checkpoint results](results/checkpoint_reproduction.png)

The original holdout also served early stopping, and the original scaling statistics used all rows. These are historical holdout scores, not a new independent test. Each N-specific model intentionally retains a constant log N input; four other inputs vary across halos.

[Validation notes](docs/validation.rst) explain the scope and the small difference from the paper's Figure 4 annotations. EAGLE transfer, observed-galaxy applications, and training from raw simulations have not been independently rerun in this release.

## Original notebooks

The original notebooks remain available as historical workflow references. They require external data and may refer to a different training run from the bundled example:

- [TNG300 feature generation](01_tng300_pme_mass_estimation.ipynb.ipynb)
- [MLP training](02_mlp_training_on_tng_features.ipynb)
- [M81 inference using SQLite](03_Inference_on_M81_Satellites%20using_SQL_MLP.ipynb)

For the portable example, start with the commands above. The full guide also documents units, feature definitions and checking a complete external artifact directory.

## License

[MIT](LICENSE), retaining the repository's existing license.
