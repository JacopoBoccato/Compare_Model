# Compare_Model

Gaussian-mixture experiments for comparing FaderNetworks and RBMs.

## Workflow

1. Generate mixture parameters:

   ```bash
   sbatch jobs/generate_cov.sbatch
   ```

   This writes `artifacts/generated_data.npz` with:

   - `s`: unit-norm class-1 mean direction
   - `g`: unit-norm covariance spike direction
   - `C`: positive-definite base covariance

2. Train FaderNetworks:

   ```bash
   sbatch jobs/train_fader.sbatch
   ```

   The job samples 10k points from `N(0, C)` and 10k points from
   `N(s, C + sigma * g g^T)` for each Fader run. Outputs are written under
   `artifacts/faders/`.

3. Train RBMs:

   ```bash
   sbatch jobs/train_RBM.sbatch
   ```

   The job samples the same two Gaussian classes and trains Gaussian-visible,
   binary-hidden RBMs. Outputs are written under `artifacts/rbms/`.

4. Analyze:

   Open `notebooks/compare.ipynb`. It contains helper functions to load the
   `.npz`, select one FaderNetwork run from artifacts, select one RBM artifact,
   and evaluate whether label flipping / hidden-unit clamping changes class
   probabilities under an independent classifier.

## Common Slurm Overrides

All jobs are configurable with environment variables:

```bash
DIM=20 sbatch jobs/generate_cov.sbatch
SIGMA=1.0 N_PER_CLASS=20000 sbatch jobs/train_fader.sbatch
SIGMA=1.0 HIDDEN_SIZES=50,100,250 sbatch jobs/train_RBM.sbatch
```

For FaderNetworks imports, set `FADER_REPO` if the external repository is not
at `/home/jboccato/Projects/FaderNetworks`.

Generated artifacts, logs, `.npz`, `.npy`, and Slurm output files are ignored by
git.
