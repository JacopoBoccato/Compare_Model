# Compare_Model

Gaussian-mixture experiments for comparing FaderNetworks and RBMs.

## Workflow

1. Generate mixture parameters:

   ```bash
   sbatch jobs/generate_cov.sbatch
   ```

   This writes dataset `.npz` files under `artifacts/data/`. Each file should
   contain the fields used by training:

   - `s`: unit-norm class-1 mean direction
   - `g`: unit-norm covariance spike direction
   - `sigma`: covariance spike strength for `C + sigma * g g^T`
   - `C`: positive-definite base covariance

2. Train FaderNetworks:

   ```bash
   sbatch jobs/train_fader.sbatch
   ```

   The job reads `s`, `g`, `sigma`, and `C` from every `.npz` in
   `artifacts/data/`, samples 10k points from `N(0, C)` and 10k points from
   `N(s, C + sigma * g g^T)`, and trains two FaderNetworks per dataset.
   Outputs are written under
   `artifacts/faders/<dataset>/`.

3. Train RBMs:

   ```bash
   sbatch jobs/train_RBM.sbatch
   ```

   The job reads the same dataset fields, samples the same two Gaussian
   classes for every `.npz` in `artifacts/data/`, and trains one
   Gaussian-visible, binary-hidden RBM per dataset. Outputs are written under
   `artifacts/rbms/<dataset>/`.

4. Analyze:

   Open `notebooks/compare.ipynb`. It contains helper functions to load the
   `.npz`, select one FaderNetwork run from artifacts, select one RBM artifact,
   and evaluate whether label flipping / hidden-unit clamping changes class
   probabilities under an independent classifier.

## Common Slurm Overrides

All jobs are configurable with environment variables:

```bash
DIM=20 sbatch jobs/generate_cov.sbatch
SIGMA=1.0 LAMBDA_MP=0.5 S_IDX=0 G_IDX=1 SEED=1 sbatch jobs/generate_cov.sbatch
N_PER_CLASS=20000 sbatch jobs/train_fader.sbatch
FADER1_ENCODER=128,64 FADER1_DECODER=64 FADER1_DIS=64 sbatch jobs/train_fader.sbatch
FADER2_ENCODER=512,256 FADER2_DECODER=256 FADER2_DIS=128,64 sbatch jobs/train_fader.sbatch
RBM_HIDDEN_UNITS=250 sbatch jobs/train_RBM.sbatch
DATA_NPZ=/path/to/one_dataset.npz sbatch jobs/train_RBM.sbatch
```

Set `SIGMA` on the training jobs only if you intentionally want to override the
`sigma` saved in every dataset file.

For FaderNetworks imports, set `FADER_REPO` if the external repository is not
at `/home/jboccato/Projects/FaderNetworks`.

Generated artifacts, logs, `.npz`, `.npy`, and Slurm output files are ignored by
git.
