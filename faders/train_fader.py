#!/usr/bin/env python3
"""
Train dense FaderNetworks on the Gaussian-mixture experiment.

Usage:
  python faders/train_fader.py --npz artifacts/generated_data.npz --sigma 0.5
  python faders/train_fader.py --x X.npy --y y.npy --encoder 256,128 --decoder 128 --dis 128,64

Outputs are saved under `artifacts/fader_runs_<timestamp>/run_...`.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

FADER_REPO = Path(os.environ.get("FADER_REPO", "/lustre/fswork/projects/rech/qwy/urv52bu/Fader_RNA/FaderNetworks"))
if str(FADER_REPO) not in sys.path:
    sys.path.insert(0, str(FADER_REPO))

from src.loader import DataSampler
from src.model import AutoEncoder, LatentDiscriminator, PatchDiscriminator, Classifier
from src.training import Trainer
from src.evaluation import Evaluator
import src.utils as fader_utils
from src.utils import initialize_exp


def parse_dim_list(s):
    if not s:
        return []
    return [int(x) for x in s.split(',') if x.strip()]


def sample_gaussian_mixture_from_npz(
    filename,
    sigma,
    n_per_class=10_000,
    seed=None,
    jitter=1e-8,
    shuffle=True,
):
    """Load `s`, `g`, `C` from an .npz file and sample the two Gaussian classes.

    Class 0 is sampled from N(0, C).  Class 1 is sampled from
    N(s, C + sigma * g g^T).  The vectors `s` and `g` are normalized to
    Euclidean norm 1 before sampling.

    Returns
    -------
    X : np.ndarray, shape (2 * n_per_class, d)
        Sample matrix.
    y : np.ndarray, shape (2 * n_per_class,)
        Integer labels, 0 for the first Gaussian and 1 for the second.
    params : dict
        Loaded `s`, `g`, `C`, and the two covariance matrices.
    """
    with np.load(filename) as data:
        missing = [key for key in ("s", "g", "C") if key not in data]
        if missing:
            raise KeyError(f"Missing keys in {filename}: {missing}. Expected 's', 'g', and 'C'.")
        s = np.asarray(data["s"], dtype=np.float64).reshape(-1)
        g = np.asarray(data["g"], dtype=np.float64).reshape(-1)
        C = np.asarray(data["C"], dtype=np.float64)

    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"C must be a square matrix, got shape {C.shape}.")
    d = C.shape[0]
    if s.shape != (d,):
        raise ValueError(f"s must have shape ({d},), got {s.shape}.")
    if g.shape != (d,):
        raise ValueError(f"g must have shape ({d},), got {g.shape}.")

    s_norm = np.linalg.norm(s)
    g_norm = np.linalg.norm(g)
    if s_norm == 0:
        raise ValueError("s has zero norm and cannot be normalized.")
    if g_norm == 0:
        raise ValueError("g has zero norm and cannot be normalized.")
    s = s / s_norm
    g = g / g_norm

    C0 = 0.5 * (C + C.T) + float(jitter) * np.eye(d)
    C1 = C0 + float(sigma) * np.outer(g, g)

    rng = np.random.default_rng(seed)
    X0 = rng.multivariate_normal(mean=np.zeros(d), cov=C0, size=int(n_per_class))
    X1 = rng.multivariate_normal(mean=s, cov=C1, size=int(n_per_class))
    X = np.vstack([X0, X1]).astype(np.float32)
    y = np.concatenate([
        np.zeros(int(n_per_class), dtype=np.int64),
        np.ones(int(n_per_class), dtype=np.int64),
    ])

    if shuffle:
        perm = rng.permutation(len(y))
        X = X[perm]
        y = y[perm]

    params = {"s": s, "g": g, "C": C, "cov0": C0, "cov1": C1, "sigma": float(sigma)}
    return X, y, params


def build_params(name, seq_len, x_type, n_amino, batch_size, encoder_dims, decoder_dims, dis_dims, outdir, n_categories):
    from types import SimpleNamespace
    p = SimpleNamespace()
    p.name = name
    p.dump_path = str(outdir)
    p.seq_len = int(seq_len)
    p.x_type = x_type
    p.n_amino = int(n_amino) if n_amino else None
    p.attr = [("attr0", int(n_categories))]
    p.n_attr = int(n_categories)
    p.encoder_hidden_dims = encoder_dims
    p.decoder_hidden_dims = decoder_dims
    p.dis_hidden_dims = dis_dims
    p.n_lat_dis = 1 if len(dis_dims) > 0 else 0
    p.n_ptc_dis = 0
    p.n_clf_dis = 0
    p.batch_size = int(batch_size)
    p.ae_optimizer = "adam,lr=0.0005"
    p.dis_optimizer = "adam,lr=0.0005"
    p.clip_grad_norm = 5.0
    p.n_epochs = 1
    p.epoch_size = 200
    p.lambda_ae = 1.0
    p.lambda_lat_dis = 1.0 if p.n_lat_dis else 0.0
    p.lambda_ptc_dis = 0.0
    p.lambda_clf_dis = 0.0
    p.lambda_schedule = 500000
    p.ae_reload = ""
    p.lat_dis_reload = ""
    p.ptc_dis_reload = ""
    p.clf_dis_reload = ""
    p.eval_clf = ""
    p.debug = False
    p.cuda = torch.cuda.is_available()
    p.label_type = "binary" if p.n_attr > 1 else "continuous"
    return p


def train_run(X_np, y_np, encoder_dims=None, decoder_dims=None, dis_dims=None, epochs=5, batch_size=64, outroot="artifacts"):
    # inputs are numpy arrays (continuous X and integer y)
    X = torch.from_numpy(np.asarray(X_np)).float()
    y = np.asarray(y_np).astype(int).ravel()
    Y = torch.from_numpy(np.eye(int(y.max()) + 1, dtype=np.float32)[y]).float()

    seq_len = X.shape[1]
    n_amino = 0
    n_categories = Y.shape[1]

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    runroot = Path(outroot) / f"fader_runs_{timestamp}"
    runroot.mkdir(parents=True, exist_ok=True)

    # default dims if not provided
    if not encoder_dims:
        encoder_dims = [128, 32]
    if not decoder_dims:
        decoder_dims = [128]
    if dis_dims is None:
        dis_dims = [64]

    enc_tag = "-".join(map(str, encoder_dims))
    dec_tag = "-".join(map(str, decoder_dims))
    dis_tag = "-".join(map(str, dis_dims)) if dis_dims else "none"
    run_name = f"run_enc{enc_tag}_dec{dec_tag}_dis{dis_tag}"
    outdir = runroot / run_name

    fader_utils.MODELS_PATH = str(runroot)
    params = build_params(name=run_name, seq_len=seq_len, x_type="continuous",
                          n_amino=n_amino, batch_size=batch_size,
                          encoder_dims=encoder_dims, decoder_dims=decoder_dims, dis_dims=dis_dims,
                          outdir=outdir, n_categories=n_categories)

    initialize_exp(params)
    outdir = Path(params.dump_path)

    train_data = DataSampler(X, Y, params)
    valid_data = DataSampler(X, Y, params)

    device = torch.device("cuda" if params.cuda else "cpu")
    ae = AutoEncoder(params).to(device)
    lat_dis = LatentDiscriminator(params).to(device) if params.n_lat_dis else None
    ptc_dis = PatchDiscriminator(params).to(device) if params.n_ptc_dis else None
    clf_dis = Classifier(params).to(device) if params.n_clf_dis else None

    trainer = Trainer(ae, lat_dis, ptc_dis, clf_dis, train_data, params)
    evaluator = Evaluator(ae, lat_dis, ptc_dis, clf_dis, None, valid_data, params)

    for epoch in range(epochs):
        for n_iter in range(0, params.epoch_size, params.batch_size):
            for _ in range(params.n_lat_dis):
                trainer.lat_dis_step()
            for _ in range(params.n_ptc_dis):
                trainer.ptc_dis_step()
            for _ in range(params.n_clf_dis):
                trainer.clf_dis_step()
            trainer.autoencoder_step()
            trainer.step(n_iter)

        to_log = evaluator.evaluate(epoch)
        trainer.save_best_periodic(to_log)

    trainer.save_model('final')
    with open(outdir / "metrics.json", "w") as fh:
        json.dump({"last_eval": to_log}, fh, indent=2)

    np.save(outdir / "X.npy", np.asarray(X_np, dtype=np.float32))
    np.save(outdir / "y.npy", np.asarray(y_np, dtype=np.int64))

    print("Saved artifacts to:", outdir)
    return outdir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, default="", help="Path to .npz containing s, g, C. If provided, X/y are sampled from it.")
    parser.add_argument("--sigma", type=float, default=0.5, help="Covariance spike strength in C + sigma * g g^T.")
    parser.add_argument("--n_per_class", type=int, default=10_000, help="Samples per Gaussian class when using --npz.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for sampling from --npz.")
    parser.add_argument("--x", type=str, default="X.npy", help="Path to X.npy when --npz is not provided.")
    parser.add_argument("--y", type=str, default="y.npy", help="Path to y.npy when --npz is not provided.")
    parser.add_argument("--encoder", type=str, default="", help="Comma-separated encoder hidden dims, e.g. '256,128'")
    parser.add_argument("--decoder", type=str, default="", help="Comma-separated decoder hidden dims, e.g. '128'")
    parser.add_argument("--dis", type=str, default="", help="Comma-separated discriminator hidden dims, e.g. '128,64'")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--outroot", type=str, default="artifacts")
    args = parser.parse_args()

    encoder_dims = parse_dim_list(args.encoder)
    decoder_dims = parse_dim_list(args.decoder)
    dis_dims = parse_dim_list(args.dis)

    if args.npz:
        X, y, params = sample_gaussian_mixture_from_npz(
            args.npz,
            sigma=args.sigma,
            n_per_class=args.n_per_class,
            seed=args.seed,
        )
        print(
            "Sampled Gaussian mixture from "
            f"{args.npz}: X={X.shape}, y={y.shape}, sigma={params['sigma']}"
        )
    else:
        X_path = Path(args.x)
        y_path = Path(args.y)
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                "Provide --npz, or provide existing --x and --y .npy files."
            )
        X = np.load(X_path)
        y = np.load(y_path)

    if X.ndim != 2:
        raise ValueError("X must be continuous 2D array (N, D)")
    if y.ndim != 1:
        raise ValueError("y must be 1D integer labels")

    outdir = train_run(X, y, encoder_dims=encoder_dims, decoder_dims=decoder_dims, dis_dims=dis_dims,
                       epochs=args.epochs, batch_size=args.batch_size, outroot=args.outroot)
    print("Done. Artifacts in:", outdir)


if __name__ == "__main__":
    import argparse
    main()
