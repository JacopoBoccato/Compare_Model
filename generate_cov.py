#!/usr/bin/env python3
"""Generate two non-parallel random vectors and a covariance matrix.

Usage:
  - Run without args and you'll be prompted for dimension.
  - Or pass an integer dimension as the first argument.

Functions:
  - generate_nonparallel_vectors(n, tol=1e-6): returns (s, g)
  - generate_covariance(n): returns a symmetric positive-definite matrix C
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def generate_nonparallel_vectors(n: int, tol: float = 1e-8, max_tries: int = 1000):
    """Generate two random vectors `s` and `g` in R^n that are not parallel.

    Both vectors are normalized to unit norm before returning. If random attempts
    produce an (almost) parallel pair, we orthogonalize the second vector.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    s = np.random.randn(n)
    s_norm = np.linalg.norm(s)
    if s_norm == 0:
        s[0] = 1.0
        s_norm = 1.0

    for _ in range(max_tries):
        g = np.random.randn(n)
        g_norm = np.linalg.norm(g)
        if g_norm == 0:
            continue
        cos_angle = abs(np.dot(s, g) / (s_norm * g_norm))
        if cos_angle < 1.0 - tol:
            return s / s_norm, g / g_norm

    # Fallback: make g orthogonal to s (ensures non-parallel)
    g = np.random.randn(n)
    g = g - np.dot(g, s) / (s_norm**2) * s
    g_norm = np.linalg.norm(g)
    if g_norm == 0:
        # Rare degenerate case: pick unit basis vector not collinear with s
        g = np.zeros(n)
        idx = 0 if np.argmax(np.abs(s)) != 0 else 1 % n
        g[idx] = 1.0
    return s / s_norm, g / np.linalg.norm(g)


def generate_covariance(n: int, eps: float = 1e-8):
    """Generate a random symmetric positive-definite covariance matrix C (n x n).

    We construct C = A A^T + eps * I to guarantee positive-definiteness.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    A = np.random.randn(n, n)
    C = A @ A.T
    # make sure it's numerically well-conditioned and positive-definite
    C += eps * np.eye(n)
    return C


def save_data(filename: str, s, g, C, fmt: str = "npz"):
    """Save s, g, and C to disk in a format readable by Python and Julia.

    Supported formats:
      - 'npz' : numpy savez_compressed (readable in Julia via NPZ.jl)
      - 'h5'  : HDF5 (requires h5py; readable in Julia via HDF5.jl)
    """
    fmt = fmt.lower()
    if fmt == "npz":
        if not filename.endswith(".npz"):
            filename = filename + ".npz"
        # ensure parent directory exists
        parent = os.path.dirname(filename) or "."
        os.makedirs(parent, exist_ok=True)
        np.savez_compressed(filename, s=s, g=g, C=C)
        return filename

    if fmt == "h5":
        try:
            import h5py
        except Exception:
            raise RuntimeError("h5py is required to save .h5 files (install with pip install h5py)")
        if not filename.endswith(".h5") and not filename.endswith(".hf5"):
            filename = filename + ".h5"
        parent = os.path.dirname(filename) or "."
        os.makedirs(parent, exist_ok=True)
        with h5py.File(filename, "w") as f:
            f.create_dataset("s", data=s)
            f.create_dataset("g", data=g)
            f.create_dataset("C", data=C)
        return filename

    raise ValueError(f"unsupported format: {fmt}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate s, g (non-parallel) and covariance C")
    parser.add_argument("n", nargs="?", type=int, help="dimension (integer)")
    parser.add_argument("--out", "-o", type=str, default=os.path.join("artifacts", "generated_data"),
                        help="output filename (without extension). default: artifacts/generated_data")
    parser.add_argument("--format", "-f", choices=["npz", "h5"], default="npz",
                        help="file format to save: npz (default) or h5")
    args = parser.parse_args(argv)

    if args.n is None:
        try:
            n = int(input("Enter dimension n: ").strip())
        except Exception:
            print("Invalid input", file=sys.stderr)
            return 2
    else:
        n = args.n

    s, g = generate_nonparallel_vectors(n)
    C = generate_covariance(n)

    # report basic checks
    cos_angle = np.dot(s, g) / (np.linalg.norm(s) * np.linalg.norm(g))
    print(f"dimension: {n}")
    print(f"||s|| = {np.linalg.norm(s):.6g}, ||g|| = {np.linalg.norm(g):.6g}")
    print(f"cos(angle) between s and g = {cos_angle:.6g}")
    print(f"Covariance C shape: {C.shape}, symmetric: {np.allclose(C, C.T)!r}")

    out_path = args.out
    try:
        saved = save_data(out_path, s, g, C, fmt=args.format)
        print(f"Saved data to: {saved}")
    except Exception as e:
        print(f"Failed to save data: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
