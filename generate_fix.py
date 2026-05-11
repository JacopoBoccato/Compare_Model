#!/usr/bin/env python3
"""Generate fixed s, g, V, and a GOE matrix orthogonal to s and g."""

from __future__ import annotations

import os
import numpy as np


# =====================
# Fixed configuration
# =====================

N = 20

S1 = 1.0
S2 = 0.0

G1 = 0.0
G2 = 1.0

SCALE = 0.5

OUT = os.path.join("artifacts", "orthogonal_goe_covariance")

SEED = 123

MIN_V_NORM = 0.2
MAX_V_NORM = 1.5


def are_parallel(u: np.ndarray, v: np.ndarray, tol: float = 1e-10) -> bool:
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)

    if nu == 0 or nv == 0:
        raise ValueError("s and g must both be non-zero")

    cos_angle = abs(np.dot(u, v) / (nu * nv))
    return cos_angle >= 1.0 - tol


def generate_goe_block(m: int, scale: float) -> np.ndarray:
    """Generate an m x m Gaussian Orthogonal Ensemble matrix."""
    if m <= 0:
        raise ValueError("GOE block dimension must be positive")

    A = np.random.randn(m, m)
    G = (A + A.T) / np.sqrt(2.0 * m)

    return scale * G


def generate_orthogonal_directions(
    n: int,
    count: int,
    min_norm: float,
    max_norm: float,
) -> np.ndarray:
    """Generate mutually orthogonal directions orthogonal to s and g."""
    complement_dim = n - 2

    if count > complement_dim:
        raise ValueError("cannot generate more mutually orthogonal directions than n - 2")

    A = np.random.randn(complement_dim, complement_dim)
    Q, _ = np.linalg.qr(A)

    V = np.zeros((count, n))

    for i in range(count):
        norm = np.random.uniform(min_norm, max_norm)
        V[i, 2:] = norm * Q[:, i]

    return V


def generate_data():
    if N < 3:
        raise ValueError("N must be >= 3")

    if SCALE < 0:
        raise ValueError("SCALE must be >= 0")

    s = np.zeros(N)
    g = np.zeros(N)

    s[0] = S1
    s[1] = S2

    g[0] = G1
    g[1] = G2

    if are_parallel(s, g):
        raise ValueError("s and g must not be parallel")

    num_directions = N // 2

    V = generate_orthogonal_directions(
        n=N,
        count=num_directions,
        min_norm=MIN_V_NORM,
        max_norm=MAX_V_NORM,
    )

    C = np.zeros((N, N))
    C[2:, 2:] = generate_goe_block(N - 2, SCALE)
    C = 0.5 * (C + C.T)

    return s, g, V, C


def save_data(filename: str, s, g, V, C, scale: float):
    if not filename.endswith(".npz"):
        filename += ".npz"

    parent = os.path.dirname(filename) or "."
    os.makedirs(parent, exist_ok=True)

    np.savez_compressed(
        filename,
        s=s,
        g=g,
        V=V,
        C=C,
        scale=scale,
    )

    return filename


def main():
    if SEED is not None:
        np.random.seed(SEED)

    s, g, V, C = generate_data()

    print(f"dimension: {N}")
    print(f"scale: {SCALE:.6g}")
    print(f"s: {s}")
    print(f"g: {g}")
    print(f"V shape: {V.shape}")
    print(f"C shape: {C.shape}")
    print(f"C symmetric: {np.allclose(C, C.T)}")
    print(f"||C @ s|| = {np.linalg.norm(C @ s):.6g}")
    print(f"||C @ g|| = {np.linalg.norm(C @ g):.6g}")
    print(f"max |V @ s| = {np.max(np.abs(V @ s)):.6g}")
    print(f"max |V @ g| = {np.max(np.abs(V @ g)):.6g}")

    saved = save_data(OUT, s=s, g=g, V=V, C=C, scale=SCALE)
    print(f"Saved data to: {saved}")


if __name__ == "__main__":
    main()
