#!/usr/bin/env python3
"""Generate s, g, extra non-parallel directions, and a structured covariance matrix.

Usage:
  python generate_structured_covariance.py 10 0.5

Inputs:
  n      : dimension
  sigma  : noise standard deviation

Generated objects:
  s : unit vector in R^n
  g : unit vector in R^n, not parallel to s
  V : floor(n / 2) vectors, each not parallel to s or g
      with random norm between 0.2 and 1.5
  C : structured covariance matrix

Covariance construction:
  C = sigma^2 I + alpha * sum_j v_j v_j^T

where the v_j are the rows of V.

Unlike the previous version, the signal part is not divided by the number
of directions.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    """Return x normalized to unit Euclidean norm."""
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError("cannot normalize zero vector")
    return x / norm


def are_parallel(u: np.ndarray, v: np.ndarray, tol: float = 1e-8) -> bool:
    """Return True if u and v are numerically parallel or anti-parallel."""
    u_norm = np.linalg.norm(u)
    v_norm = np.linalg.norm(v)

    if u_norm == 0 or v_norm == 0:
        raise ValueError("parallel check received zero vector")

    cos_angle = abs(np.dot(u, v) / (u_norm * v_norm))
    return cos_angle >= 1.0 - tol


def random_unit_vector(n: int) -> np.ndarray:
    """Generate a random unit vector in R^n."""
    x = np.random.randn(n)
    while np.linalg.norm(x) == 0:
        x = np.random.randn(n)
    return normalize(x)


def generate_nonparallel_vectors(
    n: int,
    tol: float = 1e-8,
    max_tries: int = 1000,
):
    """Generate two unit vectors s and g in R^n that are not parallel."""
    if n < 2:
        raise ValueError("n must be >= 2 to generate two non-parallel vectors")

    s = random_unit_vector(n)

    for _ in range(max_tries):
        g = random_unit_vector(n)
        if not are_parallel(s, g, tol=tol):
            return s, g

    # Fallback: explicitly construct g orthogonal to s.
    z = np.random.randn(n)
    g = z - np.dot(z, s) * s

    if np.linalg.norm(g) == 0:
        idx = np.argmin(np.abs(s))
        z = np.zeros(n)
        z[idx] = 1.0
        g = z - np.dot(z, s) * s

    return s, normalize(g)


def generate_extra_directions(
    n: int,
    s: np.ndarray,
    g: np.ndarray,
    min_norm: float = 0.2,
    max_norm: float = 1.5,
    tol: float = 1e-8,
    max_tries: int = 10000,
) -> np.ndarray:
    """Generate floor(n / 2) vectors not parallel to s or g.

    Each vector v_i has random norm sampled uniformly from [min_norm, max_norm].

    The vectors are also checked to avoid being parallel to each other.
    They do not need to be orthogonal.
    """
    if n < 2:
        raise ValueError("n must be >= 2")

    if min_norm <= 0:
        raise ValueError("min_norm must be positive")

    if max_norm < min_norm:
        raise ValueError("max_norm must be >= min_norm")

    num_directions = n // 2
    directions = []

    for _ in range(num_directions):
        for _try in range(max_tries):
            direction = random_unit_vector(n)

            bad = are_parallel(direction, s, tol=tol) or are_parallel(direction, g, tol=tol)

            for u in directions:
                if are_parallel(direction, u, tol=tol):
                    bad = True
                    break

            if not bad:
                radius = np.random.uniform(min_norm, max_norm)
                v = radius * direction
                directions.append(v)
                break
        else:
            raise RuntimeError("failed to generate a non-parallel extra direction")

    return np.vstack(directions)


def is_symmetric(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    """Return whether matrix is symmetric within numerical tolerance."""
    return np.allclose(matrix, matrix.T, atol=tol, rtol=tol)


def is_positive_semidefinite(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    """Return whether matrix is numerically positive semidefinite."""
    eigvals = np.linalg.eigvalsh(matrix)
    return np.min(eigvals) >= -tol


def is_positive_definite(matrix: np.ndarray) -> bool:
    """Return whether matrix is numerically positive definite."""
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True


def generate_structured_covariance(
    n: int,
    sigma: float,
    V: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Generate covariance C = sigma^2 I + alpha * sum_j v_j v_j^T.

    Parameters
    ----------
    n:
        Dimension.
    sigma:
        Noise standard deviation. The isotropic noise variance is sigma^2.
    V:
        Array of shape (floor(n / 2), n), where each row is a signal direction.
        The rows do not need to have norm one.
    alpha:
        Signal strength. Larger alpha means stronger structured covariance.

    Returns
    -------
    C:
        Symmetric positive semidefinite covariance matrix.
        If sigma > 0, C is positive definite.
    """
    if n < 2:
        raise ValueError("n must be >= 2")

    if sigma < 0:
        raise ValueError("sigma must be >= 0")

    if alpha < 0:
        raise ValueError("alpha must be >= 0")

    V = np.asarray(V, dtype=float)

    if V.ndim != 2 or V.shape[1] != n:
        raise ValueError(f"V must have shape (floor(n / 2), {n})")

    I = np.eye(n)

    signal = np.zeros((n, n))
    for v in V:
        signal += np.outer(v, v)

    C = sigma**2 * I + alpha * signal

    # Symmetrize to remove tiny floating-point asymmetries.
    C = 0.5 * (C + C.T)

    return C


def save_data(filename: str, s, g, V, C, sigma: float, alpha: float, fmt: str = "npz"):
    """Save generated objects to disk.

    Supported formats:
      - npz: readable in Python with numpy.load, and in Julia with NPZ.jl
      - h5 : readable in Python with h5py, and in Julia with HDF5.jl
    """
    fmt = fmt.lower()

    if fmt == "npz":
        if not filename.endswith(".npz"):
            filename = filename + ".npz"

        parent = os.path.dirname(filename) or "."
        os.makedirs(parent, exist_ok=True)

        np.savez_compressed(
            filename,
            s=s,
            g=g,
            V=V,
            C=C,
            sigma=sigma,
            alpha=alpha,
        )

        return filename

    if fmt == "h5":
        try:
            import h5py
        except Exception as exc:
            raise RuntimeError(
                "h5py is required to save .h5 files. Install with: pip install h5py"
            ) from exc

        if not filename.endswith(".h5") and not filename.endswith(".hf5"):
            filename = filename + ".h5"

        parent = os.path.dirname(filename) or "."
        os.makedirs(parent, exist_ok=True)

        with h5py.File(filename, "w") as f:
            f.create_dataset("s", data=s)
            f.create_dataset("g", data=g)
            f.create_dataset("V", data=V)
            f.create_dataset("C", data=C)
            f.attrs["sigma"] = sigma
            f.attrs["alpha"] = alpha

        return filename

    raise ValueError(f"unsupported format: {fmt}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate s, g, extra directions, and structured covariance C"
    )

    parser.add_argument("n", nargs="?", type=int, help="dimension")
    parser.add_argument("sigma", nargs="?", type=float, help="noise standard deviation")

    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="signal strength alpha. default: 1.0",
    )

    parser.add_argument(
        "--min-v-norm",
        type=float,
        default=0.2,
        help="minimum norm for the generated v_i directions. default: 0.2",
    )

    parser.add_argument(
        "--max-v-norm",
        type=float,
        default=1.5,
        help="maximum norm for the generated v_i directions. default: 1.5",
    )

    parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=os.path.join("artifacts", "structured_covariance"),
        help="output filename without extension. default: artifacts/structured_covariance",
    )

    parser.add_argument(
        "--format",
        "-f",
        choices=["npz", "h5"],
        default="npz",
        help="file format: npz or h5. default: npz",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional random seed for reproducibility",
    )

    args = parser.parse_args(argv)

    if args.seed is not None:
        np.random.seed(args.seed)

    if args.n is None:
        try:
            n = int(input("Enter dimension n: ").strip())
        except Exception:
            print("Invalid dimension input", file=sys.stderr)
            return 2
    else:
        n = args.n

    if args.sigma is None:
        try:
            sigma = float(input("Enter noise sigma: ").strip())
        except Exception:
            print("Invalid sigma input", file=sys.stderr)
            return 2
    else:
        sigma = args.sigma

    try:
        s, g = generate_nonparallel_vectors(n)

        V = generate_extra_directions(
            n,
            s,
            g,
            min_norm=args.min_v_norm,
            max_norm=args.max_v_norm,
        )

        C = generate_structured_covariance(
            n,
            sigma,
            V,
            alpha=args.alpha,
        )

    except Exception as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1

    cos_sg = np.dot(s, g) / (np.linalg.norm(s) * np.linalg.norm(g))

    V_norms = np.linalg.norm(V, axis=1)

    C_is_symmetric = is_symmetric(C)
    C_is_psd = is_positive_semidefinite(C)
    C_is_pd = is_positive_definite(C)

    eigvals = np.linalg.eigvalsh(C)

    print(f"dimension: {n}")
    print(f"noise sigma: {sigma:.6g}")
    print(f"noise variance sigma^2: {sigma**2:.6g}")
    print(f"alpha: {args.alpha:.6g}")
    print(f"number of extra signal directions: {V.shape[0]}")

    print(f"||s|| = {np.linalg.norm(s):.6g}")
    print(f"||g|| = {np.linalg.norm(g):.6g}")
    print(f"cos(angle) between s and g = {cos_sg:.6g}")

    print(f"V shape: {V.shape}")
    print(f"V norm range: [{np.min(V_norms):.6g}, {np.max(V_norms):.6g}]")
    print(f"target V norm range: [{args.min_v_norm:.6g}, {args.max_v_norm:.6g}]")

    print(f"Covariance C shape: {C.shape}")
    print(f"Covariance C symmetric: {C_is_symmetric!r}")
    print(f"Covariance C positive semidefinite: {C_is_psd!r}")
    print(f"Covariance C positive definite: {C_is_pd!r}")
    print(f"eigenvalue range: [{np.min(eigvals):.6g}, {np.max(eigvals):.6g}]")

    if not C_is_symmetric or not C_is_psd:
        print("Generated covariance failed validation", file=sys.stderr)
        return 4

    try:
        saved = save_data(
            args.out,
            s=s,
            g=g,
            V=V,
            C=C,
            sigma=sigma,
            alpha=args.alpha,
            fmt=args.format,
        )
        print(f"Saved data to: {saved}")
    except Exception as exc:
        print(f"Failed to save data: {exc}", file=sys.stderr)
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())