#!/usr/bin/env python3
"""Generate s, g, extra non-parallel directions, and a diagonal covariance matrix
whose eigenvalues are sampled from the Marchenko-Pastur distribution.

Usage:
  # single index per direction (previous behaviour)
  python generate_structured_covariance.py 20 --sigma 0.5 --s-idx 0 --g-idx 1

  # multiple indices: s = (e0 + e2) / sqrt(2),  g = (e1 + e3 + e4) / sqrt(3)
  python generate_structured_covariance.py 20 --sigma 0.5 --s-idx 0 2 --g-idx 1 3 4

Inputs:
  n           : dimension
  --sigma     : noise standard deviation (saved as metadata, not used in C)
  --lambda-mp : Marchenko-Pastur ratio  lambda = n_vars / n_samples
                theoretical support  sigma_mp^2 * (1 +/- sqrt(lambda))^2
  --sigma-mp  : Marchenko-Pastur scale parameter (std of the generating matrix)
  --s-idx     : one or more 0-based indices (into descending eigenvalues).
                s = normalised equal-weight sum of those eigenvectors of C.
                Example: --s-idx 0 2  ->  s = (e_0 + e_2) / sqrt(2)
  --g-idx     : same convention for g.  Index sets must not be identical.

Generated objects:
  s : unit vector in the span of the chosen eigenvectors of C
  g : unit vector in the span of the chosen eigenvectors of C, not parallel to s
  V : floor(n / 2) vectors, each not parallel to s or g,
      with random norm in [min_v_norm, max_v_norm]
  C : diagonal covariance with MP-sampled eigenvalues, sorted descending.

The MP distribution is generated via the random-matrix method:
  draw X ~ N(0, sigma_mp) of shape (n_samples, n),  n_samples = round(n/lambda_mp),
  then C = diag(eigvals(X^T X / n_samples)) sorted descending.

Saved fields:
  arrays  : s, g, V, C, s_indices, g_indices
  scalars : sigma, alpha (compatibility), lambda_mp, sigma_mp
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Vector utilities
# ---------------------------------------------------------------------------

def normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x)
    if norm == 0:
        raise ValueError("cannot normalize zero vector")
    return x / norm


def are_parallel(u: np.ndarray, v: np.ndarray, tol: float = 1e-8) -> bool:
    u_norm = np.linalg.norm(u)
    v_norm = np.linalg.norm(v)
    if u_norm == 0 or v_norm == 0:
        raise ValueError("parallel check received zero vector")
    return abs(np.dot(u, v) / (u_norm * v_norm)) >= 1.0 - tol


def random_unit_vector(n: int) -> np.ndarray:
    x = np.random.randn(n)
    while np.linalg.norm(x) == 0:
        x = np.random.randn(n)
    return normalize(x)


# ---------------------------------------------------------------------------
# s and g: unit vectors in the span of chosen eigenvectors of C
# ---------------------------------------------------------------------------

def make_s_g(
    n: int,
    s_indices: list[int],
    g_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit vectors in the equal-weight span of the chosen eigenvectors.

    Since C is diagonal its eigenvectors are the standard basis vectors e_i,
    ordered so that e_0 corresponds to the largest eigenvalue, e_1 to the
    second largest, etc.

    With a single index k the result is e_k.
    With multiple indices [k1, k2, ...] the result is

        v = (e_k1 + e_k2 + ...) / sqrt(len(indices))

    a unit vector lying in the equal-weight span of those eigenvectors.

    Parameters
    ----------
    n         : dimension
    s_indices : non-empty list of distinct 0-based indices for s
    g_indices : non-empty list of distinct 0-based indices for g
                the two *sets* must not be identical (that would give s || g)

    Returns
    -------
    s, g : unit vectors in R^n
    """
    def _build(indices, name):
        if not indices:
            raise ValueError(f"{name} index list is empty")
        for idx in indices:
            if not (0 <= idx < n):
                raise ValueError(f"{name} index {idx} out of range [0, {n-1}]")
        if len(indices) != len(set(indices)):
            raise ValueError(f"{name} indices contain duplicates: {indices}")
        v = np.zeros(n)
        for idx in indices:
            v[idx] = 1.0
        return v / np.linalg.norm(v)  # = (1/sqrt(k)) * sum of k basis vectors

    s = _build(s_indices, "s")
    g = _build(g_indices, "g")

    if sorted(s_indices) == sorted(g_indices):
        raise ValueError(
            f"s_indices and g_indices are identical ({s_indices}); "
            "s and g would be parallel -- choose different index sets."
        )
    if are_parallel(s, g):
        raise ValueError(
            f"s (indices {s_indices}) and g (indices {g_indices}) are parallel; "
            "choose non-overlapping or differently-sized index sets."
        )

    return s, g


# ---------------------------------------------------------------------------
# Extra signal directions V
# ---------------------------------------------------------------------------

def generate_extra_directions(
    n: int,
    s: np.ndarray,
    g: np.ndarray,
    min_norm: float = 0.2,
    max_norm: float = 1.5,
    tol: float = 1e-8,
    max_tries: int = 10000,
) -> np.ndarray:
    """Generate floor(n / 2) vectors not parallel to s, g, or each other.

    Each vector v_i has random norm sampled uniformly from [min_norm, max_norm].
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
                directions.append(radius * direction)
                break
        else:
            raise RuntimeError("failed to generate a non-parallel extra direction")

    return np.vstack(directions)


# ---------------------------------------------------------------------------
# Diagonal covariance from Marchenko-Pastur
# ---------------------------------------------------------------------------

def sample_mp_eigenvalues(n: int, lambda_mp: float, sigma_mp: float) -> np.ndarray:
    """Sample n eigenvalues from the Marchenko-Pastur distribution.

    Method: random-matrix realisation.
      Draw X of shape (n_samples, n) with iid N(0, sigma_mp) entries,
      where n_samples = round(n / lambda_mp).
      Eigenvalues of X^T X / n_samples  ~  MP(lambda_mp, sigma_mp^2).

    Theoretical support (lambda_mp <= 1):
      [sigma_mp^2 (1 - sqrt(lambda_mp))^2,  sigma_mp^2 (1 + sqrt(lambda_mp))^2]

    For lambda_mp > 1 a fraction (1 - 1/lambda_mp) of eigenvalues are zero.

    Returns eigvals sorted descending.
    """
    if lambda_mp <= 0:
        raise ValueError("lambda_mp must be > 0")
    if sigma_mp <= 0:
        raise ValueError("sigma_mp must be > 0")

    n_samples = max(1, round(n / lambda_mp))
    X = np.random.randn(n_samples, n) * sigma_mp
    S = X.T @ X / n_samples
    eigvals = np.linalg.eigvalsh(S)   # ascending
    return eigvals[::-1].copy()        # descending


def generate_diagonal_mp_covariance(
    n: int,
    lambda_mp: float,
    sigma_mp: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a diagonal covariance C with MP-sampled eigenvalues (descending)."""
    eigvals = sample_mp_eigenvalues(n, lambda_mp, sigma_mp)
    return np.diag(eigvals), eigvals


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def is_symmetric(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    return np.allclose(matrix, matrix.T, atol=tol, rtol=tol)


def is_positive_semidefinite(matrix: np.ndarray, tol: float = 1e-8) -> bool:
    return np.min(np.linalg.eigvalsh(matrix)) >= -tol


def is_positive_definite(matrix: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def save_data(
    filename: str,
    s, g, V, C,
    s_indices: list[int],
    g_indices: list[int],
    sigma: float,
    alpha: float,
    lambda_mp: float,
    sigma_mp: float,
    fmt: str = "npz",
) -> str:
    """Save generated objects to disk (npz or h5).

    Saved arrays  : s, g, V, C, s_indices, g_indices
    Saved scalars : sigma, alpha, lambda_mp, sigma_mp
    """
    fmt = fmt.lower()

    if fmt == "npz":
        if not filename.endswith(".npz"):
            filename += ".npz"
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        np.savez_compressed(
            filename,
            s=s, g=g, V=V, C=C,
            s_indices=np.array(s_indices),
            g_indices=np.array(g_indices),
            sigma=sigma,
            alpha=alpha,
            lambda_mp=lambda_mp,
            sigma_mp=sigma_mp,
        )
        return filename

    if fmt == "h5":
        try:
            import h5py
        except Exception as exc:
            raise RuntimeError(
                "h5py is required for .h5 files.  Install with: pip install h5py"
            ) from exc

        if not (filename.endswith(".h5") or filename.endswith(".hf5")):
            filename += ".h5"
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

        with h5py.File(filename, "w") as f:
            f.create_dataset("s",         data=s)
            f.create_dataset("g",         data=g)
            f.create_dataset("V",         data=V)
            f.create_dataset("C",         data=C)
            f.create_dataset("s_indices", data=np.array(s_indices))
            f.create_dataset("g_indices", data=np.array(g_indices))
            f.attrs["sigma"]     = sigma
            f.attrs["alpha"]     = alpha
            f.attrs["lambda_mp"] = lambda_mp
            f.attrs["sigma_mp"]  = sigma_mp

        return filename

    raise ValueError(f"unsupported format: {fmt!r}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Generate s, g, extra directions V, and a diagonal covariance C "
            "with eigenvalues sampled from the Marchenko-Pastur distribution."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # single eigenvector per direction\n"
            "  python generate_structured_covariance.py 20 --sigma 0.5"
            " --s-idx 0 --g-idx 1\n\n"
            "  # s in span of e_0,e_2  and  g in span of e_1,e_3,e_4\n"
            "  python generate_structured_covariance.py 20 --sigma 0.5"
            " --s-idx 0 2 --g-idx 1 3 4\n"
        ),
    )

    parser.add_argument("n", nargs="?", type=int, help="dimension")

    parser.add_argument("--sigma", type=float, default=None,
                        help="noise std (saved as metadata). default: prompted")

    parser.add_argument("--lambda-mp", type=float, default=0.5,
                        help="MP ratio  lambda = n_vars/n_samples. default: 0.5")

    parser.add_argument("--sigma-mp", type=float, default=1.0,
                        help="MP scale parameter (entry std). default: 1.0")

    parser.add_argument(
        "--s-idx", nargs="+", type=int, default=[0], metavar="IDX",
        help=(
            "One or more 0-based indices (descending eigenvalue order) for s. "
            "s = normalised equal-weight sum of those eigenvectors. "
            "Example: --s-idx 0 2  ->  s = (e_0+e_2)/sqrt(2). default: 0"
        ),
    )
    parser.add_argument(
        "--g-idx", nargs="+", type=int, default=[1], metavar="IDX",
        help=(
            "Same convention for g. Index sets must not be identical. default: 1"
        ),
    )

    parser.add_argument("--min-v-norm", type=float, default=0.2,
                        help="minimum norm for v_i directions. default: 0.2")
    parser.add_argument("--max-v-norm", type=float, default=1.5,
                        help="maximum norm for v_i directions. default: 1.5")

    parser.add_argument("--alpha", type=float, default=1.0,
                        help="saved for compatibility, not used in C. default: 1.0")

    parser.add_argument("--out", "-o", type=str,
                        default=os.path.join("artifacts", "structured_covariance"),
                        help="output path without extension. "
                             "default: artifacts/structured_covariance")
    parser.add_argument("--format", "-f", choices=["npz", "h5"], default="npz",
                        help="file format. default: npz")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed for reproducibility")

    args = parser.parse_args(argv)

    if args.seed is not None:
        np.random.seed(args.seed)

    # --- prompt for missing positional args ---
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

    s_indices = args.s_idx
    g_indices = args.g_idx
    lambda_mp = args.lambda_mp
    sigma_mp  = args.sigma_mp

    # --- generate ---
    try:
        C, eigvals = generate_diagonal_mp_covariance(n, lambda_mp, sigma_mp)
        s, g       = make_s_g(n, s_indices, g_indices)
        V          = generate_extra_directions(n, s, g,
                                               min_norm=args.min_v_norm,
                                               max_norm=args.max_v_norm)
    except Exception as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1

    # --- validation ---
    C_is_symmetric = is_symmetric(C)
    C_is_psd       = is_positive_semidefinite(C)
    C_is_pd        = is_positive_definite(C)
    V_norms        = np.linalg.norm(V, axis=1)
    cos_sg         = np.dot(s, g)

    if lambda_mp <= 1.0:
        lam_minus   = sigma_mp**2 * (1.0 - np.sqrt(lambda_mp))**2
        lam_plus    = sigma_mp**2 * (1.0 + np.sqrt(lambda_mp))**2
        support_str = f"[{lam_minus:.6g}, {lam_plus:.6g}]"
    else:
        lam_plus    = sigma_mp**2 * (1.0 + np.sqrt(lambda_mp))**2
        support_str = f"[0, {lam_plus:.6g}]  ({(1-1/lambda_mp)*100:.1f}% zeros)"

    def _fmt_idx(indices):
        eig_str = ", ".join(f"{eigvals[i]:.6g}" for i in indices)
        return f"indices {indices}  (eigenvalues: {eig_str})"

    # --- report ---
    print(f"dimension             : {n}")
    print(f"noise sigma (metadata): {sigma:.6g}")
    print(f"lambda_mp             : {lambda_mp:.6g}")
    print(f"sigma_mp              : {sigma_mp:.6g}")
    print()
    print(f"Theoretical MP support: {support_str}")
    print(f"Sampled eigenvalue range: [{np.min(eigvals):.6g}, {np.max(eigvals):.6g}]")
    print()
    print(f"s : {_fmt_idx(s_indices)}")
    if len(s_indices) > 1:
        plus = " + ".join(f"e_{i}" for i in s_indices)
        print(f"    s = ({plus}) / sqrt({len(s_indices)})")
    print(f"g : {_fmt_idx(g_indices)}")
    if len(g_indices) > 1:
        plus = " + ".join(f"e_{i}" for i in g_indices)
        print(f"    g = ({plus}) / sqrt({len(g_indices)})")
    print(f"cos(s, g)             : {cos_sg:.6g}")
    print()
    print(f"V shape               : {V.shape}")
    print(f"V norm range          : [{np.min(V_norms):.6g}, {np.max(V_norms):.6g}]")
    print()
    print(f"C shape               : {C.shape}")
    print(f"C symmetric           : {C_is_symmetric!r}")
    print(f"C positive semidefinite: {C_is_psd!r}")
    print(f"C positive definite   : {C_is_pd!r}")

    if not C_is_symmetric or not C_is_psd:
        print("Generated covariance failed validation", file=sys.stderr)
        return 4

    # --- save ---
    try:
        saved = save_data(
            args.out,
            s=s, g=g, V=V, C=C,
            s_indices=s_indices,
            g_indices=g_indices,
            sigma=sigma,
            alpha=args.alpha,
            lambda_mp=lambda_mp,
            sigma_mp=sigma_mp,
            fmt=args.format,
        )
        print(f"\nSaved data to: {saved}")
    except Exception as exc:
        print(f"Failed to save data: {exc}", file=sys.stderr)
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())