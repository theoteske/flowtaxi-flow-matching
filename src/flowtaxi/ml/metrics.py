from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def _as_2d_points(points: object, *, name: str) -> FloatArray:
    arr = np.asarray(points, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one point.")
    if arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")

    return arr


def sliced_wasserstein_distance(
    real_points: object,
    generated_points: object,
    *,
    n_projections: int = 256,
    seed: int = 42,
) -> float:
    """Estimate sliced Wasserstein-2 distance between two 2D point clouds."""
    if n_projections <= 0:
        raise ValueError("n_projections must be positive.")

    real = _as_2d_points(real_points, name="real_points")
    generated = _as_2d_points(generated_points, name="generated_points")

    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_projections, real.shape[1]))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(norms, 1e-12)

    real_proj = real @ directions.T
    gen_proj = generated @ directions.T

    squared_distances = np.empty(n_projections, dtype=np.float64)

    for idx in range(n_projections):
        a = np.sort(real_proj[:, idx])
        b = np.sort(gen_proj[:, idx])

        if a.shape[0] == b.shape[0]:
            squared_distances[idx] = float(np.mean((a - b) ** 2))
        else:
            n_quantiles = max(a.shape[0], b.shape[0])
            q = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / n_quantiles
            a_q = np.quantile(a, q)
            b_q = np.quantile(b, q)
            squared_distances[idx] = float(np.mean((a_q - b_q) ** 2))

    return float(math.sqrt(float(np.mean(squared_distances))))


def _cell_list(cells: object, *, name: str) -> list[str]:
    if isinstance(cells, np.ndarray):
        values = cells.tolist()
    elif isinstance(cells, Sequence) and not isinstance(cells, str | bytes):
        values = list(cells)
    else:
        raise TypeError(f"{name} must be a sequence of H3 cell IDs.")

    result = [str(value) for value in values]

    if not result:
        raise ValueError(f"{name} must contain at least one cell.")
    if any(cell == "" for cell in result):
        raise ValueError(f"{name} contains an empty cell ID.")

    return result


def cell_counts(cells: object) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cell in _cell_list(cells, name="cells"):
        counts[cell] = counts.get(cell, 0) + 1
    return counts


def jensen_shannon_divergence_from_counts(
    real_counts: Mapping[str, int],
    generated_counts: Mapping[str, int],
) -> float:
    """Jensen-Shannon divergence in base 2, bounded in [0, 1]."""
    if not real_counts:
        raise ValueError("real_counts must be non-empty.")
    if not generated_counts:
        raise ValueError("generated_counts must be non-empty.")
    if any(value < 0 for value in real_counts.values()):
        raise ValueError("real_counts must be non-negative.")
    if any(value < 0 for value in generated_counts.values()):
        raise ValueError("generated_counts must be non-negative.")

    keys = sorted(set(real_counts) | set(generated_counts))

    p = np.asarray([real_counts.get(key, 0) for key in keys], dtype=np.float64)
    q = np.asarray([generated_counts.get(key, 0) for key in keys], dtype=np.float64)

    if p.sum() <= 0.0 or q.sum() <= 0.0:
        raise ValueError("Count totals must be positive.")

    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl_divergence(a: FloatArray, b: FloatArray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * (np.log2(a[mask]) - np.log2(b[mask]))))

    return 0.5 * kl_divergence(cast(FloatArray, p), cast(FloatArray, m)) + 0.5 * kl_divergence(
        cast(FloatArray, q),
        cast(FloatArray, m),
    )


def h3_jensen_shannon_divergence(
    real_cells: object,
    generated_cells: object,
) -> float:
    return jensen_shannon_divergence_from_counts(
        cell_counts(real_cells),
        cell_counts(generated_cells),
    )


def top_k_hotspot_recall(
    real_cells: object,
    generated_cells: object,
    *,
    k: int = 20,
) -> float:
    """Recall of top-k real H3 hotspots by generated top-k H3 hotspots."""
    if k <= 0:
        raise ValueError("k must be positive.")

    real_counts = cell_counts(real_cells)
    generated_counts = cell_counts(generated_cells)

    real_top = {
        cell for cell, _ in sorted(real_counts.items(), key=lambda item: (-item[1], item[0]))[:k]
    }
    generated_top = {
        cell
        for cell, _ in sorted(generated_counts.items(), key=lambda item: (-item[1], item[0]))[:k]
    }

    if not real_top:
        raise ValueError("No real hotspots available.")

    return len(real_top & generated_top) / len(real_top)


def lonlat_to_h3_cells(points_lonlat: object, *, resolution: int) -> list[str]:
    """Convert lon/lat points to H3 cells using h3-py v4."""
    if not 0 <= resolution <= 15:
        raise ValueError("H3 resolution must be in [0, 15].")

    points = _as_2d_points(points_lonlat, name="points_lonlat")

    import h3

    return [str(h3.latlng_to_cell(float(lat), float(lon), resolution)) for lon, lat in points]


def sample_gaussian_baseline(
    real_points: object,
    *,
    n_samples: int,
    seed: int = 42,
    covariance_jitter: float = 1e-6,
) -> FloatArray:
    """Fit a Gaussian to real points and sample from it."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if covariance_jitter < 0.0:
        raise ValueError("covariance_jitter must be non-negative.")

    real = _as_2d_points(real_points, name="real_points")
    rng = np.random.default_rng(seed)

    mean = real.mean(axis=0)
    covariance = np.cov(real, rowvar=False)
    covariance = np.asarray(covariance, dtype=np.float64)
    covariance = covariance + covariance_jitter * np.eye(real.shape[1], dtype=np.float64)

    samples = rng.multivariate_normal(mean, covariance, size=n_samples)
    return cast(FloatArray, np.asarray(samples, dtype=np.float64))


def sample_kde_baseline(
    real_points: object,
    *,
    n_samples: int,
    seed: int = 42,
    bandwidth: float | None = None,
) -> FloatArray:
    """Fit a Gaussian-kernel KDE baseline and sample from it."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    real = _as_2d_points(real_points, name="real_points")

    if bandwidth is None:
        std = np.std(real, axis=0, ddof=1)
        scale = max(float(np.mean(std)), 1e-3)
        bandwidth_value = scale * real.shape[0] ** (-1.0 / (real.shape[1] + 4.0))
    else:
        bandwidth_value = float(bandwidth)

    if bandwidth_value <= 0.0:
        raise ValueError("bandwidth must be positive.")

    from sklearn.neighbors import KernelDensity  # type: ignore[import-untyped]

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth_value)
    kde.fit(real)

    samples = kde.sample(n_samples, random_state=seed)
    return cast(FloatArray, np.asarray(samples, dtype=np.float64))
