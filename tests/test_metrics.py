from __future__ import annotations

import math

import numpy as np
import pytest

from flowtaxi.ml.metrics import (
    h3_jensen_shannon_divergence,
    jensen_shannon_divergence_from_counts,
    lonlat_to_h3_cells,
    sample_gaussian_baseline,
    sample_kde_baseline,
    sliced_wasserstein_distance,
    top_k_hotspot_recall,
)


def test_sliced_wasserstein_distance_identical_points() -> None:
    """SWD of identical point clouds must be 0.0."""
    points = np.array(
        [
            [-73.985, 40.748],
            [-74.006, 40.712],
            [-73.971, 40.764],
        ],
        dtype=np.float64,
    )
    swd = sliced_wasserstein_distance(points, points, n_projections=64, seed=42)
    assert math.isclose(swd, 0.0, abs_tol=1e-7)


def test_h3_jensen_shannon_divergence_identical_and_bounds() -> None:
    """H3 JSD of identical cells must be 0.0 and always bounded in [0, 1]."""
    cells = ["892a1008903ffff", "892a1008907ffff", "892a100890bffff"]

    # Identical datasets
    jsd_same = h3_jensen_shannon_divergence(cells, cells)
    assert math.isclose(jsd_same, 0.0, abs_tol=1e-7)

    # Disjoint datasets
    cells_a = ["892a1008903ffff", "892a1008907ffff"]
    cells_b = ["892a100890bffff", "892a100890fffff"]
    jsd_disjoint = h3_jensen_shannon_divergence(cells_a, cells_b)
    assert math.isclose(jsd_disjoint, 1.0, abs_tol=1e-7)

    # Boundedness test for arbitrary distributions
    for seed in [1, 42, 100]:
        rng = np.random.default_rng(seed)
        c1 = [f"cell_{idx}" for idx in rng.integers(0, 10, size=50)]
        c2 = [f"cell_{idx}" for idx in rng.integers(0, 10, size=50)]
        val = h3_jensen_shannon_divergence(c1, c2)
        assert 0.0 <= val <= 1.0


def test_top_k_hotspot_recall_same_and_disjoint() -> None:
    """Top-k recall of identical datasets must be 1.0, disjoint datasets must be 0.0."""
    cells = ["cell_a", "cell_b", "cell_c"]

    # Same dataset
    recall_same = top_k_hotspot_recall(cells, cells, k=2)
    assert math.isclose(recall_same, 1.0)

    # Completely disjoint datasets
    cells_a = ["cell_1", "cell_2", "cell_3"]
    cells_b = ["cell_4", "cell_5", "cell_6"]
    recall_disjoint = top_k_hotspot_recall(cells_a, cells_b, k=2)
    assert math.isclose(recall_disjoint, 0.0)


def test_lonlat_to_h3_cells() -> None:
    """Convert NYC lon/lat coordinates to H3 cell strings."""
    points = np.array(
        [
            [-73.9851, 40.7489],
            [-74.0060, 40.7128],
        ],
        dtype=np.float64,
    )
    h3_cells = lonlat_to_h3_cells(points, resolution=9)
    assert len(h3_cells) == 2
    assert all(isinstance(c, str) and len(c) > 0 for c in h3_cells)

    with pytest.raises(ValueError, match="H3 resolution must be in \\[0, 15\\]"):
        lonlat_to_h3_cells(points, resolution=16)


def test_baselines_gaussian_and_kde() -> None:
    """Test Gaussian and KDE baseline sampling shapes and outputs."""
    points = np.array(
        [
            [-73.98, 40.74],
            [-74.00, 40.71],
            [-73.97, 40.76],
            [-73.99, 40.73],
        ],
        dtype=np.float64,
    )

    gauss_samples = sample_gaussian_baseline(points, n_samples=50, seed=42)
    assert gauss_samples.shape == (50, 2)
    assert np.all(np.isfinite(gauss_samples))

    kde_samples = sample_kde_baseline(points, n_samples=50, seed=42)
    assert kde_samples.shape == (50, 2)
    assert np.all(np.isfinite(kde_samples))


def test_metrics_invalid_inputs() -> None:
    """Test error handling for invalid point clouds and counts."""
    with pytest.raises(ValueError, match="must be a 2D array"):
        sliced_wasserstein_distance(np.ones(5), np.ones((5, 2)))

    with pytest.raises(ValueError, match="contains non-finite values"):
        invalid_pts = np.array([[np.nan, 40.0], [-73.0, 40.0]])
        sliced_wasserstein_distance(invalid_pts, np.ones((2, 2)))

    with pytest.raises(ValueError, match="n_projections must be positive"):
        sliced_wasserstein_distance(np.ones((2, 2)), np.ones((2, 2)), n_projections=0)

    with pytest.raises(ValueError, match="k must be positive"):
        top_k_hotspot_recall(["a"], ["b"], k=0)

    with pytest.raises(ValueError, match="real_counts must be non-empty"):
        jensen_shannon_divergence_from_counts({}, {"a": 1})
