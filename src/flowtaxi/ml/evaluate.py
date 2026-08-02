from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, cast

import numpy as np
import pyarrow.parquet as pq
import torch
import typer
from numpy.typing import NDArray
from omegaconf import OmegaConf
from pyproj import Transformer
from safetensors.torch import load_file
from torch import nn

from flowtaxi.ml.metrics import (
    h3_jensen_shannon_divergence,
    lonlat_to_h3_cells,
    sample_gaussian_baseline,
    sample_kde_baseline,
    sliced_wasserstein_distance,
    top_k_hotspot_recall,
)
from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.ode_solver import SolverName
from flowtaxi.ml.sampling import sample_final_points

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EvalConfig:
    eval_hours: list[int]
    h3_resolution: int
    swd_projections: int
    n_eval_samples_per_hour: int
    solver: SolverName
    steps: int
    seed: int


@dataclass(frozen=True)
class HourTestData:
    x_norm: FloatArray
    lonlat: FloatArray
    h3_cells_r9: list[str]


@dataclass(frozen=True)
class EvaluationNormalizer:
    mean: FloatArray
    std: FloatArray
    projected_crs: str
    geographic_crs: str

    @classmethod
    def load(cls, path: Path) -> EvaluationNormalizer:
        payload: dict[str, Any] = json.loads(path.read_text())

        mean = np.asarray(payload["mean"], dtype=np.float64)
        std = np.asarray(payload["std"], dtype=np.float64)

        if mean.shape != (2,) or std.shape != (2,):
            raise ValueError("Normalizer mean and std must have shape (2,).")
        if np.any(std <= 0.0):
            raise ValueError("Normalizer std values must be positive.")

        return cls(
            mean=mean,
            std=std,
            projected_crs=str(payload["projected_crs"]),
            geographic_crs=str(payload.get("geographic_crs", "EPSG:4326")),
        )

    def normalized_to_projected(self, points: FloatArray) -> FloatArray:
        return points * self.std + self.mean

    def normalized_to_lonlat(self, points: FloatArray) -> FloatArray:
        original_shape = points.shape
        flat = points.reshape(-1, 2)
        projected = self.normalized_to_projected(cast(FloatArray, flat))

        transformer = Transformer.from_crs(
            self.projected_crs,
            self.geographic_crs,
            always_xy=True,
        )
        lon, lat = transformer.transform(projected[:, 0], projected[:, 1])
        lonlat = np.stack([lon, lat], axis=-1)

        return cast(FloatArray, lonlat.reshape(original_shape))


def load_params(path: Path) -> dict[str, Any]:
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)

    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in params file {path}.")

    return cast(dict[str, Any], payload)


def _mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key, {})

    if not isinstance(value, Mapping):
        raise ValueError(f"Expected params.{key} to be a mapping.")

    return cast(Mapping[str, Any], value)


def parse_eval_config(params: Mapping[str, Any]) -> EvalConfig:
    eval_params = _mapping(params, "eval")
    sample_params = _mapping(params, "sample")
    data_params = _mapping(params, "data")

    eval_hours_obj = eval_params.get("eval_hours", [0, 8, 12, 18, 23])
    if not isinstance(eval_hours_obj, list):
        raise ValueError("eval.eval_hours must be a list.")

    eval_hours = [int(hour) for hour in eval_hours_obj]
    if any(hour < 0 or hour > 23 for hour in eval_hours):
        raise ValueError("eval.eval_hours entries must be in [0, 23].")

    return EvalConfig(
        eval_hours=eval_hours,
        h3_resolution=int(eval_params.get("h3_resolution", 9)),
        swd_projections=int(eval_params.get("sliced_wasserstein_projections", 256)),
        n_eval_samples_per_hour=int(sample_params.get("n_eval_samples_per_hour", 10_000)),
        solver=SolverName(str(sample_params.get("default_solver", "midpoint"))),
        steps=int(sample_params.get("default_steps", 48)),
        seed=int(data_params.get("seed", 42)),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _read_test_data_by_hour(path: Path) -> dict[int, HourTestData]:
    columns = [
        "x_norm",
        "y_norm",
        "lon",
        "lat",
        "dropoff_hour",
        "h3_r9",
        "split",
    ]
    table = pq.read_table(path, columns=columns)

    split_values = np.asarray(table.column("split").to_pylist(), dtype=str)
    test_mask = split_values == "test"

    if not bool(np.any(test_mask)):
        raise ValueError(f"No test rows found in {path}.")

    x_norm = np.column_stack(
        [
            np.asarray(table.column("x_norm").to_numpy(zero_copy_only=False), dtype=np.float64),
            np.asarray(table.column("y_norm").to_numpy(zero_copy_only=False), dtype=np.float64),
        ]
    )
    lonlat = np.column_stack(
        [
            np.asarray(table.column("lon").to_numpy(zero_copy_only=False), dtype=np.float64),
            np.asarray(table.column("lat").to_numpy(zero_copy_only=False), dtype=np.float64),
        ]
    )
    hours = np.asarray(
        table.column("dropoff_hour").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    h3_cells = np.asarray(table.column("h3_r9").to_pylist(), dtype=str)

    x_norm = x_norm[test_mask]
    lonlat = lonlat[test_mask]
    hours = hours[test_mask]
    h3_cells = h3_cells[test_mask]

    result: dict[int, HourTestData] = {}

    for hour in sorted(int(value) for value in np.unique(hours)):
        hour_mask = hours == hour
        result[hour] = HourTestData(
            x_norm=cast(FloatArray, x_norm[hour_mask]),
            lonlat=cast(FloatArray, lonlat[hour_mask]),
            h3_cells_r9=[str(cell) for cell in h3_cells[hour_mask].tolist()],
        )

    return result


def _load_model(model_dir: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any], str]:
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model.safetensors"

    metadata: dict[str, Any] = json.loads(metadata_path.read_text())
    actual_sha = sha256_file(model_path)
    expected_sha = metadata.get("model_sha256")

    if expected_sha is not None and expected_sha != actual_sha:
        raise ValueError(f"Model SHA mismatch. Expected {expected_sha}, got {actual_sha}.")

    config_obj = metadata.get("model_config")
    if not isinstance(config_obj, dict):
        raise ValueError("metadata.json must contain a model_config object.")

    model = ConditionalVectorFieldMLP(**cast(dict[str, Any], config_obj))
    state_dict = load_file(str(model_path), device=str(device))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    metadata["model_sha256"] = actual_sha

    return model, metadata, actual_sha


def _mean_metric(per_hour: Mapping[int, Mapping[str, float]], key: str) -> float | None:
    values = [
        metrics[key]
        for metrics in per_hour.values()
        if key in metrics and math.isfinite(metrics[key])
    ]

    if not values:
        return None

    return float(np.mean(values))


def _write_scatter_figure(
    path: Path,
    *,
    real_lonlat: FloatArray,
    generated_lonlat: FloatArray,
    hour: int,
    seed: int,
    max_points: int = 3_000,
) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed + hour)

    real_indices = rng.choice(
        real_lonlat.shape[0],
        size=min(max_points, real_lonlat.shape[0]),
        replace=False,
    )
    generated_indices = rng.choice(
        generated_lonlat.shape[0],
        size=min(max_points, generated_lonlat.shape[0]),
        replace=False,
    )

    fig, axis = plt.subplots(figsize=(7, 7))
    axis.scatter(
        real_lonlat[real_indices, 0],
        real_lonlat[real_indices, 1],
        s=4,
        alpha=0.35,
        label="held-out actual",
    )
    axis.scatter(
        generated_lonlat[generated_indices, 0],
        generated_lonlat[generated_indices, 1],
        s=4,
        alpha=0.35,
        label="generated",
    )
    axis.set_title(f"Generated vs actual drop-offs, hour={hour:02d}")
    axis.set_xlabel("longitude")
    axis.set_ylabel("latitude")
    axis.legend(loc="best")
    axis.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_evaluation(
    *,
    params_file: Path,
    data_path: Path,
    model_dir: Path,
    metrics_path: Path,
    figures_dir: Path,
) -> None:
    params = load_params(params_file)
    config = parse_eval_config(params)

    if config.h3_resolution < 0 or config.h3_resolution > 15:
        raise ValueError("H3 resolution must be in [0, 15].")
    if config.swd_projections <= 0:
        raise ValueError("Sliced Wasserstein projections must be positive.")
    if config.n_eval_samples_per_hour <= 0:
        raise ValueError("n_eval_samples_per_hour must be positive.")
    if config.steps <= 0:
        raise ValueError("sample.default_steps must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, metadata, model_sha = _load_model(model_dir, device)
    normalizer = EvaluationNormalizer.load(model_dir / "normalizer.json")
    test_by_hour = _read_test_data_by_hour(data_path)

    per_hour: dict[int, dict[str, float]] = {}

    for hour in config.eval_hours:
        data = test_by_hour.get(hour)

        if data is None:
            typer.echo(f"Skipping hour={hour}: no held-out test points.")
            continue

        generated_norm_t = sample_final_points(
            model,
            target_hour=hour,
            n_samples=config.n_eval_samples_per_hour,
            steps=config.steps,
            solver=config.solver,
            device=device,
            data_dim=2,
            seed=config.seed + hour,
        )
        generated_norm = cast(
            FloatArray,
            generated_norm_t.numpy().astype(np.float64, copy=False),
        )
        generated_lonlat = normalizer.normalized_to_lonlat(generated_norm)

        real_h3 = (
            data.h3_cells_r9
            if config.h3_resolution == 9
            else lonlat_to_h3_cells(data.lonlat, resolution=config.h3_resolution)
        )
        generated_h3 = lonlat_to_h3_cells(
            generated_lonlat,
            resolution=config.h3_resolution,
        )

        # Gaussian Baseline Samples
        gaussian_norm = sample_gaussian_baseline(
            data.x_norm,
            n_samples=config.n_eval_samples_per_hour,
            seed=config.seed + hour,
        )
        gaussian_lonlat = normalizer.normalized_to_lonlat(gaussian_norm)
        gaussian_h3 = lonlat_to_h3_cells(gaussian_lonlat, resolution=config.h3_resolution)

        # KDE Baseline Samples
        kde_norm = sample_kde_baseline(
            data.x_norm,
            n_samples=config.n_eval_samples_per_hour,
            seed=config.seed + hour,
        )
        kde_lonlat = normalizer.normalized_to_lonlat(kde_norm)
        kde_h3 = lonlat_to_h3_cells(kde_lonlat, resolution=config.h3_resolution)

        metrics = {
            "swd": sliced_wasserstein_distance(
                data.x_norm,
                generated_norm,
                n_projections=config.swd_projections,
                seed=config.seed,
            ),
            "h3_jsd": h3_jensen_shannon_divergence(real_h3, generated_h3),
            "top20_h3_recall": top_k_hotspot_recall(real_h3, generated_h3, k=20),
            "gaussian_swd": sliced_wasserstein_distance(
                data.x_norm,
                gaussian_norm,
                n_projections=config.swd_projections,
                seed=config.seed,
            ),
            "gaussian_h3_jsd": h3_jensen_shannon_divergence(real_h3, gaussian_h3),
            "gaussian_top20_h3_recall": top_k_hotspot_recall(real_h3, gaussian_h3, k=20),
            "kde_swd": sliced_wasserstein_distance(
                data.x_norm,
                kde_norm,
                n_projections=config.swd_projections,
                seed=config.seed,
            ),
            "kde_h3_jsd": h3_jensen_shannon_divergence(real_h3, kde_h3),
            "kde_top20_h3_recall": top_k_hotspot_recall(real_h3, kde_h3, k=20),
        }
        per_hour[hour] = metrics

        _write_scatter_figure(
            figures_dir / f"generated_vs_actual_hour_{hour:02d}.png",
            real_lonlat=data.lonlat,
            generated_lonlat=generated_lonlat,
            hour=hour,
            seed=config.seed,
        )

        typer.echo(
            f"hour={hour:02d} "
            f"swd={metrics['swd']:.6f} "
            f"h3_jsd={metrics['h3_jsd']:.6f} "
            f"top20_recall={metrics['top20_h3_recall']:.3f}"
        )

    if not per_hour:
        raise ValueError("No evaluation hours had test data.")

    payload: dict[str, object] = {
        "test_swd_mean": _mean_metric(per_hour, "swd"),
        "test_h3_jsd_mean": _mean_metric(per_hour, "h3_jsd"),
        "top20_h3_recall_mean": _mean_metric(per_hour, "top20_h3_recall"),
        "baselines": {
            "gaussian": {
                "test_swd_mean": _mean_metric(per_hour, "gaussian_swd"),
                "test_h3_jsd_mean": _mean_metric(per_hour, "gaussian_h3_jsd"),
                "top20_h3_recall_mean": _mean_metric(per_hour, "gaussian_top20_h3_recall"),
            },
            "kde": {
                "test_swd_mean": _mean_metric(per_hour, "kde_swd"),
                "test_h3_jsd_mean": _mean_metric(per_hour, "kde_h3_jsd"),
                "top20_h3_recall_mean": _mean_metric(per_hour, "kde_top20_h3_recall"),
            },
        },
        "eval_hours": sorted(per_hour),
        "per_hour": {str(hour): metrics for hour, metrics in sorted(per_hour.items())},
        "model_sha256": model_sha,
        "wandb_run_url": metadata.get("wandb_run_url"),
        "n_eval_samples_per_hour": config.n_eval_samples_per_hour,
        "solver": config.solver.value,
        "steps": config.steps,
        "h3_resolution": config.h3_resolution,
        "sliced_wasserstein_projections": config.swd_projections,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    typer.echo(f"Saved metrics to {metrics_path}")
    typer.echo(f"Saved figures to {figures_dir}")


def _cli(
    params_file: Annotated[
        Path,
        typer.Option("--params-file", help="Path to params.yaml."),
    ] = Path("params.yaml"),
    data_path: Annotated[
        Path,
        typer.Option("--data-path", help="Path to processed taxi_points.parquet."),
    ] = Path("data/processed/taxi_points.parquet"),
    model_dir: Annotated[
        Path,
        typer.Option("--model-dir", help="Directory containing model artifacts."),
    ] = Path("models/production"),
    metrics_path: Annotated[
        Path,
        typer.Option("--metrics-path", help="Path for reports/metrics.json."),
    ] = Path("reports/metrics.json"),
    figures_dir: Annotated[
        Path,
        typer.Option("--figures-dir", help="Directory for evaluation figures."),
    ] = Path("reports/figures"),
) -> None:
    run_evaluation(
        params_file=params_file,
        data_path=data_path,
        model_dir=model_dir,
        metrics_path=metrics_path,
        figures_dir=figures_dir,
    )


def main() -> None:
    typer.run(_cli)


if __name__ == "__main__":
    main()
