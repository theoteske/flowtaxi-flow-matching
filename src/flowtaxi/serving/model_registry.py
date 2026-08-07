from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from torch import nn

from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.serving.coordinates import FloatArray
from flowtaxi.serving.normalizer import CoordinateNormalizer

_CHUNK_SIZE_BYTES = 1024 * 1024


def sha256_file(path: Path) -> str:
    """Compute the SHA256 digest of a file without loading it all into memory."""

    if not path.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(_CHUNK_SIZE_BYTES):
            digest.update(chunk)

    return digest.hexdigest()


def _load_json_object(path: Path, *, artifact_name: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{artifact_name} not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError(f"{artifact_name} must contain a JSON object.")

    return cast(dict[str, Any], payload)


def _validate_expected_sha(
    metadata: dict[str, Any],
    *,
    key: str,
    actual_sha: str,
    label: str,
) -> None:
    expected_sha = metadata.get(key)

    if expected_sha is None:
        return

    if not isinstance(expected_sha, str):
        raise ValueError(f"{key} in metadata.json must be a string when present.")

    if expected_sha != actual_sha:
        raise ValueError(f"{label} SHA mismatch. Expected {expected_sha}, got {actual_sha}.")


def _load_reference_points(reference_path: Path) -> dict[int, FloatArray]:
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference artifact not found: {reference_path}")

    table = pq.read_table(reference_path, columns=["lon", "lat", "dropoff_hour"])
    columns = cast(dict[str, list[Any]], table.to_pydict())

    lon_values = columns["lon"]
    lat_values = columns["lat"]
    hour_values = columns["dropoff_hour"]

    if not (len(lon_values) == len(lat_values) == len(hour_values)):
        raise ValueError("Reference parquet columns have inconsistent lengths.")

    buckets: dict[int, list[tuple[float, float]]] = {}

    for row_index, (lon_raw, lat_raw, hour_raw) in enumerate(
        zip(lon_values, lat_values, hour_values, strict=True)
    ):
        try:
            lon = float(lon_raw)
            lat = float(lat_raw)
            hour = int(hour_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid reference point at row {row_index}.") from exc

        if not (0 <= hour <= 23):
            raise ValueError(f"Invalid reference hour at row {row_index}: {hour}")

        if not (math.isfinite(lon) and math.isfinite(lat)):
            raise ValueError(f"Non-finite reference coordinate at row {row_index}.")

        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise ValueError(f"Out-of-range lon/lat reference coordinate at row {row_index}.")

        buckets.setdefault(hour, []).append((lon, lat))

    reference_by_hour: dict[int, FloatArray] = {}

    for hour, points in buckets.items():
        array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        array.setflags(write=False)
        reference_by_hour[hour] = cast(FloatArray, array)

    return reference_by_hour


@dataclass(frozen=True)
class ModelBundle:
    """Immutable serving bundle loaded once by the FastAPI lifespan handler."""

    model: nn.Module
    normalizer: CoordinateNormalizer
    metadata: dict[str, Any]
    reference_by_hour: dict[int, FloatArray]
    device: torch.device

    @classmethod
    def load(cls, model_dir: Path, device: torch.device) -> ModelBundle:
        metadata_path = model_dir / "metadata.json"
        model_path = model_dir / "model.safetensors"
        normalizer_path = model_dir / "normalizer.json"
        reference_path = model_dir / "reference_points.parquet"

        metadata = _load_json_object(metadata_path, artifact_name="metadata.json")

        actual_model_sha = sha256_file(model_path)
        _validate_expected_sha(
            metadata,
            key="model_sha256",
            actual_sha=actual_model_sha,
            label="Model",
        )

        actual_normalizer_sha = sha256_file(normalizer_path)
        _validate_expected_sha(
            metadata,
            key="normalizer_sha256",
            actual_sha=actual_normalizer_sha,
            label="Normalizer",
        )

        model_config = metadata.get("model_config")
        if not isinstance(model_config, dict):
            raise ValueError("metadata.json must contain object field 'model_config'.")

        base_model = ConditionalVectorFieldMLP(**cast(dict[str, Any], model_config))

        state_dict = load_file(str(model_path), device="cpu")
        base_model.load_state_dict(state_dict, strict=True)
        base_model.to(device=device)
        base_model.eval()

        for parameter in base_model.parameters():
            parameter.requires_grad_(False)

        dummy_x = torch.zeros((1, base_model.data_dim), dtype=torch.float32, device=device)
        dummy_t = torch.zeros((1, 1), dtype=torch.float32, device=device)
        dummy_c = torch.zeros((1, base_model.condition_dim), dtype=torch.float32, device=device)

        serving_model: nn.Module = base_model
        tracer_warning = getattr(torch.jit, "TracerWarning", Warning)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=tracer_warning)
            traced = torch.jit.trace(base_model, (dummy_x, dummy_t, dummy_c))  # type: ignore[no-untyped-call]
            try:
                serving_model = cast(nn.Module, torch.jit.optimize_for_inference(traced))
            except Exception:
                serving_model = cast(nn.Module, traced)

        normalizer = CoordinateNormalizer.load(normalizer_path)
        reference_by_hour = _load_reference_points(reference_path)

        metadata = dict(metadata)
        metadata["model_sha256"] = actual_model_sha
        metadata["normalizer_sha256"] = actual_normalizer_sha

        return cls(
            model=serving_model,
            normalizer=normalizer,
            metadata=metadata,
            reference_by_hour=reference_by_hour,
            device=device,
        )

    def reference_points_for_hour(
        self,
        target_hour: int,
        n_points: int,
        seed: int | None,
    ) -> FloatArray:
        if not 0 <= target_hour <= 23:
            raise ValueError("target_hour must be in [0, 23].")

        if n_points < 0:
            raise ValueError("n_points must be non-negative.")

        if target_hour not in self.reference_by_hour:
            raise KeyError(f"No reference points available for hour {target_hour}.")

        points = self.reference_by_hour[target_hour]

        if n_points == 0:
            return np.empty((0, 2), dtype=np.float64)

        if points.shape[0] <= n_points:
            return points.copy()

        rng = np.random.default_rng(seed)
        indices = rng.choice(points.shape[0], size=n_points, replace=False)
        sampled = points[indices]

        return sampled.copy()
