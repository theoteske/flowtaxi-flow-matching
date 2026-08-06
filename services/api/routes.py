from __future__ import annotations

import time
from typing import Annotated

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Query, Request

from flowtaxi.ml.conditioning import encode_hour
from flowtaxi.ml.ode_solver import SolverName as InternalSolverName
from flowtaxi.ml.ode_solver import solve_flow_ode
from flowtaxi.serving.model_registry import ModelBundle
from flowtaxi.serving.schemas import (
    DatasetName,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InferenceMetadata,
    MetadataResponse,
    ReadyResponse,
    ReferenceResponse,
)

router = APIRouter()


def _get_bundle(request: Request) -> ModelBundle:
    bundle = getattr(request.app.state, "model_bundle", None)

    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    if not isinstance(bundle, ModelBundle):
        raise HTTPException(status_code=500, detail="Invalid model bundle state.")

    return bundle


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    bundle = getattr(request.app.state, "model_bundle", None)
    device = str(bundle.device) if isinstance(bundle, ModelBundle) else "unknown"

    return HealthResponse(status="ok", device=device)


@router.get("/ready", response_model=ReadyResponse)
def ready(request: Request) -> ReadyResponse:
    bundle = _get_bundle(request)

    return ReadyResponse(
        status="ready",
        device=str(bundle.device),
        model_sha256=bundle.metadata.get("model_sha256"),
    )


@router.get("/api/v1/metadata", response_model=MetadataResponse)
def metadata(request: Request) -> MetadataResponse:
    bundle = _get_bundle(request)

    return MetadataResponse(
        datasets=[
            {
                "id": DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY.value,
                "name": "NYC Taxi Manhattan Weekday Drop-offs",
                "description": (
                    "Generated particles match Manhattan yellow taxi drop-off "
                    "locations conditioned on weekday hour."
                ),
                "bounds": dict(bundle.normalizer.bounds_lonlat),
            }
        ],
        solvers=["euler", "midpoint", "rk4"],
        limits={
            "max_samples": 2_000,
            "max_steps": 256,
            "max_returned_points": 100_000,
            "max_reference_points": 2_000,
        },
        defaults={
            "target_hour": 18,
            "solver": "midpoint",
            "steps": 48,
            "n_samples": 800,
            "trajectory_stride": 2,
        },
        model=dict(bundle.metadata),
    )


@router.post("/api/v1/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
    bundle = _get_bundle(request)

    started = time.perf_counter()

    try:
        condition = encode_hour(
            payload.target_hour,
            n=payload.n_samples,
            device=bundle.device,
        )

        trajectory_norm = solve_flow_ode(
            bundle.model,
            n_samples=payload.n_samples,
            data_dim=2,
            condition=condition,
            steps=payload.steps,
            solver=InternalSolverName(payload.solver.value),
            device=bundle.device,
            seed=payload.seed,
            trajectory_stride=payload.trajectory_stride,
        )

        trajectory_lonlat = np.asarray(
            bundle.normalizer.normalized_to_lonlat(trajectory_norm.numpy()),
            dtype=np.float64,
        )
        trajectory_lonlat = np.round(trajectory_lonlat, decimals=6)

        trajectory_points: list[list[tuple[float, float]]] = [
            [(float(pt[0]), float(pt[1])) for pt in frame] for frame in trajectory_lonlat
        ]

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raise HTTPException(status_code=503, detail="Inference ran out of memory.") from exc

        raise HTTPException(status_code=500, detail="Inference failed.") from exc

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return GenerateResponse(
        dataset=payload.dataset,
        coordinate_frame="lonlat",
        trajectory=trajectory_points,
        metadata=InferenceMetadata(
            inference_time_ms=latency_ms,
            steps_computed=payload.steps,
            frames_returned=len(trajectory_points),
            n_samples=payload.n_samples,
            target_hour=payload.target_hour,
            solver=payload.solver,
            device=str(bundle.device),
            model_sha256=bundle.metadata.get("model_sha256"),
            wandb_run_url=bundle.metadata.get("wandb_run_url"),
        ),
    )


@router.get("/api/v1/reference", response_model=ReferenceResponse)
def reference(
    request: Request,
    target_hour: Annotated[int, Query(ge=0, le=23)] = 18,
    n_points: Annotated[int, Query(ge=50, le=2_000)] = 1_000,
    seed: Annotated[int | None, Query(ge=0, le=2_147_483_647)] = None,
) -> ReferenceResponse:
    bundle = _get_bundle(request)

    try:
        points = bundle.reference_points_for_hour(
            target_hour=target_hour,
            n_points=n_points,
            seed=seed,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    points = np.asarray(points, dtype=np.float64)
    points = np.round(points, decimals=6)

    ref_points: list[tuple[float, float]] = [(float(pt[0]), float(pt[1])) for pt in points]

    return ReferenceResponse(
        dataset=DatasetName.NYC_TAXI_MANHATTAN_WEEKDAY,
        coordinate_frame="lonlat",
        target_hour=target_hour,
        points=ref_points,
        n_points=len(ref_points),
    )
