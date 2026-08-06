from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.middleware.gzip import GZipMiddleware

from flowtaxi.core.config import get_settings
from flowtaxi.serving.model_registry import ModelBundle
from services.api.routes import router


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        torch.set_num_threads(settings.torch_num_threads)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        app.state.model_bundle = ModelBundle.load(
            model_dir=settings.model_dir,
            device=device,
        )

        try:
            yield
        finally:
            app.state.model_bundle = None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    app = FastAPI(
        title="FlowTaxi API",
        description="FastAPI service for conditional flow matching inference.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(GZipMiddleware, minimum_size=1_000)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(router)

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    return app


app = create_app()
