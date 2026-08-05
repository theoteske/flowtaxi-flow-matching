from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FLOWTAXI_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_env: Literal["local", "test", "prod"] = "local"
    api_port: int = Field(default=8080, ge=1, le=65_535)
    model_dir: Path = Path("models/production")
    allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    torch_num_threads: int = Field(default=2, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
