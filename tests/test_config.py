from pathlib import Path

import pytest
from pydantic import ValidationError

from flowtaxi.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache() -> None:
    get_settings.cache_clear()


def test_default_settings() -> None:
    settings = Settings()
    assert settings.app_env == "local"
    assert settings.api_port == 8080
    assert settings.model_dir == Path("models/production")
    assert settings.allowed_origins == ["http://localhost:8501"]
    assert settings.torch_num_threads == 2


def test_env_overrides_with_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWTAXI_APP_ENV", "prod")
    monkeypatch.setenv("FLOWTAXI_API_PORT", "9090")
    monkeypatch.setenv("FLOWTAXI_MODEL_DIR", "models/custom_prod")
    monkeypatch.setenv("FLOWTAXI_TORCH_NUM_THREADS", "4")

    settings = Settings()
    assert settings.app_env == "prod"
    assert settings.api_port == 9090
    assert settings.model_dir == Path("models/custom_prod")
    assert settings.torch_num_threads == 4


def test_get_settings_lru_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWTAXI_APP_ENV", "test")
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    assert s1.app_env == "test"


def test_extra_env_vars_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWTAXI_UNKNOWN_SETTING_VAR", "ignored_val")
    # Should not raise ValidationError because extra="ignore"
    settings = Settings()
    assert settings.app_env in {"local", "test", "prod"}


def test_invalid_app_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWTAXI_APP_ENV", "invalid_environment")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_port_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLOWTAXI_API_PORT", "70000")
    with pytest.raises(ValidationError):
        Settings()
