from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, cast

import numpy as np
import torch
import typer
from omegaconf import OmegaConf
from safetensors.torch import save_file
from torch import nn

from flowtaxi.ml.conditioning import encode_hour
from flowtaxi.ml.dataset import TaxiDropoffDataset, TaxiSample, make_taxi_dataloader
from flowtaxi.ml.ema import ExponentialMovingAverage
from flowtaxi.ml.network import ConditionalVectorFieldMLP
from flowtaxi.ml.ode_solver import SolverName
from flowtaxi.ml.sampling import sample_final_points
from flowtaxi.ml.vector_field import flow_matching_loss


@dataclass(frozen=True)
class ModelConfig:
    data_dim: int
    condition_dim: int
    hour_emb_dim: int
    time_emb_dim: int
    spatial_fourier_features: int
    spatial_fourier_scale: float
    hidden_dim: int
    num_residual_blocks: int

    def to_dict(self) -> dict[str, int | float]:
        return cast(dict[str, int | float], asdict(self))


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    grad_clip_norm: float
    ema_decay: float
    val_every: int
    num_workers: int
    compile_model: bool
    hour_balanced_batches: bool


@dataclass(frozen=True)
class DataLimits:
    seed: int
    max_train_points: int | None
    max_val_points: int | None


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


def _optional_positive_int(value: object) -> int | None:
    if value is None:
        return None

    if isinstance(value, (int, str, float)):
        try:
            parsed = int(value)
            if parsed <= 0:
                raise ValueError("Expected a positive integer or null.")
            return parsed
        except ValueError as err:
            raise ValueError("Expected a positive integer or null.") from err

    raise ValueError("Expected a positive integer or null.")


def parse_model_config(params: Mapping[str, Any]) -> ModelConfig:
    model = _mapping(params, "model")
    condition = _mapping(model, "condition")

    return ModelConfig(
        data_dim=int(model.get("data_dim", 2)),
        condition_dim=int(condition.get("condition_dim", 2)),
        hour_emb_dim=int(condition.get("hour_emb_dim", 32)),
        time_emb_dim=int(model.get("time_emb_dim", 128)),
        spatial_fourier_features=int(model.get("spatial_fourier_features", 16)),
        spatial_fourier_scale=float(model.get("spatial_fourier_scale", 4.0)),
        hidden_dim=int(model.get("hidden_dim", 256)),
        num_residual_blocks=int(model.get("num_residual_blocks", 4)),
    )


def parse_train_config(params: Mapping[str, Any]) -> TrainConfig:
    train = _mapping(params, "train")

    config = TrainConfig(
        epochs=int(train.get("epochs", 200)),
        batch_size=int(train.get("batch_size", 4096)),
        lr=float(train.get("lr", 3e-4)),
        weight_decay=float(train.get("weight_decay", 1e-4)),
        grad_clip_norm=float(train.get("grad_clip_norm", 1.0)),
        ema_decay=float(train.get("ema_decay", 0.999)),
        val_every=int(train.get("val_every", 5)),
        num_workers=int(train.get("num_workers", 0)),
        compile_model=bool(train.get("compile", False)),
        hour_balanced_batches=bool(train.get("hour_balanced_batches", True)),
    )

    if config.epochs <= 0:
        raise ValueError("train.epochs must be positive.")
    if config.batch_size <= 0:
        raise ValueError("train.batch_size must be positive.")
    if config.lr <= 0.0:
        raise ValueError("train.lr must be positive.")
    if config.weight_decay < 0.0:
        raise ValueError("train.weight_decay must be non-negative.")
    if config.grad_clip_norm <= 0.0:
        raise ValueError("train.grad_clip_norm must be positive.")
    if not 0.0 < config.ema_decay < 1.0:
        raise ValueError("train.ema_decay must be in (0, 1).")
    if config.val_every <= 0:
        raise ValueError("train.val_every must be positive.")
    if config.num_workers < 0:
        raise ValueError("train.num_workers must be non-negative.")

    return config


def parse_data_limits(params: Mapping[str, Any]) -> DataLimits:
    data = _mapping(params, "data")

    return DataLimits(
        seed=int(data.get("seed", 42)),
        max_train_points=_optional_positive_int(data.get("max_train_points")),
        max_val_points=_optional_positive_int(data.get("max_val_points")),
    )


def build_model(config: ModelConfig) -> ConditionalVectorFieldMLP:
    return ConditionalVectorFieldMLP(
        data_dim=config.data_dim,
        condition_dim=config.condition_dim,
        hour_emb_dim=config.hour_emb_dim,
        time_emb_dim=config.time_emb_dim,
        spatial_fourier_features=config.spatial_fourier_features,
        spatial_fourier_scale=config.spatial_fourier_scale,
        hidden_dim=config.hidden_dim,
        num_residual_blocks=config.num_residual_blocks,
    )


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_commit_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _make_torch_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _state_dict_for_safetensors(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().contiguous()
        for key, value in module.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def _init_wandb(params: Mapping[str, Any], *, disabled: bool) -> Any | None:
    if disabled:
        return None

    import wandb

    project = os.getenv("WANDB_PROJECT", "flowtaxi-flow-matching")
    entity = os.getenv("WANDB_ENTITY") or None
    mode: Any = os.getenv("WANDB_MODE") or None

    return wandb.init(
        project=project,
        entity=entity,
        config=dict(params),
        mode=mode,
    )


def _wandb_log(run: Any | None, payload: Mapping[str, object], *, step: int) -> None:
    if run is not None:
        run.log(dict(payload), step=step)


def _wandb_url(run: Any | None) -> str | None:
    if run is None:
        return None

    url = getattr(run, "url", None)
    if isinstance(url, str) and url:
        return url

    get_url = getattr(run, "get_url", None)
    if callable(get_url):
        candidate = get_url()
        if isinstance(candidate, str) and candidate:
            return candidate

    return None


def _finish_wandb(run: Any | None) -> None:
    if run is None:
        return

    finish = getattr(run, "finish", None)
    if callable(finish):
        finish()


@torch.inference_mode()
def _validation_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[TaxiSample],
    *,
    device: torch.device,
    seed: int,
) -> float:
    model.eval()

    total_loss = 0.0
    total_elements = 0
    generator = _make_torch_generator(device, seed)

    for batch in loader:
        x_1 = batch["x"].to(device=device, non_blocking=True)
        hours = batch["dropoff_hour"].to(device=device, non_blocking=True)
        condition = encode_hour(hours, device=device, dtype=x_1.dtype)

        loss = flow_matching_loss(
            model,
            x_1,
            condition,
            generator=generator,
            reduction="sum",
        )

        total_loss += float(loss.detach().cpu().item())
        total_elements += int(x_1.numel())

    if total_elements == 0:
        raise ValueError("Validation loader produced no examples.")

    return total_loss / total_elements


@torch.inference_mode()
def _log_sample_plot(
    run: Any | None,
    model: nn.Module,
    val_dataset: TaxiDropoffDataset,
    *,
    device: torch.device,
    epoch: int,
    global_step: int,
    seed: int,
) -> None:
    if run is None:
        return

    import matplotlib.pyplot as plt
    import wandb

    available_hours = [int(hour) for hour in np.unique(val_dataset.hours)]
    preferred = [hour for hour in [0, 8, 12, 18, 23] if hour in available_hours]
    selected_hours = preferred[:3] if preferred else available_hours[:3]

    if not selected_hours:
        return

    fig, axes_obj = plt.subplots(
        1,
        len(selected_hours),
        figsize=(5 * len(selected_hours), 4),
        squeeze=False,
    )
    axes = axes_obj.ravel()
    rng = np.random.default_rng(seed + epoch)

    for axis, hour in zip(axes, selected_hours, strict=True):
        real = val_dataset.x[val_dataset.hours == hour]
        n_points = min(512, real.shape[0])

        if n_points == 0:
            axis.set_title(f"hour={hour}: no validation points")
            axis.set_axis_off()
            continue

        real_indices = rng.choice(real.shape[0], size=n_points, replace=False)
        real_sample = real[real_indices]

        generated = sample_final_points(
            model,
            target_hour=hour,
            n_samples=n_points,
            steps=16,
            solver=SolverName.MIDPOINT,
            device=device,
            seed=seed + epoch + hour,
        ).numpy()

        axis.scatter(real_sample[:, 0], real_sample[:, 1], s=5, alpha=0.45, label="real")
        axis.scatter(generated[:, 0], generated[:, 1], s=5, alpha=0.45, label="generated")
        axis.set_title(f"hour={hour:02d}")
        axis.set_xlabel("x_norm")
        axis.set_ylabel("y_norm")
        axis.legend(loc="best")

    fig.tight_layout()
    run.log({"val/generated_vs_real_norm": wandb.Image(fig)}, step=global_step)
    plt.close(fig)


def _write_history_csv(
    path: Path,
    rows: list[dict[str, int | float | None]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["step", "epoch", "train_loss", "val_loss"],
        )
        writer.writeheader()
        writer.writerows(rows)


def run_training(
    *,
    params_file: Path,
    data_path: Path,
    model_dir: Path,
    history_path: Path,
    disable_wandb: bool = False,
    wandb_run: Any | None = None,
    finish_wandb: bool = True,
) -> None:
    params = load_params(params_file)
    model_config = parse_model_config(params)
    train_config = parse_train_config(params)
    data_limits = parse_data_limits(params)

    seed_everything(data_limits.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_dataset = TaxiDropoffDataset.from_parquet(
        data_path,
        split="train",
        max_points=data_limits.max_train_points,
        seed=data_limits.seed,
    )
    val_dataset = TaxiDropoffDataset.from_parquet(
        data_path,
        split="val",
        max_points=data_limits.max_val_points,
        seed=data_limits.seed,
    )

    train_loader = make_taxi_dataloader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=not train_config.hour_balanced_batches,
        num_workers=train_config.num_workers,
        seed=data_limits.seed,
        hour_balanced=train_config.hour_balanced_batches,
        drop_last=False,
        pin_memory=pin_memory,
    )
    val_loader = make_taxi_dataloader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        seed=data_limits.seed,
        hour_balanced=False,
        drop_last=False,
        pin_memory=pin_memory,
    )

    model = build_model(model_config).to(device)

    if train_config.compile_model:
        typer.echo("Using torch.compile for training forward pass.")
        forward_model = cast(nn.Module, torch.compile(model))
    else:
        forward_model = model

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )
    ema = ExponentialMovingAverage(model, decay=train_config.ema_decay).to(device)

    run = wandb_run if wandb_run is not None else _init_wandb(params, disabled=disable_wandb)

    global_step = 0
    history_rows: list[dict[str, int | float | None]] = []

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        forward_model.train()

        sampler = getattr(train_loader, "batch_sampler", None)
        set_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

        epoch_losses: list[float] = []

        for batch in train_loader:
            x_1 = batch["x"].to(device=device, non_blocking=True)
            hours = batch["dropoff_hour"].to(device=device, non_blocking=True)
            condition = encode_hour(hours, device=device, dtype=x_1.dtype)

            optimizer.zero_grad(set_to_none=True)

            loss = flow_matching_loss(forward_model, x_1, condition)
            cast(Any, loss).backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=train_config.grad_clip_norm,
            )

            optimizer.step()
            ema.update(model)

            global_step += 1
            train_loss = float(loss.detach().cpu().item())
            epoch_losses.append(train_loss)

            grad_norm_value = (
                float(grad_norm.detach().cpu().item())
                if isinstance(grad_norm, torch.Tensor)
                else float(grad_norm)
            )

            _wandb_log(
                run,
                {
                    "train/loss": train_loss,
                    "train/grad_norm": grad_norm_value,
                    "epoch": epoch,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                },
                step=global_step,
            )

        if not epoch_losses:
            raise ValueError("Training loader produced no batches.")

        epoch_train_loss = float(np.mean(epoch_losses))

        if epoch % train_config.val_every == 0 or epoch == train_config.epochs:
            val_loss = _validation_loss(
                ema.module,
                val_loader,
                device=device,
                seed=data_limits.seed + 10_000,
            )

            history_rows.append(
                {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": epoch_train_loss,
                    "val_loss": val_loss,
                }
            )
            _write_history_csv(history_path, history_rows)

            _wandb_log(
                run,
                {
                    "val/loss": val_loss,
                    "epoch": epoch,
                },
                step=global_step,
            )
            _log_sample_plot(
                run,
                ema.module,
                val_dataset,
                device=device,
                epoch=epoch,
                global_step=global_step,
                seed=data_limits.seed,
            )

            typer.echo(
                f"epoch={epoch} step={global_step} "
                f"train_loss={epoch_train_loss:.6f} val_loss={val_loss:.6f}"
            )
        else:
            typer.echo(f"epoch={epoch} step={global_step} train_loss={epoch_train_loss:.6f}")

    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.safetensors"
    metadata_path = model_dir / "metadata.json"
    normalizer_path = model_dir / "normalizer.json"

    save_file(_state_dict_for_safetensors(ema.module), str(model_path))

    model_sha = sha256_file(model_path)
    normalizer_sha = sha256_file(normalizer_path) if normalizer_path.exists() else None
    run_url = _wandb_url(run)

    metadata: dict[str, object] = {
        "model_type": "conditional_rectified_flow",
        "conditioned_on": ["weekday_hour"],
        "data_source": "NYC TLC Yellow Taxi 2010-01 coordinate-level records",
        "model_config": model_config.to_dict(),
        "normalizer_sha256": normalizer_sha,
        "model_sha256": model_sha,
        "git_commit": git_commit_sha(),
        "params_sha256": sha256_file(params_file),
        "wandb_run_url": run_url,
        "training_finished_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    _wandb_log(run, {"final/model_sha256": model_sha}, step=global_step)

    summary = getattr(run, "summary", None) if run is not None else None
    if summary is not None:
        summary["model_sha256"] = model_sha
        summary["normalizer_sha256"] = normalizer_sha

    if finish_wandb:
        _finish_wandb(run)

    typer.echo(f"Saved model to {model_path}")
    typer.echo(f"Saved metadata to {metadata_path}")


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
        typer.Option("--model-dir", help="Directory for model artifacts."),
    ] = Path("models/production"),
    history_path: Annotated[
        Path,
        typer.Option("--history-path", help="CSV path for training history."),
    ] = Path("reports/training_history.csv"),
    disable_wandb: Annotated[
        bool,
        typer.Option("--disable-wandb", help="Disable W&B logging."),
    ] = False,
) -> None:
    run_training(
        params_file=params_file,
        data_path=data_path,
        model_dir=model_dir,
        history_path=history_path,
        disable_wandb=disable_wandb,
    )


def main() -> None:
    typer.run(_cli)


if __name__ == "__main__":
    main()
