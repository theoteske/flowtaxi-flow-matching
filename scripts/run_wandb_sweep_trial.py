from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, cast

import wandb
from omegaconf import OmegaConf

from flowtaxi.ml.evaluate import run_evaluation
from flowtaxi.ml.train import load_params, run_training

_ALLOWED_OVERRIDE_PREFIXES = ("data.", "model.", "train.", "sample.", "eval.")


def _parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Run one FlowTaxi W&B sweep trial.")
    parser.add_argument("--base-params", type=Path, default=Path("params.yaml"))
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/processed/taxi_points.parquet"),
    )
    parser.add_argument(
        "--production-model-dir",
        type=Path,
        default=Path("models/production"),
        help="Used only as the source of normalizer.json.",
    )
    parser.add_argument(
        "--sweep-root",
        type=Path,
        default=Path("runs/wandb_sweeps"),
    )
    parser.add_argument("--group", default=os.getenv("WANDB_RUN_GROUP"))
    parser.add_argument("--tag", action="append", default=[])
    return parser.parse_known_args(argv)


def _parse_scalar(value: str) -> Any:
    lower = value.lower()

    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"none", "null"}:
        return None

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        pass

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _parse_unknown_overrides(tokens: Sequence[str]) -> dict[str, Any]:
    """Parse unknown args like --train.lr=0.0003 or --model.hidden_dim 256."""
    overrides: dict[str, Any] = {}
    index = 0

    while index < len(tokens):
        token = tokens[index]

        if not token.startswith("--"):
            index += 1
            continue

        stripped = token[2:]

        if "=" in stripped:
            key, raw_value = stripped.split("=", 1)
        else:
            key = stripped
            if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                raw_value = tokens[index + 1]
                index += 1
            else:
                raw_value = "true"

        if key:
            overrides[key] = _parse_scalar(raw_value)

        index += 1

    return overrides


def _flatten_mapping(mapping: Mapping[str, Any], *, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}

    for key, value in mapping.items():
        key_str = str(key)

        if key_str.startswith("_"):
            continue

        full_key = f"{prefix}.{key_str}" if prefix else key_str

        if isinstance(value, Mapping):
            flat.update(_flatten_mapping(cast(Mapping[str, Any], value), prefix=full_key))
        else:
            flat[full_key] = value

    return flat


def _filter_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in overrides.items() if key.startswith(_ALLOWED_OVERRIDE_PREFIXES)
    }


def _set_nested(mapping: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")

    if any(part == "" for part in parts):
        raise ValueError(f"Invalid override key: {dotted_key!r}")

    node = mapping

    for part in parts[:-1]:
        existing = node.get(part)

        if existing is None:
            existing = {}
            node[part] = existing

        if not isinstance(existing, MutableMapping):
            raise ValueError(f"Cannot set {dotted_key!r}: {part!r} is not a mapping.")

        node = cast(MutableMapping[str, Any], existing)

    node[parts[-1]] = value


def _apply_overrides(
    params: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    trial_params = copy.deepcopy(dict(params))

    for key, value in sorted(overrides.items()):
        _set_nested(trial_params, key, value)

    return trial_params


def _get_nested(mapping: Mapping[str, Any], dotted_key: str, default: Any = "?") -> Any:
    node: Any = mapping

    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]

    return node


def _trial_name(params: Mapping[str, Any], run_id: str) -> str:
    return (
        f"lr={_get_nested(params, 'train.lr')}-"
        f"h={_get_nested(params, 'model.hidden_dim')}-"
        f"blocks={_get_nested(params, 'model.num_residual_blocks')}-"
        f"bs={_get_nested(params, 'train.batch_size')}-"
        f"ff={_get_nested(params, 'model.spatial_fourier_features')}-"
        f"{run_id}"
    )


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    number = float(value)
    return number if math.isfinite(number) else None


def _log_eval_metrics(run: Any, metrics: Mapping[str, Any]) -> None:
    log_payload: dict[str, float] = {}

    for key in ["test_swd_mean", "test_h3_jsd_mean", "top20_h3_recall_mean"]:
        value = _finite_float(metrics.get(key))
        if value is not None:
            log_payload[f"eval/{key}"] = value

    baselines = metrics.get("baselines")
    if isinstance(baselines, Mapping):
        for baseline_name, baseline_metrics in baselines.items():
            if not isinstance(baseline_metrics, Mapping):
                continue
            for key, raw_value in baseline_metrics.items():
                value = _finite_float(raw_value)
                if value is not None:
                    log_payload[f"baseline/{baseline_name}/{key}"] = value

    per_hour = metrics.get("per_hour")
    if isinstance(per_hour, Mapping):
        for hour, hour_metrics in per_hour.items():
            if not isinstance(hour_metrics, Mapping):
                continue

            try:
                hour_label = f"{int(str(hour)):02d}"
            except ValueError:
                hour_label = str(hour)

            for key, raw_value in hour_metrics.items():
                value = _finite_float(raw_value)
                if value is not None:
                    log_payload[f"eval/hour_{hour_label}/{key}"] = value

    if log_payload:
        run.log(log_payload)
        for key, value in log_payload.items():
            run.summary[key] = value


def _log_eval_figures(run: Any, figures_dir: Path) -> None:
    images: dict[str, Any] = {}

    for path in sorted(figures_dir.glob("*.png")):
        images[f"eval/figures/{path.stem}"] = wandb.Image(str(path))

    if images:
        run.log(images)


def _log_artifacts(run: Any, model_dir: Path, reports_dir: Path) -> None:
    enabled = os.getenv("FLOWTAXI_WANDB_LOG_ARTIFACTS", "0").lower() in {
        "1",
        "true",
        "yes",
    }

    if not enabled:
        return

    model_artifact = wandb.Artifact(f"flowtaxi-model-{run.id}", type="model")
    for path in [
        model_dir / "model.safetensors",
        model_dir / "metadata.json",
        model_dir / "normalizer.json",
    ]:
        if path.exists():
            model_artifact.add_file(str(path))
    run.log_artifact(model_artifact)

    eval_artifact = wandb.Artifact(f"flowtaxi-eval-{run.id}", type="evaluation")
    for path in [
        reports_dir / "metrics.json",
        reports_dir / "training_history.csv",
    ]:
        if path.exists():
            eval_artifact.add_file(str(path))

    figures_dir = reports_dir / "figures"
    if figures_dir.exists():
        for path in sorted(figures_dir.glob("*.png")):
            eval_artifact.add_file(str(path))

    run.log_artifact(eval_artifact)


def main(argv: Sequence[str] | None = None) -> None:
    args, unknown = _parse_args(argv)

    base_params = load_params(args.base_params)
    cli_overrides = _filter_overrides(_parse_unknown_overrides(unknown))

    project = os.getenv("WANDB_PROJECT", "flowtaxi-flow-matching")
    entity = os.getenv("WANDB_ENTITY") or None
    mode: Any = os.getenv("WANDB_MODE", "online")

    run = wandb.init(
        project=project,
        entity=entity,
        mode=mode,
        job_type="sweep-trial",
        group=args.group,
        tags=["sweep-trial", *args.tag],
    )

    try:
        wandb.define_metric("val/loss", summary="min")
        wandb.define_metric("eval/test_swd_mean", summary="min")
        wandb.define_metric("eval/test_h3_jsd_mean", summary="min")
        wandb.define_metric("eval/top20_h3_recall_mean", summary="max")

        wandb_overrides = _filter_overrides(_flatten_mapping(dict(run.config)))
        overrides = {**wandb_overrides, **cli_overrides}

        if overrides:
            cast(Any, run.config).update(overrides, allow_val_change=True)
        else:
            print("No W&B or CLI overrides found; running base params.yaml.")

        trial_params = _apply_overrides(base_params, overrides)

        sweep_id = os.getenv("WANDB_SWEEP_ID") or "manual"
        run_id = str(run.id)

        trial_dir = args.sweep_root / sweep_id / run_id
        model_dir = trial_dir / "model"
        reports_dir = trial_dir / "reports"
        figures_dir = reports_dir / "figures"

        model_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        normalizer_src = args.production_model_dir / "normalizer.json"
        if not normalizer_src.exists():
            raise FileNotFoundError(
                f"Missing {normalizer_src}. Run preprocessing first, e.g. "
                "`uv run dvc repro preprocess`."
            )
        shutil.copy2(normalizer_src, model_dir / "normalizer.json")

        trial_params_path = trial_dir / "params.yaml"
        OmegaConf.save(config=OmegaConf.create(trial_params), f=str(trial_params_path))

        (trial_dir / "overrides.json").write_text(
            json.dumps(overrides, indent=2, sort_keys=True) + "\n"
        )

        run.name = _trial_name(trial_params, run_id)
        cast(Any, run.config).update(
            {
                "trial_dir": str(trial_dir),
                "trial_params_path": str(trial_params_path),
            },
            allow_val_change=True,
        )

        run_training(
            params_file=trial_params_path,
            data_path=args.data_path,
            model_dir=model_dir,
            history_path=reports_dir / "training_history.csv",
            disable_wandb=False,
            wandb_run=run,
            finish_wandb=False,
        )

        metrics_path = reports_dir / "metrics.json"

        run_evaluation(
            params_file=trial_params_path,
            data_path=args.data_path,
            model_dir=model_dir,
            metrics_path=metrics_path,
            figures_dir=figures_dir,
        )

        metrics = json.loads(metrics_path.read_text())
        _log_eval_metrics(run, metrics)
        _log_eval_figures(run, figures_dir)
        _log_artifacts(run, model_dir, reports_dir)

        run.summary["trial_status"] = "finished"

    except BaseException as exc:
        run.summary["trial_status"] = "failed"
        run.summary["failure_type"] = type(exc).__name__
        raise

    finally:
        run.finish()


if __name__ == "__main__":
    main()
