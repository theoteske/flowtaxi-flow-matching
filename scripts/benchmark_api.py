from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("Cannot compute a percentile of an empty list.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1].")

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower

    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the FlowTaxi /api/v1/generate endpoint."
    )

    parser.add_argument("--api-url", default="http://localhost:8080")
    parser.add_argument("--target-hour", type=int, default=18)
    parser.add_argument("--n-samples", type=int, default=800)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--trajectory-stride", type=int, default=2)
    parser.add_argument("--solver", choices=["euler", "midpoint", "rk4"], default="midpoint")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--label", default="Cloud Run CPU")
    parser.add_argument("--output-json", type=Path, default=None)

    args = parser.parse_args()

    if args.requests <= 0:
        parser.error("--requests must be positive.")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative.")

    return args


def build_payload(args: argparse.Namespace, request_index: int) -> dict[str, Any]:
    seed = args.seed

    if args.vary_seed:
        seed = args.seed + request_index

    return {
        "target_hour": args.target_hour,
        "solver": args.solver,
        "n_samples": args.n_samples,
        "steps": args.steps,
        "trajectory_stride": args.trajectory_stride,
        "seed": seed,
    }


def run_generate_request(
    client: httpx.Client,
    *,
    api_url: str,
    payload: dict[str, Any],
) -> float:
    started = time.perf_counter()

    response = client.post(f"{api_url}/api/v1/generate", json=payload)
    response.raise_for_status()

    body = response.json()

    trajectory = body.get("trajectory")
    metadata = body.get("metadata")

    if not isinstance(trajectory, list) or not trajectory:
        raise ValueError("Response did not contain a non-empty trajectory.")
    if not isinstance(metadata, dict):
        raise ValueError("Response did not contain metadata.")

    return (time.perf_counter() - started) * 1000.0


def summarize(
    *,
    args: argparse.Namespace,
    api_url: str,
    latencies_ms: list[float],
    errors: list[str],
) -> dict[str, Any]:
    success_count = len(latencies_ms)
    failure_count = len(errors)
    total_count = success_count + failure_count

    result: dict[str, Any] = {
        "api_url": api_url,
        "label": args.label,
        "payload": {
            "target_hour": args.target_hour,
            "n_samples": args.n_samples,
            "steps": args.steps,
            "trajectory_stride": args.trajectory_stride,
            "solver": args.solver,
        },
        "requests": args.requests,
        "successful_requests": success_count,
        "failed_requests": failure_count,
        "error_rate": round(failure_count / total_count, 4) if total_count else 1.0,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "mean_latency_ms": None,
        "min_latency_ms": None,
        "max_latency_ms": None,
    }

    if latencies_ms:
        result.update(
            {
                "p50_latency_ms": round(percentile(latencies_ms, 0.50), 2),
                "p95_latency_ms": round(percentile(latencies_ms, 0.95), 2),
                "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
                "min_latency_ms": round(min(latencies_ms), 2),
                "max_latency_ms": round(max(latencies_ms), 2),
            }
        )

    if errors:
        result["sample_errors"] = errors[:5]

    return result


def main() -> int:
    args = parse_args()
    api_url = str(args.api_url).rstrip("/")

    latencies_ms: list[float] = []
    errors: list[str] = []

    timeout = httpx.Timeout(args.timeout)

    with httpx.Client(timeout=timeout) as client:
        for warmup_index in range(args.warmup):
            payload = build_payload(args, warmup_index)

            try:
                run_generate_request(client, api_url=api_url, payload=payload)
            except (httpx.HTTPError, ValueError) as exc:
                raise SystemExit(f"Warmup request failed: {exc}") from exc

        for request_index in range(args.requests):
            payload = build_payload(args, request_index)

            try:
                latency_ms = run_generate_request(client, api_url=api_url, payload=payload)
                latencies_ms.append(latency_ms)
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

    result = summarize(
        args=args,
        api_url=api_url,
        latencies_ms=latencies_ms,
        errors=errors,
    )

    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n")

    if latencies_ms:
        print("\nMarkdown table row:")
        print(
            "| "
            f"{args.label} | "
            f"{args.n_samples} | "
            f"{args.steps} | "
            f"{args.solver} | "
            f"{result['p50_latency_ms']} ms | "
            f"{result['p95_latency_ms']} ms |"
        )

    return 0 if latencies_ms else 1


if __name__ == "__main__":
    raise SystemExit(main())
