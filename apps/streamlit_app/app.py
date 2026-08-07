from __future__ import annotations

import json
import math
import os
from typing import Any, cast

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = (os.getenv("FLOWTAXI_API_URL") or "http://localhost:8080").rstrip("/")
STREAMLIT_URL = (os.getenv("FLOWTAXI_STREAMLIT_URL") or "").strip()
API_DOCS_URL = (os.getenv("FLOWTAXI_API_DOCS_URL") or "").strip() or f"{API_URL}/docs"
WANDB_REPORT_URL = (os.getenv("FLOWTAXI_WANDB_REPORT_URL") or "").strip()
GITHUB_URL = (os.getenv("FLOWTAXI_GITHUB_URL") or "").strip().rstrip("/")

METADATA_TIMEOUT_S = 20.0
GENERATE_TIMEOUT_S = 60.0
REFERENCE_TIMEOUT_S = 30.0

DEFAULT_MAP_CENTER = {"lat": 40.758, "lon": -73.9855}
DEFAULT_MAP_ZOOM = 11


@st.cache_data(ttl=300, show_spinner=False)
def fetch_metadata() -> dict[str, Any]:
    response = httpx.get(f"{API_URL}/api/v1/metadata", timeout=METADATA_TIMEOUT_S)
    response.raise_for_status()
    payload: dict[str, Any] = cast(dict[str, Any], response.json())
    return payload


@st.cache_data(ttl=300, show_spinner=True)
def generate_trajectory(payload: dict[str, Any]) -> dict[str, Any]:
    response = httpx.post(
        f"{API_URL}/api/v1/generate",
        json=payload,
        timeout=GENERATE_TIMEOUT_S,
    )
    response.raise_for_status()
    res: dict[str, Any] = cast(dict[str, Any], response.json())
    return res


@st.cache_data(ttl=300, show_spinner=False)
def fetch_reference(target_hour: int, n_points: int, seed: int) -> dict[str, Any]:
    response = httpx.get(
        f"{API_URL}/api/v1/reference",
        params={
            "target_hour": target_hour,
            "n_points": n_points,
            "seed": seed,
        },
        timeout=REFERENCE_TIMEOUT_S,
    )
    response.raise_for_status()
    ref: dict[str, Any] = cast(dict[str, Any], response.json())
    return ref


def build_generation_payload(
    *,
    dataset: str,
    target_hour: int,
    solver: str,
    n_samples: int,
    steps: int,
    trajectory_stride: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "target_hour": target_hour,
        "solver": solver,
        "n_samples": n_samples,
        "steps": steps,
        "trajectory_stride": trajectory_stride,
        "seed": seed,
    }


def _returned_counts(*, steps: int, trajectory_stride: int, n_samples: int) -> tuple[int, int]:
    frames = math.ceil(steps / trajectory_stride) + 1
    return frames, frames * n_samples


def _frame_times(*, steps: int, trajectory_stride: int) -> list[float]:
    if steps <= 0:
        return [0.0]

    stride = max(trajectory_stride, 1)
    step_indices = [0]
    step_indices.extend(range(stride, steps + 1, stride))

    if step_indices[-1] != steps:
        step_indices.append(steps)

    return [step / steps for step in step_indices]


def _nearest_frame_index(t_value: float, frame_times: list[float]) -> int:
    if not frame_times:
        return 0

    return min(
        range(len(frame_times)),
        key=lambda index: abs(frame_times[index] - t_value),
    )


def _safe_index(options: list[str], value: str) -> int:
    try:
        return options.index(value)
    except ValueError:
        return 0


def _short_sha(value: str | None, *, chars: int = 12) -> str:
    if not value:
        return "unknown"

    return value[:chars]


def _markdown_link(label: str, url: str | None) -> str:
    if url:
        return f"[{label}]({url})"

    return f"{label}: TBD"


def _doc_reference(label: str, path: str) -> str:
    if GITHUB_URL:
        return f"[{label}]({GITHUB_URL}/blob/main/{path})"

    return f"{label}: `{path}`"


def _format_api_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            payload = exc.response.json()
        except ValueError:
            detail: Any = exc.response.text
        else:
            detail = payload.get("detail", payload) if isinstance(payload, dict) else payload

        return f"FlowTaxi API returned HTTP {exc.response.status_code}: {detail}"

    if isinstance(exc, httpx.RequestError):
        return f"Could not reach FlowTaxi API at `{API_URL}`: {exc}"

    return str(exc)


def _dataset_options(metadata: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    options: list[str] = []
    names: dict[str, str] = {}

    datasets = metadata.get("datasets", [])
    if not isinstance(datasets, list):
        return options, names

    for item in datasets:
        if not isinstance(item, dict):
            continue

        dataset_id = str(item.get("id", ""))
        if not dataset_id:
            continue

        options.append(dataset_id)
        names[dataset_id] = str(item.get("name", dataset_id))

    return options, names


def main() -> None:
    st.set_page_config(
        page_title="FlowTaxi",
        page_icon="🚕",
        layout="wide",
    )

    st.title("🚕 FlowTaxi: Conditional Flow Matching for NYC Taxi Demand")
    st.caption(
        "A continuous-time generative model transports Gaussian noise into Manhattan "
        "taxi drop-off locations conditioned on weekday hour."
    )

    try:
        metadata = fetch_metadata()
    except (httpx.HTTPError, ValueError) as exc:
        st.error(_format_api_error(exc))
        st.info("Start the backend locally with `make api`, then refresh this page.")
        st.stop()

    defaults = metadata.get("defaults", {})
    limits = metadata.get("limits", {})
    metadata_model = metadata.get("model", {})
    if not isinstance(metadata_model, dict):
        metadata_model = {}

    dataset_ids, dataset_names = _dataset_options(metadata)
    if not dataset_ids:
        st.error("The API metadata response did not include any datasets.")
        st.stop()

    solvers = [str(solver) for solver in metadata.get("solvers", ["euler", "midpoint", "rk4"])]
    if not solvers:
        solvers = ["euler", "midpoint", "rk4"]

    max_samples = int(limits.get("max_samples", 2_000))
    max_steps = int(limits.get("max_steps", 256))
    max_returned_points = int(limits.get("max_returned_points", 100_000))
    max_reference_points = int(limits.get("max_reference_points", 2_000))

    with st.sidebar:
        st.header("Control Room")

        with st.form("flow_generation_form"):
            dataset = st.selectbox(
                "Target distribution",
                options=dataset_ids,
                index=0,
                format_func=lambda dataset_id: str(dataset_names.get(dataset_id, dataset_id)),
            )

            target_hour = st.slider(
                "Target weekday hour",
                min_value=0,
                max_value=23,
                value=int(defaults.get("target_hour", 18)),
                step=1,
                format="%d:00",
            )

            quality = st.radio(
                "Quality preset",
                options=["Fast", "High quality", "Custom"],
                horizontal=False,
            )

            if quality == "Fast":
                solver = "midpoint" if "midpoint" in solvers else solvers[0]
                steps = min(32, max_steps)
                st.caption(f"Preset: `{solver}` solver, `{steps}` ODE steps.")
            elif quality == "High quality":
                solver = "rk4" if "rk4" in solvers else solvers[0]
                steps = min(64, max_steps)
                st.caption(f"Preset: `{solver}` solver, `{steps}` ODE steps.")
            else:
                default_solver = str(defaults.get("solver", "midpoint"))
                solver = st.selectbox(
                    "ODE solver",
                    options=solvers,
                    index=_safe_index(solvers, default_solver),
                )
                steps = st.slider(
                    "ODE steps",
                    min_value=8,
                    max_value=max_steps,
                    value=min(max(int(defaults.get("steps", 48)), 8), max_steps),
                    step=8,
                )

            min_samples = 50
            n_samples = st.slider(
                "Particles",
                min_value=min_samples,
                max_value=max_samples,
                value=min(max(int(defaults.get("n_samples", 800)), min_samples), max_samples),
                step=50,
            )

            trajectory_stride = st.slider(
                "Trajectory stride",
                min_value=1,
                max_value=16,
                value=min(max(int(defaults.get("trajectory_stride", 2)), 1), 16),
                step=1,
                help="Higher stride returns fewer trajectory frames and smaller responses.",
            )

            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=2_147_483_647,
                value=123,
                step=1,
            )

            returned_frames, returned_points = _returned_counts(
                steps=int(steps),
                trajectory_stride=int(trajectory_stride),
                n_samples=int(n_samples),
            )

            st.caption(
                f"Response size: {returned_frames:,} frames x {int(n_samples):,} particles "
                f"= {returned_points:,} lon/lat points."
            )

            response_too_large = returned_points > max_returned_points
            if response_too_large:
                st.error(
                    "This request exceeds the API response-size limit. "
                    "Reduce particles or steps, or increase trajectory stride."
                )

            submitted = st.form_submit_button(
                "Generate New Flow",
                type="primary",
                disabled=response_too_large,
            )

        st.divider()
        st.caption(f"FastAPI backend: `{API_URL}`")

    payload = build_generation_payload(
        dataset=str(dataset),
        target_hour=int(target_hour),
        solver=str(solver),
        n_samples=int(n_samples),
        steps=int(steps),
        trajectory_stride=int(trajectory_stride),
        seed=int(seed),
    )

    if response_too_large and "result" not in st.session_state:
        st.stop()

    should_generate = (submitted or "result" not in st.session_state) and not response_too_large

    if should_generate:
        with st.spinner("Solving neural ODE and returning full trajectory..."):
            try:
                st.session_state["result"] = generate_trajectory(payload)
                st.session_state["active_payload"] = payload
            except (httpx.HTTPError, ValueError) as exc:
                st.error(_format_api_error(exc))

                if "result" not in st.session_state:
                    st.stop()

                st.warning("Showing the previous successful trajectory.")

    if "result" not in st.session_state:
        st.stop()

    result = st.session_state["result"]
    active_payload = st.session_state.get("active_payload", payload)

    if not isinstance(active_payload, dict):
        active_payload = payload

    trajectory = result.get("trajectory", [])
    meta = result.get("metadata", {})

    if not isinstance(meta, dict):
        meta = {}

    if not isinstance(trajectory, list) or not trajectory:
        st.error("The API returned an empty or invalid trajectory.")
        st.stop()

    active_steps = int(active_payload.get("steps", meta.get("steps_computed", 1)))
    active_stride = int(active_payload.get("trajectory_stride", 1))
    active_hour = int(active_payload.get("target_hour", meta.get("target_hour", 18)))
    active_samples = int(active_payload.get("n_samples", meta.get("n_samples", 0)))
    active_solver = str(active_payload.get("solver", meta.get("solver", "unknown")))
    active_seed = int(active_payload.get("seed", 0))

    frame_times = _frame_times(steps=active_steps, trajectory_stride=active_stride)
    if len(frame_times) != len(trajectory):
        denominator = max(len(trajectory) - 1, 1)
        frame_times = [index / denominator for index in range(len(trajectory))]

    model_sha = meta.get("model_sha256") or metadata_model.get("model_sha256")
    model_sha_text = str(model_sha) if model_sha else "unknown"

    with st.container(border=True):
        st.subheader("Performance")
        metric_cols = st.columns(6)

        metric_cols[0].metric("Latency", f"{float(meta.get('inference_time_ms', 0.0)):.0f} ms")
        metric_cols[1].metric("Hour", f"{active_hour:02d}:00")
        metric_cols[2].metric("Particles", f"{active_samples:,}")
        metric_cols[3].metric("Steps", f"{active_steps:,}")
        metric_cols[4].metric("Frames", f"{len(trajectory):,}")
        metric_cols[5].metric("Model SHA", _short_sha(model_sha_text))

        st.caption(f"Solver: `{active_solver}` · trajectory returned once and cached client-side.")

    controls_col, time_col = st.columns([1, 2])

    with controls_col:
        display_mode = st.radio(
            "Map layer",
            options=["Generated", "Actual held-out", "Both"],
            horizontal=False,
        )

    with time_col:
        t_value = st.slider(
            "Flow time $t$",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.01,
            help=(
                "This slider selects a local frame from the already-returned trajectory. "
                "It does not call the backend."
            ),
        )

    frame_idx = _nearest_frame_index(float(t_value), frame_times)
    actual_t = frame_times[frame_idx]
    generated_frame = trajectory[frame_idx]

    st.caption(
        f"Displaying returned frame {frame_idx + 1:,}/{len(trajectory):,} "
        f"at approximately t={actual_t:.3f}."
    )

    fig = go.Figure()

    scatter_cls = getattr(go, "Scattermap", getattr(go, "Scattermapbox", None))
    map_layout_key = "map" if hasattr(go, "Scattermap") else "mapbox"

    if display_mode in {"Generated", "Both"} and scatter_cls is not None:
        generated_df = pd.DataFrame(generated_frame, columns=["lon", "lat"])

        fig.add_trace(
            scatter_cls(
                lon=generated_df["lon"],
                lat=generated_df["lat"],
                mode="markers",
                name=f"Generated t={actual_t:.2f}",
                marker={"size": 6, "color": "#00E5FF", "opacity": 0.72},
            )
        )

    if display_mode in {"Actual held-out", "Both"} and scatter_cls is not None:
        try:
            reference = fetch_reference(
                target_hour=active_hour,
                n_points=min(active_samples, max_reference_points),
                seed=active_seed,
            )
        except (httpx.HTTPError, ValueError) as exc:
            st.warning(f"Could not load held-out reference points: {_format_api_error(exc)}")
        else:
            actual_df = pd.DataFrame(reference["points"], columns=["lon", "lat"])

            fig.add_trace(
                scatter_cls(
                    lon=actual_df["lon"],
                    lat=actual_df["lat"],
                    mode="markers",
                    name="Held-out actual",
                    marker={"size": 5, "color": "#FFB000", "opacity": 0.55},
                )
            )

    layout_kwargs: dict[str, Any] = {
        "height": 720,
        map_layout_key: {
            "style": "carto-darkmatter",
            "center": DEFAULT_MAP_CENTER,
            "zoom": DEFAULT_MAP_ZOOM,
        },
        "margin": {"r": 0, "t": 0, "l": 0, "b": 0},
        "legend": {"orientation": "h", "y": 0.02, "x": 0.02},
    }

    fig.update_layout(**layout_kwargs)

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": True},
    )

    wandb_url = WANDB_REPORT_URL or str(
        meta.get("wandb_run_url") or metadata_model.get("wandb_run_url") or ""
    )

    live_links = " | ".join(
        [
            _markdown_link("Streamlit demo", STREAMLIT_URL),
            _markdown_link("FastAPI docs", API_DOCS_URL),
            _markdown_link("W&B report", wandb_url),
            _markdown_link("GitHub repo", GITHUB_URL),
        ]
    )

    model_card = _doc_reference("Model card", "docs/model_card.md")
    data_card = _doc_reference("Data card", "docs/data_card.md")

    with st.expander("Technical Details"):
        st.markdown(
            rf"""
### Live links

{live_links}

### Architecture

`Streamlit UI -> FastAPI API -> PyTorch Conditional Vector Field -> Neural ODE Solver`

### Serving design

- The backend solves the neural ODE and returns the full trajectory once.
- The Streamlit app stores the active trajectory in `st.session_state`.
- `st.cache_data` caches metadata, generated trajectories, and held-out reference points.
- Dragging the flow-time slider only selects a local returned frame.
- Model weights are served from `safetensors`, not pickle.

### MLOps

- DVC versions data/model artifacts and the reproducible pipeline.
- W&B tracks training runs, plots, metrics, and reports.
- Model SHA256: `{model_sha_text}`
- {model_card}
- {data_card}

### Core sampling equation

The backend solves:

$$
\\frac{{dx_t}}{{dt}} = v_\\theta(x_t, t, c)
$$

where \(c\) is the selected weekday hour.
"""
        )

        model_config = metadata_model.get("model_config")
        if isinstance(model_config, dict):
            st.markdown("### Served model configuration")
            st.code(json.dumps(model_config, indent=2, sort_keys=True), language="json")


if __name__ == "__main__":
    main()
