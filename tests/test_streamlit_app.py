from __future__ import annotations

import ast
from pathlib import Path

import httpx
from apps.streamlit_app.app import (
    _dataset_options,
    _doc_reference,
    _format_api_error,
    _frame_times,
    _markdown_link,
    _nearest_frame_index,
    _returned_counts,
    _safe_index,
    _short_sha,
)

APP_PATH = Path(__file__).resolve().parents[1] / "apps" / "streamlit_app" / "app.py"


def _source() -> str:
    return APP_PATH.read_text(encoding="utf-8")


def _tree() -> ast.Module:
    return ast.parse(_source())


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)

        if isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)

    return modules


def _function_defs(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    functions: dict[str, ast.FunctionDef] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = node

    return functions


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id

    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        return f"{call.func.value.id}.{call.func.attr}"

    return None


class _GenerateAndSliderVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.generate_call_lines: list[int] = []
        self.flow_time_slider_lines: list[int] = []

    def visit_Call(self, node: ast.Call) -> None:
        if _call_name(node) == "generate_trajectory":
            self.generate_call_lines.append(node.lineno)

        if _call_name(node) == "st.slider" and node.args:
            first_arg = node.args[0]
            if (
                isinstance(first_arg, ast.Constant)
                and isinstance(first_arg.value, str)
                and "Flow time" in first_arg.value
            ):
                self.flow_time_slider_lines.append(node.lineno)

        self.generic_visit(node)


def test_streamlit_app_has_no_torch_or_ml_imports() -> None:
    modules = _imported_modules(_tree())

    forbidden = {
        module
        for module in modules
        if module == "torch"
        or module.startswith("torch.")
        or module == "flowtaxi.ml"
        or module.startswith("flowtaxi.ml.")
    }

    assert forbidden == set()


def test_api_fetch_functions_are_cache_wrapped() -> None:
    functions = _function_defs(_tree())

    for function_name in {"fetch_metadata", "generate_trajectory", "fetch_reference"}:
        function = functions[function_name]
        decorators = {ast.unparse(decorator) for decorator in function.decorator_list}

        assert any(decorator.startswith("st.cache_data") for decorator in decorators)


def test_generation_payload_excludes_flow_time() -> None:
    source = _source()
    functions = _function_defs(ast.parse(source))
    payload_function = functions["build_generation_payload"]

    arg_names = {arg.arg for arg in payload_function.args.args}
    arg_names.update(arg.arg for arg in payload_function.args.kwonlyargs)

    forbidden_args = {"t", "t_value", "flow_time", "frame_idx", "frame_index"}
    assert arg_names.isdisjoint(forbidden_args)

    payload_source = ast.get_source_segment(source, payload_function) or ""
    assert "flow_time" not in payload_source
    assert "frame_idx" not in payload_source


def test_generate_call_occurs_before_flow_time_slider_section() -> None:
    visitor = _GenerateAndSliderVisitor()
    visitor.visit(_tree())

    assert visitor.generate_call_lines
    assert visitor.flow_time_slider_lines
    assert max(visitor.generate_call_lines) < min(visitor.flow_time_slider_lines)


def test_returned_counts_calculation() -> None:
    frames, total_points = _returned_counts(steps=48, trajectory_stride=2, n_samples=800)
    assert frames == 25
    assert total_points == 20000


def test_frame_times_calculation() -> None:
    times = _frame_times(steps=4, trajectory_stride=2)
    assert times == [0.0, 0.5, 1.0]

    zero_times = _frame_times(steps=0, trajectory_stride=1)
    assert zero_times == [0.0]


def test_nearest_frame_index_selection() -> None:
    frame_times = [0.0, 0.5, 1.0]
    assert _nearest_frame_index(0.0, frame_times) == 0
    assert _nearest_frame_index(0.48, frame_times) == 1
    assert _nearest_frame_index(0.9, frame_times) == 2
    assert _nearest_frame_index(0.5, []) == 0


def test_safe_index_utility() -> None:
    options = ["euler", "midpoint", "rk4"]
    assert _safe_index(options, "midpoint") == 1
    assert _safe_index(options, "unknown") == 0


def test_short_sha_formatting() -> None:
    assert _short_sha("1234567890abcdef") == "1234567890ab"
    assert _short_sha(None) == "unknown"


def test_markdown_link_formatting() -> None:
    assert (
        _markdown_link("W&B report", "https://wandb.ai/example")
        == "[W&B report](https://wandb.ai/example)"
    )
    assert _markdown_link("W&B report", None) == "W&B report: TBD"


def test_doc_reference_formatting() -> None:
    ref = _doc_reference("Model card", "docs/model_card.md")
    assert "Model card" in ref
    assert "docs/model_card.md" in ref


def test_format_api_error_formatting() -> None:
    req = httpx.Request("GET", "http://localhost:8080/health")
    resp = httpx.Response(503, json={"detail": "Service unavailable"}, request=req)
    err = httpx.HTTPStatusError("503 error", request=req, response=resp)

    msg = _format_api_error(err)
    assert "503" in msg
    assert "Service unavailable" in msg

    conn_err = httpx.RequestError("Connection refused", request=req)
    conn_msg = _format_api_error(conn_err)
    assert "Could not reach FlowTaxi API" in conn_msg


def test_dataset_options_extraction() -> None:
    metadata = {
        "datasets": [
            {"id": "nyc_taxi_manhattan_weekday", "name": "NYC Taxi Manhattan"},
            "invalid_item",
        ]
    }
    options, names = _dataset_options(metadata)
    assert options == ["nyc_taxi_manhattan_weekday"]
    assert names["nyc_taxi_manhattan_weekday"] == "NYC Taxi Manhattan"
