"""DataPrep Node：数据格式检测 + 按需转换（支持多跳路径）。"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

from em_recon_agent.defaults import resolve_config_file
from em_recon_agent.state import AgentState
from em_recon_agent.tools.converter_registry import ConverterEntry, ConverterRegistry
from em_recon_agent.tools.data_detector import detect_data_format
from em_recon_agent.tools.factory import get_adapter

logger = logging.getLogger(__name__)

_CONVERTER_CONFIG = resolve_config_file("converters.yaml")


def _resolve_converter_script(script: str) -> Path:
    """Resolve bundled converter scripts relative to the installed package."""
    script_path = Path(script)
    if script_path.is_absolute():
        return script_path
    parts = script_path.parts
    if "scripts" in parts:
        script_path = Path(*parts[parts.index("scripts") :])
    else:
        script_path = Path("scripts") / script_path.name
    if script_path.parts and script_path.parts[0] == "scripts":
        return Path(__file__).resolve().parents[1] / script_path
    return Path(__file__).resolve().parents[1] / "scripts" / script_path.name


def _estimate_dir_size_gb(path: Path) -> float:
    """估算目录大小（GB）。"""
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total / (1024**3)


def _load_converter_registry() -> ConverterRegistry:
    """加载转换路由注册表。"""
    if not _CONVERTER_CONFIG.is_file():
        logger.warning("Converter config not found: %s", _CONVERTER_CONFIG)
        return ConverterRegistry()
    return ConverterRegistry.load(_CONVERTER_CONFIG)


def _run_single_step(
    entry: ConverterEntry,
    input_dir: Path,
    output_dir: Path,
) -> tuple[bool, str]:
    """执行单步转换。

    Returns:
        (success, error_message) — success=True 时 error_message 为空。
    """
    script_path = _resolve_converter_script(entry.script)

    if entry.env == "uv":
        cmd = [
            "uv", "run", "python",
            str(script_path),
            "--data-dir", str(input_dir),
            "--output-dir", str(output_dir),
        ]
    else:
        cmd = [
            "python",
            str(script_path),
            "--data-dir", str(input_dir),
            "--output-dir", str(output_dir),
        ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,
            cwd=str(Path.cwd()),
        )
    except subprocess.TimeoutExpired:
        return False, f"Step {entry.from_format}→{entry.to_format} timed out (3600s)"
    except OSError as e:
        return False, f"Step {entry.from_format}→{entry.to_format} failed to start: {e}"

    if result.returncode != 0:
        return False, f"Step {entry.from_format}→{entry.to_format} failed: {result.stderr}"

    return True, ""


def data_prep_node(state: AgentState) -> dict[str, Any]:
    """数据准备 Node：检测格式，按需转换（支持多跳路径）。

    流程:
        1. 检测 data_path 中的数据格式
        2. 获取 adapter 声明的 required_format
        3. 格式匹配 → 直接通过
        4. 格式不匹配 → BFS 查找转换路径（支持多跳）
        5. dry-run → 返回转换计划但不执行
        6. 非 dry-run → 逐步执行转换，返回 converted_data_path
    """
    logger.info("entering data_prep_node")

    data_path = state.get("data_path", "")
    tool_group = state.get("selected_tool_group", "")
    dry_run = state.get("dry_run", False)

    if not data_path or not tool_group or tool_group == "none":
        return {"data_format_detected": "unknown", "data_converted": False}

    # 1. 检测数据格式
    detected_format = detect_data_format(data_path)
    logger.info("Detected data format: %s", detected_format)

    # 2. 获取 adapter 的 required_format
    try:
        adapter = get_adapter(tool_group)
    except ValueError:
        logger.warning("Adapter not found for '%s', skipping data prep", tool_group)
        return {"data_format_detected": detected_format, "data_converted": False}

    required_format = adapter.required_format
    logger.info("Adapter '%s' requires format: %s", tool_group, required_format)

    # 3. 格式已匹配，无需转换
    if required_format == "any" or detected_format == required_format:
        logger.info("Data format already matches, no conversion needed")
        return {
            "data_format_detected": detected_format,
            "data_converted": False,
        }

    # 4. BFS 查找转换路径（支持多跳）
    registry = _load_converter_registry()
    path = registry.find_path(detected_format, required_format)
    if path is None:
        logger.warning("No conversion path: %s → %s", detected_format, required_format)
        return {
            "data_format_detected": detected_format,
            "data_converted": False,
            "conversion_error": f"No conversion path: {detected_format} → {required_format}",
        }

    # 5. 构建转换计划
    data_path_obj = Path(data_path)
    file_size_gb = _estimate_dir_size_gb(data_path_obj)

    steps: list[dict[str, Any]] = []
    current_input = data_path_obj
    total_eta = 0.0

    for i, entry in enumerate(path):
        step_name = f"{entry.from_format}_to_{entry.to_format}"
        if len(path) == 1:
            output_dir = data_path_obj.parent / f"{data_path_obj.name}_converted_{required_format}"
        else:
            output_dir = data_path_obj.parent / f"{data_path_obj.name}_step{i}_{step_name}"

        step_eta = entry.estimate_eta(file_size_gb)
        total_eta += step_eta
        steps.append({
            "step": i + 1,
            "from": entry.from_format,
            "to": entry.to_format,
            "script": entry.script,
            "input_dir": str(current_input),
            "output_dir": str(output_dir),
            "estimated_eta_seconds": step_eta,
        })
        current_input = output_dir

    final_output_dir = steps[-1]["output_dir"]
    path_desc = " → ".join([detected_format] + [s["to"] for s in steps])
    conversion_plan: dict[str, Any] = {
        "from": detected_format,
        "to": required_format,
        "path": path_desc,
        "hops": len(steps),
        "steps": steps,
        "input_dir": str(data_path_obj),
        "output_dir": final_output_dir,
        "estimated_eta_seconds": total_eta,
    }

    # 6. dry-run 模式：返回计划但不执行
    if dry_run:
        logger.info("DRY-RUN: conversion plan: %s (%d hops)", conversion_plan["path"], len(steps))
        return {
            "data_format_detected": detected_format,
            "data_converted": False,
            "conversion_plan": conversion_plan,
        }

    # 7. 逐步执行转换
    logger.info("Executing conversion path: %s (%d hops)", path_desc, len(steps))

    for i, step in enumerate(steps):
        entry = path[i]
        input_dir = Path(step["input_dir"])
        output_dir = Path(step["output_dir"])

        logger.info(
            "Step %d/%d: %s → %s (%s)",
            i + 1, len(steps), entry.from_format, entry.to_format, entry.script,
        )

        success, error = _run_single_step(entry, input_dir, output_dir)
        if not success:
            logger.error("Conversion failed at step %d: %s", i + 1, error)
            return {
                "data_format_detected": detected_format,
                "data_converted": False,
                "conversion_error": error,
                "conversion_plan": conversion_plan,
            }

    logger.info("Conversion path complete, final output: %s", final_output_dir)
    return {
        "data_format_detected": detected_format,
        "data_converted": True,
        "converted_data_path": final_output_dir,
        "conversion_plan": conversion_plan,
    }


def route_after_data_prep(state: AgentState) -> str:
    """路由条件：data_prep 之后，转换失败则提前终止。"""
    if state.get("conversion_error"):
        logger.warning(
            "Data conversion failed, aborting pipeline: %s",
            state["conversion_error"],
        )
        return "__end__"
    return "env_manager"
