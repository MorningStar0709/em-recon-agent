"""验证器 Node：检查产物 + 条件路由。

MVP 验证标准：
- exit_code == 0 → pass
- exit_code != 0 且 retryable → fail（可重试）
- exit_code != 0 且 not retryable → fail（不可重试）

条件路由：
- pass → evaluator（质量评估）
- fail 且 current_step <= 1 → executor（最多重试 1 次）
- 其他 → evaluator
"""

from __future__ import annotations

import logging
from pathlib import Path

from em_recon_agent.state import AgentState, VerificationCheck, VerificationResult
from em_recon_agent.tools.base import check_empty_output

logger = logging.getLogger(__name__)


def _run_checks(state: AgentState) -> list[VerificationCheck]:
    """执行验证检查。

    MVP 阶段仅检查退出码、错误码和输出产物非空。
    TODO: 后续阶段补充以下验证项：
    - 标签有效性：输出标签数量 > 0
    - 格式正确：HDF5/NPY 可正常读取，shape 符合预期
    - 文件存在性：outputs 中引用的文件路径实际存在于磁盘
    """
    checks: list[VerificationCheck] = []

    steps = state.get("execution_steps", [])
    if not steps:
        checks.append(
            VerificationCheck(
                name="execution_exists",
                passed=False,
                detail="No execution steps found",
            )
        )
        return checks

    last_step = steps[-1]

    # 检查 1: 退出码
    checks.append(
        VerificationCheck(
            name="exit_code",
            passed=last_step.exit_code == 0,
            detail=f"exit_code={last_step.exit_code}",
        )
    )

    # 检查 2: 错误码
    checks.append(
        VerificationCheck(
            name="error_code",
            passed=last_step.error_code is None,
            detail=f"error_code={last_step.error_code}",
        )
    )

    # 检查 3: 有输出产物（MVP: 检查 outputs 非空）
    has_outputs = bool(last_step.outputs)
    checks.append(
        VerificationCheck(
            name="has_outputs",
            passed=has_outputs,
            detail=f"outputs={list(last_step.outputs.keys()) if has_outputs else '[]'}",
        )
    )

    # 检查 4: 输出内容有效性（检测空输出/缺失值）
    if has_outputs:
        eo_code, _eo_retryable, eo_hints = check_empty_output(last_step.outputs)
        checks.append(
            VerificationCheck(
                name="output_validity",
                passed=eo_code is None,
                detail=eo_hints[0] if eo_hints else "outputs valid",
            )
        )

    # 检查 5: 输出文件存在性（output_files 中引用的路径实际存在于磁盘）
    output_files = last_step.outputs.get("output_files", [])
    if output_files:
        _append_output_file_checks(checks, output_files)

    # 检查 6: output_folder 存在性（nnUNet predict 产出）
    # dry-run 模式跳过文件/目录存在性检查（产物尚未创建）
    is_dry_run = state.get("dry_run", False)
    if not is_dry_run:
        output_folder = last_step.outputs.get("output_folder")
        if output_folder:
            folder_exists = Path(output_folder).is_dir()
            checks.append(
                VerificationCheck(
                    name="output_folder_exists",
                    passed=folder_exists,
                    detail=f"folder={'exists' if folder_exists else 'NOT_FOUND'}: {output_folder}",
                )
            )
            if folder_exists:
                files = list(Path(output_folder).glob("*.nii.gz"))
                checks.append(
                    VerificationCheck(
                        name="output_folder_has_files",
                        passed=len(files) > 0,
                        detail=f"NIfTI files: {len(files)}",
                    )
                )

    return checks


def _check_file_exists(path: str) -> VerificationCheck:
    """检查文件路径实际存在于磁盘。"""
    exists = Path(path).is_file()
    return VerificationCheck(
        name="output_file_exists",
        passed=exists,
        detail=f"path={'exists' if exists else 'NOT_FOUND'}: {path}",
    )


def _check_hdf5_readable(path: str) -> VerificationCheck:
    """检查 HDF5 文件可正常打开并读取 shape。"""
    try:
        import h5py

        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            if not keys:
                return VerificationCheck(
                    name="output_file_readable",
                    passed=False,
                    detail=f"HDF5 has no datasets: {path}",
                )
            # 检查第一个数据集可读
            d = f[keys[0]]
            assert isinstance(d, h5py.Dataset), f"Expected Dataset, got {type(d)}"
            shape = d.shape
            dtype = str(d.dtype)
            return VerificationCheck(
                name="output_file_readable",
                passed=True,
                detail=f"HDF5 OK: datasets={keys}, shape={shape}, dtype={dtype}",
            )
    except ImportError:
        return VerificationCheck(
            name="output_file_readable",
            passed=False,
            detail="h5py not available",
        )
    except Exception as e:
        return VerificationCheck(
            name="output_file_readable",
            passed=False,
            detail=f"HDF5 read error: {e}",
        )


def _check_hdf5_has_content(path: str) -> VerificationCheck:
    """检查 HDF5 内容有效（非空、非全零）。

    对于概率图：检查值在合理范围 [0, 1] 内。
    对于实例标签：检查 unique values > 1。
    """
    try:
        import h5py
        import numpy as np

        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            if not keys:
                return VerificationCheck(
                    name="output_has_content",
                    passed=False,
                    detail=f"No datasets in HDF5: {path}",
                )
            d = f[keys[0]]
            assert isinstance(d, h5py.Dataset), f"Expected Dataset, got {type(d)}"
            # 仅对小体积数据做全量检查（< 100MB）
            if d.size > 100_000_000:
                return VerificationCheck(
                    name="output_has_content",
                    passed=True,
                    detail=f"Large volume skipped (size={d.size}), shape={d.shape}",
                )
            data: np.ndarray = d[()]  # type: ignore[assignment]
            if data.size == 0:
                return VerificationCheck(
                    name="output_has_content",
                    passed=False,
                    detail=f"Empty dataset: {path}",
                )
            # 概率图检查：值在 [0, 1] 范围
            if np.issubdtype(data.dtype, np.floating):
                vmin, vmax = float(data.min()), float(data.max())
                in_range = 0.0 <= vmin <= vmax <= 1.0
                return VerificationCheck(
                    name="output_has_content",
                    passed=in_range,
                    detail=f"float volume: min={vmin:.4f}, max={vmax:.4f}, shape={data.shape}",
                )
            # 整数标签检查：unique values > 1
            unique = int(np.unique(data).size)
            return VerificationCheck(
                name="output_has_content",
                passed=unique > 1,
                detail=f"label volume: unique_values={unique}, shape={data.shape}",
            )
    except ImportError:
        return VerificationCheck(
            name="output_has_content",
            passed=False,
            detail="Required lib (h5py/numpy) not available",
        )
    except Exception as e:
        return VerificationCheck(
            name="output_has_content",
            passed=False,
            detail=f"Content check error: {e}",
        )


def _append_output_file_checks(checks: list[VerificationCheck], paths: list[str]) -> None:
    """对输出文件列表追加三项验证检查。

    对每个文件执行存在性、可读性和内容有效性检查。
    只检查列表中的第一个文件（避免对大体积数据集重复扫描）。
    """
    target = paths[0]
    checks.append(_check_file_exists(target))
    if Path(target).is_file():
        checks.append(_check_hdf5_readable(target))
        checks.append(_check_hdf5_has_content(target))


def verifier_node(state: AgentState) -> dict:
    """验证器 Node：验证执行结果。"""
    logger.info("entering verifier_node")

    checks = _run_checks(state)

    # 判断整体状态
    all_passed = all(c.passed for c in checks)
    status = "pass" if all_passed else "fail"

    verification = VerificationResult(status=status, checks=checks)

    logger.info(
        "Verification: status=%s, checks=%d/%d passed",
        status,
        sum(1 for c in checks if c.passed),
        len(checks),
    )

    return {"verification": verification}


def route_after_verification(state: AgentState) -> str:
    """路由条件：verifier 之后的条件边，最多重试 1 次。"""
    verification = state.get("verification")
    if verification is None:
        return "evaluator"
    if verification.status == "pass":
        return "evaluator"

    # 检查是否可重试且未超过重试次数
    current_step = state.get("current_step", 0)
    steps = state.get("execution_steps", [])
    last_step = steps[-1] if steps else None

    if last_step and last_step.retryable and current_step <= 1:
        logger.info("Retrying execution (step %d)", current_step)
        return "executor"

    return "evaluator"
