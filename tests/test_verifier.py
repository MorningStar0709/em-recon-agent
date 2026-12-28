"""验证器 Node 单元测试。"""

from __future__ import annotations

import pytest

from em_recon_agent.nodes.verifier import (
    _append_output_file_checks,
    _check_file_exists,
    _check_hdf5_has_content,
    _check_hdf5_readable,
    _run_checks,
    route_after_verification,
    verifier_node,
)
from em_recon_agent.state import AgentState, StepResult, VerificationCheck


@pytest.fixture
def successful_step() -> StepResult:
    """成功的 StepResult。"""
    return StepResult(
        tool="pytc",
        exit_code=0,
        stdout="Success",
        stderr="",
        outputs={"config": "/test/config.yaml"},
        retryable=False,
        error_code=None,
        hints=[],
    )


@pytest.fixture
def failed_step_retryable() -> StepResult:
    """可重试的失败 StepResult。"""
    return StepResult(
        tool="pytc",
        exit_code=1,
        stdout="",
        stderr="CUDA OOM",
        outputs={},
        retryable=True,
        error_code="OOM",
        hints=["Reduce batch size"],
    )


@pytest.fixture
def failed_step_not_retryable() -> StepResult:
    """不可重试的失败 StepResult。"""
    return StepResult(
        tool="pytc",
        exit_code=1,
        stdout="",
        stderr="Config error",
        outputs={},
        retryable=False,
        error_code="CRASH",
        hints=["Check config"],
    )


class TestRunChecks:
    """测试 _run_checks 函数。"""

    def test_no_steps(self) -> None:
        """无步骤 → 检查失败。"""
        state: AgentState = {"user_query": "test", "data_path": "/test", "messages": []}
        checks = _run_checks(state)
        assert len(checks) == 1
        assert checks[0].name == "execution_exists"
        assert not checks[0].passed

    def test_successful_step_checks(self, successful_step: StepResult) -> None:
        """成功步骤 → 所有检查通过。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [successful_step],
            "messages": [],
        }
        checks = _run_checks(state)
        assert len(checks) == 4
        assert all(c.passed for c in checks)

    def test_failed_step_checks(self, failed_step_retryable: StepResult) -> None:
        """失败步骤 → 部分检查失败。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [failed_step_retryable],
            "messages": [],
        }
        checks = _run_checks(state)
        assert len(checks) == 3
        # exit_code 和 error_code 检查应失败
        assert not checks[0].passed  # exit_code
        assert not checks[1].passed  # error_code
        assert not checks[2].passed  # has_outputs

    def test_empty_output_detected(self) -> None:
        """输出内容包含空值 → output_validity 检查失败。"""
        step = StepResult(
            tool="pytc",
            exit_code=0,
            outputs={"result": "output is empty"},
        )
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [step],
            "messages": [],
        }
        checks = _run_checks(state)
        assert len(checks) == 4
        assert checks[3].name == "output_validity"
        assert not checks[3].passed


class TestOutputFileChecks:
    """测试输出文件验证检查。"""

    def test_check_file_exists_ok(self, tmp_path):
        """文件存在 → passed。"""
        f = tmp_path / "test.h5"
        f.write_text("dummy")
        check = _check_file_exists(str(f))
        assert check.passed
        assert "exists" in check.detail

    def test_check_file_exists_missing(self, tmp_path):
        """文件不存在 → failed。"""
        check = _check_file_exists(str(tmp_path / "missing.h5"))
        assert not check.passed
        assert "NOT_FOUND" in check.detail

    def test_check_hdf5_readable_ok(self, tmp_path):
        """有效 HDF5 → passed。"""
        import h5py
        import numpy as np

        f = tmp_path / "valid.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.zeros((10, 10), dtype=np.float32))
        check = _check_hdf5_readable(str(f))
        assert check.passed
        assert "HDF5 OK" in check.detail

    def test_check_hdf5_readable_corrupt(self, tmp_path):
        """损坏文件 → failed。"""
        f = tmp_path / "corrupt.h5"
        f.write_text("not an hdf5 file")
        check = _check_hdf5_readable(str(f))
        assert not check.passed
        assert "error" in check.detail.lower()

    def test_check_hdf5_has_content_float(self, tmp_path):
        """浮点概率图 → 检查值范围 [0,1]。"""
        import h5py
        import numpy as np

        f = tmp_path / "prob.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.random.rand(10, 10).astype(np.float32))
        check = _check_hdf5_has_content(str(f))
        assert check.passed
        assert "float volume" in check.detail

    def test_check_hdf5_has_content_float_out_of_range(self, tmp_path):
        """浮点值超出 [0,1] → failed。"""
        import h5py
        import numpy as np

        f = tmp_path / "bad_prob.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.full((10, 10), 2.0, dtype=np.float32))
        check = _check_hdf5_has_content(str(f))
        assert not check.passed

    def test_check_hdf5_has_content_label(self, tmp_path):
        """整数标签 → 检查 unique values > 1。"""
        import h5py
        import numpy as np

        f = tmp_path / "label.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.array([[0, 1], [2, 3]], dtype=np.uint32))
        check = _check_hdf5_has_content(str(f))
        assert check.passed
        assert "label volume" in check.detail

    def test_append_output_file_checks(self, tmp_path):
        """集成测试：三项检查顺序和正确性。"""
        import h5py
        import numpy as np

        f = tmp_path / "output.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.zeros((5, 5), dtype=np.float32))
        checks: list[VerificationCheck] = []
        _append_output_file_checks(checks, [str(f)])
        assert len(checks) == 3
        assert checks[0].name == "output_file_exists"
        assert checks[0].passed
        assert checks[1].name == "output_file_readable"
        assert checks[1].passed
        assert checks[2].name == "output_has_content"
        assert checks[2].passed

    def test_run_checks_with_output_files(self, tmp_path):
        """_run_checks 集成：output_files 存在时追加产物检查。"""
        import h5py
        import numpy as np

        f = tmp_path / "pred.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("main", data=np.random.rand(5, 5).astype(np.float32))
        step = StepResult(
            tool="pytc",
            exit_code=0,
            outputs={"config": "/test.yaml", "output_files": [str(f)]},
        )
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [step],
            "messages": [],
        }
        checks = _run_checks(state)
        # 4 原有检查 + 3 产物检查 = 7
        assert len(checks) == 7
        # 原有检查通过
        assert all(c.passed for c in checks[:4])
        # 产物检查也通过
        assert all(c.passed for c in checks[4:])


class TestVerifierNode:
    """测试 verifier_node 函数。"""

    def test_no_steps_fail(self) -> None:
        """无步骤 → fail。"""
        state: AgentState = {"user_query": "test", "data_path": "/test", "messages": []}
        result = verifier_node(state)
        assert result["verification"].status == "fail"

    def test_successful_execution_pass(self, successful_step: StepResult) -> None:
        """成功执行 → pass。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [successful_step],
            "messages": [],
        }
        result = verifier_node(state)
        assert result["verification"].status == "pass"

    def test_failed_execution_fail(self, failed_step_retryable: StepResult) -> None:
        """失败执行 → fail。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [failed_step_retryable],
            "messages": [],
        }
        result = verifier_node(state)
        assert result["verification"].status == "fail"


class TestNnUNetVerifier:
    """测试 nnUNet 产物验证。"""

    def test_verifier_nnunet_output_folder(self, tmp_path) -> None:
        """nnUNet predict 产出 output_folder 时应通过验证"""
        output_dir = tmp_path / "predictions_ts"
        output_dir.mkdir()
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "execution_steps": [
                StepResult(
                    tool="nnunet_predict",
                    exit_code=0,
                    outputs={"mode": "predict", "output_folder": str(output_dir)},
                )
            ],
            "messages": [],
        }
        checks = _run_checks(state)
        assert any(c.name == "has_outputs" and c.passed for c in checks)
        assert any(c.name == "output_folder_exists" and c.passed for c in checks)

    def test_verifier_dry_run_skips_file_checks(self) -> None:
        """dry-run 模式下跳过文件存在性检查"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "dry_run": True,
            "execution_steps": [
                StepResult(
                    tool="nnunet_predict",
                    exit_code=0,
                    outputs={"dry_run": True},
                )
            ],
            "messages": [],
        }
        checks = _run_checks(state)
        # dry-run 不应触发文件存在性检查
        assert not any(c.name == "output_folder_exists" for c in checks)
        assert not any(c.name == "output_file_exists" for c in checks)


class TestRouteAfterVerification:
    """测试 route_after_verification 函数。"""

    def test_no_verification(self) -> None:
        """无验证结果 → evaluator。"""
        state = {}
        assert route_after_verification(state) == "evaluator"

    def test_pass_status(self) -> None:
        """status=pass → evaluator。"""
        from em_recon_agent.state import VerificationResult

        state = {"verification": VerificationResult(status="pass")}
        assert route_after_verification(state) == "evaluator"

    def test_fail_retryable_retry(self, failed_step_retryable: StepResult) -> None:
        """status=fail + retryable + step<=1 → executor。"""
        from em_recon_agent.state import VerificationResult

        state = {
            "verification": VerificationResult(status="fail"),
            "current_step": 1,
            "execution_steps": [failed_step_retryable],
        }
        assert route_after_verification(state) == "executor"

    def test_fail_retryable_no_retry(self, failed_step_retryable: StepResult) -> None:
        """status=fail + retryable + step>1 → evaluator。"""
        from em_recon_agent.state import VerificationResult

        state = {
            "verification": VerificationResult(status="fail"),
            "current_step": 2,
            "execution_steps": [failed_step_retryable],
        }
        assert route_after_verification(state) == "evaluator"

    def test_fail_not_retryable(self, failed_step_not_retryable: StepResult) -> None:
        """status=fail + not retryable → evaluator。"""
        from em_recon_agent.state import VerificationResult

        state = {
            "verification": VerificationResult(status="fail"),
            "current_step": 1,
            "execution_steps": [failed_step_not_retryable],
        }
        assert route_after_verification(state) == "evaluator"
