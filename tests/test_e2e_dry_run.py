"""端到端 dry-run 测试：验证全链路从 CLI 到验证器。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.cli import print_summary
from em_recon_agent.graph import build_graph
from em_recon_agent.tools.base import ToolResult


@pytest.fixture
def mock_adapter() -> MagicMock:
    """Mock 适配器：环境就绪 + 执行成功。"""
    adapter = MagicMock()
    adapter.name = "pytc"
    adapter.required_format = "any"
    adapter.check_env.return_value = True
    adapter.get_env_info.return_value = {"adapter": "pytc"}
    adapter.run.return_value = ToolResult(
        exit_code=0,
        stdout="Success",
        stderr="",
        outputs={"config": "/test/config.yaml"},
        retryable=False,
        error_code=None,
        hints=[],
    )
    return adapter


class TestE2EDryRun:
    """端到端 dry-run 测试。"""

    @patch("em_recon_agent.nodes.planner.create_chat_model")
    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_full_pipeline_success(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_llm_factory: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """全链路成功：解析→路由→Planner→数据准备→环境→执行→验证。"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter
        mock_llm_factory.return_value = None  # 强制 fallback，避免真实 API 调用

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": "./data/test",
                "messages": [],
            }
        )

        # 验证各阶段输出
        assert result["parsed_task"].structure == "mitochondria"
        assert result["parsed_task"].task == "reconstruction"
        assert result["selected_tool_group"] == "pytc_mito"
        assert result["env_status"] == "ready"
        assert len(result["execution_steps"]) == 3  # pytc_predict, pytc_decode, pytc_evaluate
        assert result["verification"].status == "pass"

        # 验证 Planner 节点执行
        assert result.get("execution_plan") is not None
        assert result.get("planner_fallback") is True

    @patch("em_recon_agent.nodes.planner.create_chat_model")
    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_env_not_ready_terminates(
        self,
        mock_env_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_llm_factory: MagicMock,
    ) -> None:
        """环境未就绪 → 终止，不执行。"""
        data_prep_adapter = MagicMock()
        data_prep_adapter.required_format = "any"
        mock_data_prep_adapter.return_value = data_prep_adapter

        adapter = MagicMock()
        adapter.check_env.return_value = False
        adapter.get_missing_deps.return_value = ["conda env 'pytc'"]
        adapter.get_install_guide.return_value = "Install guide"
        mock_env_adapter.return_value = adapter
        mock_llm_factory.return_value = None

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": "./data/test",
                "messages": [],
            }
        )

        assert result["env_status"] == "not_ready"
        assert result.get("execution_steps", []) == []
        assert result.get("verification") is None

    @patch("em_recon_agent.nodes.planner.create_chat_model")
    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_execution_failure_triggers_retry(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_llm_factory: MagicMock,
    ) -> None:
        """可重试失败 → 重试一次后终止。"""
        data_prep_adapter = MagicMock()
        data_prep_adapter.required_format = "any"
        mock_data_prep_adapter.return_value = data_prep_adapter

        env_adapter = MagicMock()
        env_adapter.check_env.return_value = True
        env_adapter.get_env_info.return_value = {"adapter": "pytc"}
        mock_env_adapter.return_value = env_adapter

        exec_adapter = MagicMock()
        exec_adapter.name = "pytc"
        exec_adapter.run.return_value = ToolResult(
            exit_code=1,
            stderr="CUDA OOM",
            outputs={},
            retryable=True,
            error_code="OOM",
            hints=["Reduce batch size"],
        )
        mock_exec_adapter.return_value = exec_adapter
        mock_llm_factory.return_value = None

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": "./data/test",
                "messages": [],
            }
        )

        # 应该执行了 2 次（初始 + 1 次重试）
        steps = result.get("execution_steps", [])
        assert len(steps) == 2
        assert result["verification"].status == "fail"

    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_full_pipeline_dry_run(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """dry_run=True → 全链路执行但 adapter.run 不被调用。"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": "./data/test",
                "dry_run": True,
                "messages": [],
            }
        )

        # dry-run 应跳过实际执行
        mock_adapter.run.assert_not_called()
        assert result["verification"].status == "pass"
        # 所有 step 应为 dry-run 模拟结果
        for step in result.get("execution_steps", []):
            assert step.exit_code == 0
            assert "[dry-run]" in step.stdout

        # 验证 Planner 节点执行（dry-run 下应降级）
        assert result.get("execution_plan") is not None
        assert result.get("planner_fallback") is True
        assert result["execution_plan"].steps[0].tool_group == "pytc_mito"

    def test_unknown_query_routes_to_end(self) -> None:
        """无法识别的查询 → 路由到 END。"""
        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "今天天气怎么样",
                "data_path": "./data/test",
                "messages": [],
            }
        )

        assert result["parsed_task"].structure == "unknown"
        assert result["selected_tool_group"] == "none"
        assert result.get("execution_steps", []) == []

    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_nnunet_e2e_dry_run(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """nnUNet 全链路 dry-run：parser→router→data_prep→env_manager→executor→verifier"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "用nnUNet重建线粒体",
                "data_path": "./data/test",
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["selected_tool_group"] == "nnunet_mito"
        assert result["env_status"] == "ready"
        steps = result["execution_steps"]
        assert len(steps) > 0
        assert all(s.exit_code == 0 for s in steps)
        assert result["verification"].status == "pass"

    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_segneuron_e2e_dry_run(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """SegNeuron 全链路 dry-run：parser→router→data_prep→env_manager→executor→verifier"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "用SegNeuron分割神经元",
                "data_path": "./data/test",
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["selected_tool_group"] == "segneuron_neuron"
        assert result["env_status"] == "ready"
        steps = result["execution_steps"]
        assert len(steps) > 0
        assert all(s.exit_code == 0 for s in steps)
        assert result["verification"].status == "pass"

    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_sam_e2e_dry_run(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """SAM 全链路 dry-run：parser→router(fallback)→data_prep→env_manager→executor→verifier"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "用SAM分割",
                "data_path": "./data/test",
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["selected_tool_group"] == "sam_general"
        assert result["env_status"] == "ready"
        steps = result["execution_steps"]
        assert len(steps) > 0
        assert all(s.exit_code == 0 for s in steps)
        assert result["verification"].status == "pass"

    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_mitonet_e2e_dry_run(
        self,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_data_prep_adapter: MagicMock,
        mock_adapter: MagicMock,
    ) -> None:
        """MitoNet 全链路 dry-run：parser→router→data_prep→env_manager→executor→verifier"""
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter
        mock_data_prep_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "用MitoNet重建线粒体",
                "data_path": "./data/test",
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["selected_tool_group"] == "mitonet_mito"
        assert result["env_status"] == "ready"
        steps = result["execution_steps"]
        assert len(steps) > 0
        assert all(s.exit_code == 0 for s in steps)
        assert result["verification"].status == "pass"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    def test_data_prep_png_to_hdf5_dry_run(
        self,
        mock_data_prep_adapter: MagicMock,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_adapter: MagicMock,
        tmp_path: Path,
    ) -> None:
        """data_prep: PNG→HDF5 dry-run 返回转换计划。"""
        (tmp_path / "slice_001.png").write_bytes(b"fake")
        (tmp_path / "slice_002.png").write_bytes(b"fake")

        data_prep_adapter = MagicMock()
        data_prep_adapter.required_format = "hdf5"
        mock_data_prep_adapter.return_value = data_prep_adapter
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": str(tmp_path),
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["data_format_detected"] == "png_stack"
        assert result["data_converted"] is False
        plan = result.get("conversion_plan")
        assert plan is not None
        assert plan["from"] == "png_stack"
        assert plan["to"] == "hdf5"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    @patch("em_recon_agent.nodes.data_prep.get_adapter")
    def test_data_prep_hdf5_pass_through(
        self,
        mock_data_prep_adapter: MagicMock,
        mock_env_adapter: MagicMock,
        mock_exec_adapter: MagicMock,
        mock_adapter: MagicMock,
        tmp_path: Path,
    ) -> None:
        """data_prep: HDF5 格式匹配时直接通过。"""
        import h5py

        h5_file = tmp_path / "data.h5"
        with h5py.File(h5_file, "w") as f:
            f.create_dataset("im", data=[1, 2, 3])

        data_prep_adapter = MagicMock()
        data_prep_adapter.required_format = "hdf5"
        mock_data_prep_adapter.return_value = data_prep_adapter
        mock_env_adapter.return_value = mock_adapter
        mock_exec_adapter.return_value = mock_adapter

        graph = build_graph()
        result = graph.invoke(
            {
                "user_query": "重建线粒体",
                "data_path": str(tmp_path),
                "dry_run": True,
                "messages": [],
            }
        )

        assert result["data_format_detected"] == "hdf5"
        assert result["data_converted"] is False
        assert result.get("conversion_plan") is None


class TestPrintSummary:
    """测试 CLI 输出摘要。"""

    def test_print_summary_pass(self, capsys: pytest.CaptureFixture) -> None:
        """成功结果能正确打印。"""
        from em_recon_agent.state import (
            ParsedTask,
            StepResult,
            VerificationCheck,
            VerificationResult,
        )

        result = {
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "env_status": "ready",
            "execution_steps": [
                StepResult(tool="pytc_predict", exit_code=0, outputs={"config": "/test"})
            ],
            "verification": VerificationResult(
                status="pass",
                checks=[VerificationCheck(name="exit_code", passed=True, detail="exit_code=0")],
            ),
        }
        print_summary(result)
        captured = capsys.readouterr()
        assert "mitochondria" in captured.out
        assert "pytc_mito" in captured.out
        assert "PASS" in captured.out

    def test_print_summary_env_not_ready(self, capsys: pytest.CaptureFixture) -> None:
        """环境未就绪能正确打印。"""
        result = {
            "selected_tool_group": "pytc_mito",
            "env_status": "not_ready",
            "env_details": {"install_guide": "Run: pip install pytc"},
        }
        print_summary(result)
        captured = capsys.readouterr()
        assert "not_ready" in captured.out
        assert "pip install pytc" in captured.out
