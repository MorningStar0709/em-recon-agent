"""Integration test for human_review interrupt/resume fine-tuning control flow.

Uses a real LangGraph MemorySaver and a mock MitoNet adapter.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import em_recon_agent.graph as graph_module
from em_recon_agent.tools.base import ToolResult


def test_real_interrupt_resume_fine_tune_then_executor() -> None:
    adapter = MagicMock()
    adapter.name = "mitonet"
    adapter.supports_fine_tune = True
    adapter.build_run_args.side_effect = lambda state: {
        "input_path": state["data_path"],
        "output_path": "/mock/pred",
        "model_path": "/mock/MitoNet_v1.pth",
        "checkpoint": state.get("checkpoint", ""),
    }
    adapter.run.return_value = ToolResult(
        exit_code=0, stdout="mock inference", outputs={"output_path": "/mock/pred"}
    )
    adapter.fine_tune.return_value = ToolResult(
        exit_code=0,
        stdout="mock training complete",
        outputs={"checkpoint": "/mock/best_model.pth"},
    )

    def parser(state):
        return {
            "selected_tool_group": "mitonet_mito",
            "selected_tools": ["mitonet_predict"],
            "gt_path": "/mock/gt",
        }

    def evaluator(state):
        if state.get("checkpoint"):
            return {"eval_result": {"needs_review": False, "metrics": {"dice": 0.9}}}
        return {
            "eval_result": {
                "needs_review": True,
                "metrics": {"dice": 0.7},
                "summary": "mock review required",
            }
        }

    with (
        patch.object(graph_module, "parser_node", parser),
        patch.object(graph_module, "router_node", lambda state: {}),
        patch.object(graph_module, "route_after_routing", lambda state: "planner"),
        patch.object(graph_module, "planner_node", lambda state: {}),
        patch.object(graph_module, "data_prep_node", lambda state: {}),
        patch.object(graph_module, "route_after_data_prep", lambda state: "env_manager"),
        patch.object(graph_module, "env_manager_node", lambda state: {}),
        patch.object(graph_module, "route_after_env", lambda state: "executor"),
        patch.object(graph_module, "verifier_node", lambda state: {}),
        patch.object(graph_module, "route_after_verification", lambda state: "evaluator"),
        patch.object(graph_module, "evaluator_node", evaluator),
        patch.object(graph_module, "presenter_node", lambda state: {}),
        patch.object(graph_module, "memory_writer_node", lambda state: {}),
        patch("em_recon_agent.nodes.trainer.get_adapter", return_value=adapter),
        patch("em_recon_agent.nodes.executor.get_adapter", return_value=adapter),
    ):
        assert graph_module.parser_node is parser
        assert graph_module.build_graph.__globals__["parser_node"] is parser
        graph = graph_module.build_graph(checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "mitonet-human-loop-probe"}}
        initial = {
            "user_query": "mock MitoNet reconstruction",
            "data_path": "/mock/data",
            "messages": [],
        }
        interrupted = graph.invoke(initial, config)
        assert interrupted["__interrupt__"][0].value["type"] == "quality_review"
        assert interrupted["selected_tool_group"] == "mitonet_mito"
        adapter.fine_tune.assert_not_called()

        final = graph.invoke(Command(resume="fine_tune"), config)

    assert final["user_decision"] == "fine_tune"
    assert final["checkpoint"] == "/mock/best_model.pth"
    adapter.fine_tune.assert_called_once()
    assert adapter.run.call_count == 2
    assert adapter.build_run_args.call_count == 2
    second_state = adapter.build_run_args.call_args_list[1].args[0]
    assert second_state["checkpoint"] == "/mock/best_model.pth"
    assert final["execution_steps"][-1].tool == "mitonet_predict"
    assert final["execution_steps"][-1].exit_code == 0
