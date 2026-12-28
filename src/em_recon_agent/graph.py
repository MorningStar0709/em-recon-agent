"""LangGraph StateGraph 定义 + compile

通用编排框架目标图结构：

Parser → Router → Planner → DataPrep → EnvManager → Executor → Verifier
                                                                     ↓
                                                          ┌─ fail → Executor (retry)
                                                          └─ pass → Evaluator
                                                                       ↓
                                                            ┌─ auto → Presenter → END
                                                            └─ review → [INTERRUPT]
                                                                           ↓
                                                                ┌─ accept → Presenter
                                                                ├─ fine_tune → Trainer
                                                                └─ abort → Presenter
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from em_recon_agent.nodes.data_prep import data_prep_node, route_after_data_prep
from em_recon_agent.nodes.env_manager import env_manager_node, route_after_env
from em_recon_agent.nodes.evaluator import evaluator_node, route_after_evaluation
from em_recon_agent.nodes.executor import executor_node
from em_recon_agent.nodes.human_review import human_review_node, route_after_human_review
from em_recon_agent.nodes.memory_writer import memory_writer_node
from em_recon_agent.nodes.parser import parser_node
from em_recon_agent.nodes.planner import planner_node
from em_recon_agent.nodes.presenter import presenter_node
from em_recon_agent.nodes.router import route_after_routing, router_node
from em_recon_agent.nodes.trainer import route_after_trainer, trainer_node
from em_recon_agent.nodes.training_review import training_review_node
from em_recon_agent.nodes.verifier import route_after_verification, verifier_node
from em_recon_agent.state import AgentState


def build_graph(checkpointer: MemorySaver | None = None) -> CompiledStateGraph:
    """构建并编译 LangGraph 状态图

    Args:
        checkpointer: 状态检查点存储器（interrupt/resume 需要）。
                      传入 MemorySaver() 启用 interrupt/resume 支持。
                      默认 None 不启用（向后兼容）。
    """
    builder = StateGraph(AgentState)

    # 添加 Node
    builder.add_node("parser", parser_node)
    builder.add_node("router", router_node)
    builder.add_node("planner", planner_node)
    builder.add_node("data_prep", data_prep_node)
    builder.add_node("env_manager", env_manager_node)
    builder.add_node("executor", executor_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("evaluator", evaluator_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("trainer", trainer_node)
    builder.add_node("training_review", training_review_node)
    builder.add_node("presenter", presenter_node)
    builder.add_node("memory_writer", memory_writer_node)

    # 线性边
    builder.set_entry_point("parser")
    builder.add_edge("parser", "router")
    builder.add_edge("planner", "data_prep")
    builder.add_edge("executor", "verifier")
    # 终端漏斗：presenter → memory_writer（写入 RunCase，best-effort）→ END
    builder.add_edge("presenter", "memory_writer")
    builder.add_edge("memory_writer", END)

    # 条件边
    builder.add_conditional_edges(
        "router",
        route_after_routing,
        ["planner", END],
    )
    builder.add_conditional_edges(
        "data_prep",
        route_after_data_prep,
        ["env_manager", END],
    )
    builder.add_conditional_edges(
        "env_manager",
        route_after_env,
        ["executor", END],
    )
    builder.add_conditional_edges(
        "verifier",
        route_after_verification,
        ["executor", "evaluator"],
    )
    builder.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        ["presenter", "human_review"],
    )
    builder.add_conditional_edges(
        "human_review",
        route_after_human_review,
        ["presenter", "trainer"],
    )
    # Trainer 完成后：正常 → Executor 重新推理；告警 → TrainingReview；已停止 → Presenter
    builder.add_conditional_edges(
        "trainer",
        route_after_trainer,
        ["executor", "training_review", "presenter"],
    )
    # TrainingReview 用户决策后回到 Trainer（continue 重接管 / stop 停止）
    builder.add_edge("training_review", "trainer")

    return builder.compile(checkpointer=checkpointer)
