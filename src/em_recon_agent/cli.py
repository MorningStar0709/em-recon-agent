"""CLI 入口：自然语言 → EM 重建智能调度。

用法:
    python -m em_recon_agent "帮我重建线粒体" --data-path ./data/test
    python -m em_recon_agent "帮我重建线粒体" --data-path ./data/test --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from em_recon_agent.graph import build_graph
from em_recon_agent.memory.recall import format_oneliner
from em_recon_agent.memory.schema import RunCase
from em_recon_agent.state import AgentState, StepResult


def _print_section(title: str) -> None:
    """打印分隔线。"""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


# action 中文描述映射
_ACTION_LABELS = {
    "predict": "推理预测",
    "train": "模型训练",
    "convert": "数据格式转换",
    "evaluate": "质量评估",
}

# 工具组中文描述映射
_TOOL_GROUP_LABELS = {
    "pytc_mito": "PyTorch Connectomics（线粒体）",
    "nnunet_mito": "nnUNet（线粒体）",
    "segneuron_neuron": "SegNeuron（神经元）",
    "sam_general": "SAM（通用分割）",
    "mitonet_mito": "MitoNet（线粒体）",
}


def _print_eval_result(eval_result: dict[str, Any]) -> None:
    """打印评估结果（含 LLM 审计）。"""
    _print_section("质量评估")
    needs_review = eval_result.get("needs_review", False)
    summary = eval_result.get("summary", "")
    print(f"  需要人工确认: {'是' if needs_review else '否'}")
    if summary:
        print(f"  摘要: {summary}")

    # 结构审计详情（LLM 判断）
    audit = eval_result.get("structure_audit")
    if audit:
        llm_decision = audit.get("llm_decision", {})
        llm_ok = llm_decision.get("llm_available", False)
        if llm_ok:
            verdict = llm_decision.get("verdict", "unknown")
            confidence = llm_decision.get("confidence", 0.0)
            reasoning = llm_decision.get("reasoning", "")
            verdict_label = {"usable": "可用", "questionable": "存疑", "unusable": "不可用"}.get(
                verdict, verdict
            )
            print("\n  LLM audit:")
            print(f"    结论: {verdict_label}（置信度 {confidence:.0%}）")
            if reasoning:
                print(f"    理由: {reasoning}")
            flags = llm_decision.get("flags", [])
            if flags:
                print(f"    异常项: {', '.join(flags)}")
        else:
            print("\n  LLM 审计: 未启用（仅程序化指标）")
            reasoning = llm_decision.get("reasoning", "")
            if reasoning:
                print(f"    原因: {reasoning}")

    # 程序化指标
    metrics = eval_result.get("metrics", {})
    if metrics:
        print("\n  程序化指标:")
        for k, v in metrics.items():
            label = {
                "mito_count": "线粒体数",
                "low_confidence_ratio": "低置信比例",
                "mean_genus": "平均亏格",
            }.get(k, k)
            print(f"    {label}: {v}")


def _print_memory_recall(recall: dict[str, Any], memorized_id: str | None) -> None:
    """打印历史经验检索区块（混合方案：外壳统一风格 + 复用 recall 压缩格式）。"""
    confidence = recall.get("confidence", "none")
    if confidence == "none":
        return

    _print_section("历史经验参考")

    total = recall.get("total", 0)
    if confidence == "reference":
        print(f"  置信度: 参考（库中仅 {total} 条案例，不足 10 条阈值）")
    else:
        print(f"  置信度: 建议（库中 {total} 条案例，可作决策辅助）")

    cases = recall.get("cases", [])
    for case_data in cases:
        # case_data 是 RunCase.to_store_item() 的 dict，需还原为 RunCase
        rc = RunCase.from_store_item(case_data)
        print(f"    {format_oneliner(rc)}")

    if memorized_id:
        print(f"\n  ✓ 本次运行已记录（案例 id: {memorized_id}）")


def _print_step_result(step: StepResult, idx: int) -> None:
    """打印单个执行步骤。"""
    status = "✓" if step.exit_code == 0 else "✗"
    print(f"  [{idx}] {step.tool}: {status} (exit_code={step.exit_code})")
    if step.error_code:
        print(f"      error_code: {step.error_code}")
    if step.hints:
        for hint in step.hints:
            print(f"      hint: {hint}")


def print_summary(result: dict[str, Any]) -> None:
    """打印执行摘要。"""
    _print_section("执行摘要")

    # 解析结果
    parsed_task = result.get("parsed_task")
    if parsed_task:
        print(f"  结构: {parsed_task.structure}")
        print(f"  任务: {parsed_task.task}")
        if parsed_task.has_labels is not None:
            print(f"  标注: {'有' if parsed_task.has_labels else '无'}")

    # 路由结果
    tool_group = result.get("selected_tool_group", "none")
    tools = result.get("selected_tools", [])
    print(f"  工具组: {tool_group}")
    if tools:
        print(f"  工具列表: {', '.join(tools)}")

    # Planner 结果
    execution_plan = result.get("execution_plan")
    if execution_plan:
        _print_section("Planner")
        fallback = result.get("planner_fallback", False)
        source = "规则层降级" if fallback else "LLM 规划"
        print(f"  来源: {source}")
        print(f"  计划: {execution_plan.summary}")
        if execution_plan.confidence < 1.0:
            print(f"  置信度: {execution_plan.confidence:.0%}")
        for i, step in enumerate(execution_plan.steps, 1):
            action_label = _ACTION_LABELS.get(step.action, step.action)
            tool_label = _TOOL_GROUP_LABELS.get(step.tool_group, step.tool_group)
            print(f"\n  步骤 {i}: {action_label}")
            print(f"    工具组: {tool_label}")
            params = step.params
            if "input_path" in params:
                inp = params["input_path"]
                out = params.get("output_path", "—")
                print(f"    输入: {inp}  →  输出: {out}")
            if step.depends_on:
                deps = ", ".join(f"步骤 {d + 1}" for d in step.depends_on)
                print(f"    依赖: {deps}")

    # 历史经验检索（RAG 区块）
    memory_recall = result.get("memory_recall")
    if memory_recall:
        _print_memory_recall(memory_recall, result.get("memorized_case_id"))

    # 数据准备结果
    data_format = result.get("data_format_detected")
    if data_format:
        _print_section("数据准备")
        print(f"  检测格式: {data_format}")
        print(f"  已转换: {'是' if result.get('data_converted') else '否'}")
        plan = result.get("conversion_plan")
        if plan:
            hops = plan.get("hops", 1)
            print(f"  转换路径: {plan['path']}")
            if hops > 1:
                print(f"  跳数: {hops}")
            for step in plan.get("steps", []):
                print(f"    [{step['step']}] {step['from']}→{step['to']}: {step['script']}")
            eta = plan.get("estimated_eta_seconds", 0)
            print(f"  预估总耗时: {eta:.0f}s")
        err = result.get("conversion_error")
        if err:
            print(f"  ⚠ 转换错误: {err}")

    # 环境状态
    env_status = result.get("env_status", "unknown")
    print(f"  环境状态: {env_status}")

    # 执行步骤
    steps = result.get("execution_steps", [])
    if steps:
        _print_section("执行结果")
        for i, step in enumerate(steps, 1):
            _print_step_result(step, i)

    # 验证结果
    verification = result.get("verification")
    if verification:
        _print_section("验证结果")
        status_icon = "✓ PASS" if verification.status == "pass" else "✗ FAIL"
        print(f"  状态: {status_icon}")
        for check in verification.checks:
            icon = "✓" if check.passed else "✗"
            print(f"    {icon} {check.name}: {check.detail}")

    # 评估结果（含 LLM 审计）
    eval_result = result.get("eval_result")
    if eval_result and isinstance(eval_result, dict):
        _print_eval_result(eval_result)

    # 量化结果（quantification 任务专用）
    quant_result = result.get("quantification_result")
    if quant_result:
        _print_section("量化结果")
        count = quant_result.get("count", 0)
        error = quant_result.get("error")
        if error:
            print(f"  ⚠ 量化失败: {error}")
        else:
            print(f"  线粒体数量: {count}")
            print(f"  原始连通分量: {quant_result.get('raw_components', 'N/A')}")
            print(f"  过滤后分量: {quant_result.get('filtered_components', 'N/A')}")
            print(f"  阈值: {quant_result.get('threshold', 'N/A')}")
            shape = quant_result.get("volume_shape")
            if shape:
                print(f"  体积尺寸: {tuple(shape)}")
            ratio = quant_result.get("positive_ratio")
            if ratio is not None:
                print(f"  阳性体素占比: {ratio:.4%}")

    # 最终状态
    _print_section("最终状态")
    if verification and verification.status == "pass":
        print("  ✓ 任务完成")
    elif env_status == "not_ready":
        env_details = result.get("env_details", {})
        print("  ✗ 环境未就绪")
        if "install_guide" in env_details:
            print(f"\n{env_details['install_guide']}")
    elif steps and any(s.exit_code != 0 for s in steps):
        print("  ✗ 执行失败")
    else:
        print("  ? 未知状态")

    print()


def _handle_interrupt(interrupt_info: dict[str, Any]) -> str:
    """处理中断信息，获取用户决策。"""
    if interrupt_info.get("type") == "training_alert":
        _print_section("训练监测告警 - 需要用户决策")
    else:
        _print_section("质量评估 - 需要用户确认")

    metrics = interrupt_info.get("metrics", {})
    summary = interrupt_info.get("summary", "")
    options = interrupt_info.get("options", ["accept", "abort"])

    if summary:
        print(f"  摘要: {summary}")
    if metrics:
        print("  指标:")
        for k, v in metrics.items():
            print(f"    - {k}: {v}")

    print(f"\n  可选操作: {', '.join(options)}")

    while True:
        choice = input(f"  请选择 ({'/'.join(options)}): ").strip().lower()
        if choice in options:
            return choice
        print(f"  无效选择，请输入: {', '.join(options)}")


def main() -> None:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(
        prog="em_recon_agent",
        description="EM Reconstruction Agent - 体积电镜重建智能调度系统",
    )
    parser.add_argument(
        "query",
        help="自然语言任务描述（如：'帮我重建线粒体'）",
    )
    parser.add_argument(
        "--data-path",
        required=True,
        help="数据路径",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="干运行模式（跳过实际执行）",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="详细输出",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="推理 checkpoint 路径（可选，默认自动检测 outputs/ 下最新 checkpoint）",
    )
    parser.add_argument(
        "--gt-path",
        type=str,
        default=None,
        help="GT 标注数据路径（可选，未提供时自动发现 data-path 同级 Mito/Labels 目录）",
    )
    parser.add_argument(
        "--resolution",
        nargs=3,
        type=float,
        metavar=("Z", "Y", "X"),
        default=None,
        help="体素物理尺寸 nm（z y x），用于物理体积换算；未提供时从数据集 YAML 配置读取",
    )
    parser.add_argument(
        "--monitor-pct",
        type=float,
        default=0.10,
        help="训练监测触发间隔（进度比例，默认 0.10；大于 1 的值按百分比换算，如 20 即 20%%）",
    )
    parser.add_argument(
        "--monitor-mode",
        choices=["smart", "verbose", "silent"],
        default="smart",
        help="训练监测模式（默认 smart：仅异常时中断用户；verbose：每次评估都记录日志；"
        "silent：关闭监测回退同步训练。注：adapter 未接入异步训练时 smart/verbose "
        "等价于同步训练，监测设施待 wrapper 埋点后激活）",
    )
    parser.add_argument(
        "--auto-stop-threshold",
        type=float,
        default=0.9,
        help="监测建议停止且置信度超过该阈值时自动停止训练（默认 0.9）",
    )

    args = parser.parse_args()

    # 配置日志
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True,
    )

    print(f"\n{'═' * 60}")
    print("  EM Reconstruction Agent v0.1.0")
    print(f"{'═' * 60}")
    print(f"  查询: {args.query}")
    print(f"  数据路径: {args.data_path}")
    if args.dry_run:
        print("  模式: DRY-RUN")

    # 构建并运行图（使用 checkpointer 支持 interrupt/resume）
    graph = build_graph(checkpointer=MemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "cli-session"}}

    # monitor-pct 归一化：大于 1 的值按百分比换算（20 → 0.20）
    monitor_pct = args.monitor_pct / 100 if args.monitor_pct > 1 else args.monitor_pct
    if not 0 < monitor_pct <= 1:
        # 0/负数会导致每次轮询都触发 LLM 调用（费用风暴）
        parser.error(f"--monitor-pct 必须在 (0, 100] 范围内，当前值: {args.monitor_pct}")

    initial_state: AgentState = {
        "user_query": args.query,
        "data_path": args.data_path,
        "dry_run": args.dry_run,
        "monitor_pct": monitor_pct,
        "monitor_mode": args.monitor_mode,
        "auto_stop_threshold": args.auto_stop_threshold,
        "messages": [],
    }

    if args.resolution:
        initial_state["resolution"] = (
            args.resolution[0],
            args.resolution[1],
            args.resolution[2],
        )

    if args.checkpoint:
        initial_state["checkpoint"] = args.checkpoint

    if args.gt_path:
        initial_state["gt_path"] = args.gt_path

    try:
        result = graph.invoke(initial_state, config)

        # 处理 interrupt 交互循环
        while "__interrupt__" in result and result["__interrupt__"]:
            interrupt_info = result["__interrupt__"][0].value
            user_choice = _handle_interrupt(interrupt_info)
            result = graph.invoke(Command(resume=user_choice), config)

        print_summary(result)
    except KeyboardInterrupt:
        print("\n\n✗ 用户中断执行")
        sys.exit(130)
    except Exception as e:
        print(f"\n✗ 执行出错: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
