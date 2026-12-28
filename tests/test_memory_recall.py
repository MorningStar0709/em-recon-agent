"""memory/recall.py 单元测试：冷启动门控 + top-k 检索 + 中性参谋格式化（零网络）"""

from em_recon_agent.memory.recall import (
    RecallResult,
    derive_outcome,
    format_oneliner,
    format_recall_block,
    recall_cases,
)
from em_recon_agent.memory.schema import NS_EPISODIC, RunCase, TaskProfile
from em_recon_agent.memory.store import build_memory_store

KEYWORDS = [
    "nnunet",
    "mitonet",
    "训练",
    "失败",
    "微调",
    "dice",
    "线粒体",
    "数据",
    "分割",
    "模型",
    "复盘",
    "报告",
    "排查",
    "修复",
    "验证",
]
_WEIGHTS = {"失败": 3.0}
FAKE_DIMS = 16


def fake_embed(texts: list[str]) -> list[list[float]]:
    """关键词 one-hot 确定性向量：共享关键词余弦相似度更高（排序可断言）"""
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [(_WEIGHTS.get(kw, 1.0) if kw in low else 0.0) for kw in KEYWORDS]
        v.append(0.0)  # 第 16 维：兜底桶
        if not any(v):
            v[FAKE_DIMS - 1] = 1.0  # 避免零向量
        vecs.append(v)
    return vecs


def _make_case(case_id: str, model: str = "nnunet", errors: list | None = None) -> RunCase:
    return RunCase(
        case_id=case_id,
        task_profile=TaskProfile(type="segmentation", modality="nifti", target_structure="mito"),
        config={"model": model},
        metrics={} if errors else {"dice": 0.87},
        errors=errors or [],
    )


def _seed(store, n: int, model: str = "nnunet") -> None:
    for i in range(n):
        case = _make_case(f"run-{i:03d}", model=model)
        store.put(NS_EPISODIC, case.case_id, case.to_store_item())


def test_recall_empty_store_returns_none_confidence(tmp_path) -> None:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        result = recall_cases(store, "nnunet 训练")
        assert result.total == 0
        assert result.confidence == "none"
        assert result.cases == []
    finally:
        store.conn.close()


def test_recall_few_cases_reference_confidence(tmp_path) -> None:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        _seed(store, 3)
        result = recall_cases(store, "nnunet")
        assert result.total == 3
        assert result.confidence == "reference"  # < 10 → 参考级
    finally:
        store.conn.close()


def test_recall_enough_cases_advisory_confidence(tmp_path) -> None:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        _seed(store, 12)
        result = recall_cases(store, "nnunet")
        assert result.total == 12
        assert result.confidence == "advisory"  # >= 10 → 建议级
    finally:
        store.conn.close()


def test_recall_returns_top_k_most_relevant(tmp_path) -> None:
    """query 命中关键词的案例排在无关案例之前"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        rel = _make_case("rel", model="nnunet")  # search_text 含 nnunet
        irr = _make_case("irr", model="other")  # search_text 无关键词 → 兜底桶
        store.put(NS_EPISODIC, rel.case_id, rel.to_store_item())
        store.put(NS_EPISODIC, irr.case_id, irr.to_store_item())
        result = recall_cases(store, "nnunet", top_k=2)
        assert result.cases[0].case_id == "rel"
    finally:
        store.conn.close()


def test_recall_respects_top_k(tmp_path) -> None:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        _seed(store, 12)
        result = recall_cases(store, "nnunet", top_k=3)
        assert len(result.cases) == 3
    finally:
        store.conn.close()


def test_derive_outcome() -> None:
    assert derive_outcome(_make_case("s")) == "success"
    assert derive_outcome(_make_case("f", errors=[{"type": "OOM"}])) == "failure"


def test_format_oneliner_success() -> None:
    line = format_oneliner(_make_case("s", model="nnunet"))
    assert line.startswith("✅")
    assert "nnunet" in line
    assert "dice=0.87" in line


def test_format_oneliner_failure() -> None:
    case = _make_case("f", model="nnunet", errors=[{"type": "OOM", "hints": ["降低 patch_size"]}])
    line = format_oneliner(case)
    assert line.startswith("⚠")
    assert "OOM" in line
    assert "降低 patch_size" in line


def test_format_oneliner_success_with_lesson() -> None:
    """成功案例带经验教训时，oneliner 追加“经验”注（中性参谋：结果+经验）"""
    case = RunCase(
        case_id="s",
        task_profile=TaskProfile(
            type="segmentation", modality="volume-EM", target_structure="mito"
        ),
        config={"model": "MitoNet"},
        metrics={"MAE": 38.0},
        quality={"lessons": ["低 GT 体块域适配难改善"]},
    )
    line = format_oneliner(case)
    assert line.startswith("✅")
    assert "MAE=38.0" in line
    assert "经验" in line
    assert "低 GT 体块域适配难改善" in line


def test_format_block_groups_by_outcome() -> None:
    succ = _make_case("s", model="nnunet")
    fail = _make_case("f", model="mitonet", errors=[{"type": "OOM", "hints": ["降 batch"]}])
    result = RecallResult(query="q", total=2, confidence="reference", cases=[succ, fail])
    block = format_recall_block(result)
    assert "成功经验" in block
    assert "失败教训" in block
    assert "仅供参考" in block  # reference 级标注
    assert "最终由您决策" in block  # 中性参谋口吻


def test_format_block_empty_when_none_confidence() -> None:
    result = RecallResult(query="q", total=0, confidence="none", cases=[])
    assert format_recall_block(result) == ""
