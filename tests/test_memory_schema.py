"""RunCase / ArchiveDoc schema 单元测试（零网络）"""

from em_recon_agent.memory.schema import (
    NS_ARCHIVE_REPORT,
    NS_ARCHIVE_RETRO,
    NS_EPISODIC,
    NS_SEMANTIC,
    ArchiveDoc,
    RunCase,
    TaskProfile,
)


def _make_case() -> RunCase:
    return RunCase(
        case_id="run-20260728-mitonet-mito-001",
        version=1,
        task_profile=TaskProfile(
            type="segmentation",
            modality="volume-EM",
            target_structure="mitochondria",
            data_features={"voxel_resolution_nm": [8, 8, 8], "signal_to_noise": "medium"},
        ),
        config={"model": "MitoNet", "patch_size": [128, 128, 128], "epochs": 200},
        metrics={"dice": 0.87, "volume_ratio": 1.03},
        errors=[{"type": "OOM", "phase": "training", "resolution": "reduced patch_size"}],
        review={"decision": "accept", "reason_tags": ["good_dice"], "reviewer": "expert_A"},
        quality={"passed_gates": ["execution_ok", "metrics_valid"], "reuse_count": 3},
    )


def test_runcase_to_store_item_has_six_sections() -> None:
    """六段式序列化：task_profile/config/metrics/errors/review/quality 齐全"""
    item = _make_case().to_store_item()
    for key in ("task_profile", "config", "metrics", "errors", "review", "quality"):
        assert key in item, f"missing section: {key}"
    assert item["case_id"] == "run-20260728-mitonet-mito-001"
    assert item["task_profile"]["target_structure"] == "mitochondria"
    assert item["errors"][0]["type"] == "OOM"
    assert isinstance(item["text"], str)  # 供 embedding 的检索文本


def test_runcase_roundtrip() -> None:
    """to_store_item → from_store_item 还原后字段一致"""
    case = _make_case()
    restored = RunCase.from_store_item(case.to_store_item())
    assert restored.case_id == case.case_id
    assert restored.task_profile.type == "segmentation"
    assert restored.task_profile.data_features["signal_to_noise"] == "medium"
    assert restored.config["model"] == "MitoNet"
    assert restored.metrics["dice"] == 0.87
    assert restored.errors == case.errors
    assert restored.review["decision"] == "accept"
    assert restored.quality["reuse_count"] == 3


def test_runcase_search_text_contains_key_fields() -> None:
    """检索文本须包含任务类型 + 目标结构 + 模型名"""
    text = _make_case().search_text()
    assert "segmentation" in text
    assert "mitochondria" in text
    assert "MitoNet" in text


def test_search_text_includes_data_features() -> None:
    """search_text 携带训练数据特征，使检索按数据相似度匹配"""
    case = RunCase(
        case_id="run-x",
        task_profile=TaskProfile(
            type="segmentation",
            modality="volume-EM",
            target_structure="mitochondria",
            data_features={
                "dataset": "synthetic_em_volumes",
                "volumes": 2,
                "shape": [16, 64, 64],
                "gt_available": True,
                "resolution": [10, 10, 10],
                "task_kind": "domain-adaptation-finetune",
            },
        ),
        config={"model": "MitoNet"},
    )
    text = case.search_text()
    assert "synthetic_em_volumes" in text
    assert "volumes=2" in text
    assert "gt_available=True" in text
    assert "shape=[16, 64, 64]" in text
    assert "task_kind=domain-adaptation-finetune" in text


def test_search_text_backward_compat_no_data_features() -> None:
    """无 data_features 时仍含 type/target_structure/modality/model"""
    case = RunCase(
        case_id="run-y",
        task_profile=TaskProfile(
            type="reconstruction", modality="nifti", target_structure="neuron"
        ),
        config={"model": "SegNeuron"},
    )
    text = case.search_text()
    assert "reconstruction" in text
    assert "neuron" in text
    assert "nifti" in text
    assert "SegNeuron" in text


def test_namespace_constants() -> None:
    """namespace 为 ('em_recon', ...) 前缀 tuple"""
    assert NS_EPISODIC == ("em_recon", "episodic")
    assert NS_SEMANTIC == ("em_recon", "semantic")
    assert NS_ARCHIVE_RETRO == ("em_recon", "archive", "retrospectives")
    assert NS_ARCHIVE_REPORT == ("em_recon", "archive", "reports")
    for ns in (NS_EPISODIC, NS_SEMANTIC, NS_ARCHIVE_RETRO, NS_ARCHIVE_REPORT):
        assert isinstance(ns, tuple)
        assert ns[0] == "em_recon"


def test_archivedoc_to_store_item() -> None:
    """ArchiveDoc 序列化含 text/source/section/doc_type/date"""
    doc = ArchiveDoc(
        text="nnUNet 训练失败的排查记录",
        source="retrospective-2026-07-28-nnunet.md",
        section="问题排查",
        doc_type="retrospective",
        date="2026-07-28",
    )
    item = doc.to_store_item()
    assert item["text"] == "nnUNet 训练失败的排查记录"
    assert item["source"] == "retrospective-2026-07-28-nnunet.md"
    assert item["section"] == "问题排查"
    assert item["doc_type"] == "retrospective"
    assert item["date"] == "2026-07-28"
