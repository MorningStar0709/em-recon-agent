"""memory/curator.py 单元测试：outcome 判定 + 质量门控 + 写入往返（零网络）"""

from em_recon_agent.memory import curator
from em_recon_agent.memory.schema import NS_EPISODIC, RunCase, TaskProfile
from em_recon_agent.memory.store import build_memory_store

FAKE_DIMS = 16


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[(hash(t + str(i)) % 100) / 100 for i in range(FAKE_DIMS)] for t in texts]


def _profile() -> TaskProfile:
    return TaskProfile(type="segmentation", modality="nifti", target_structure="mito")


def test_derive_outcome_failure_on_errors() -> None:
    assert (
        curator.derive_outcome(
            metrics={"dice": 0.8}, errors=[{"type": "OOM"}], verification_status="pass"
        )
        == "failure"
    )


def test_derive_outcome_failure_on_verification_fail() -> None:
    assert curator.derive_outcome(metrics={}, errors=[], verification_status="fail") == "failure"


def test_derive_outcome_success() -> None:
    assert (
        curator.derive_outcome(metrics={"dice": 0.8}, errors=[], verification_status="pass")
        == "success"
    )


def test_should_memorize_skips_no_execution() -> None:
    ok, reason = curator.should_memorize(has_execution=False, metrics={"dice": 0.8}, errors=[])
    assert ok is False
    assert "execution" in reason


def test_should_memorize_skips_no_signal() -> None:
    ok, _ = curator.should_memorize(has_execution=True, metrics={}, errors=[])
    assert ok is False


def test_should_memorize_accepts_with_metrics() -> None:
    ok, _ = curator.should_memorize(has_execution=True, metrics={"dice": 0.8}, errors=[])
    assert ok is True


def test_should_memorize_accepts_with_errors() -> None:
    """失败案例同样记"""
    ok, _ = curator.should_memorize(has_execution=True, metrics={}, errors=[{"type": "OOM"}])
    assert ok is True


def test_should_memorize_accepts_user_decision() -> None:
    """无指标无错误但用户已决策（accept/fine_tune）→ 仍入库（如 nnUNet 无 evaluate）"""
    ok, _ = curator.should_memorize(has_execution=True, metrics={}, errors=[], decision="accept")
    assert ok is True
    ok_ft, _ = curator.should_memorize(
        has_execution=True, metrics={}, errors=[], decision="fine_tune"
    )
    assert ok_ft is True
    # 无决策且无信号 → 不入库
    ok_no, _ = curator.should_memorize(has_execution=True, metrics={}, errors=[], decision="auto")
    assert ok_no is False


def test_build_run_case_fields() -> None:
    case = curator.build_run_case(
        case_id="run-x",
        task_profile=_profile(),
        config={"model": "nnunet"},
        metrics={"dice": 0.87},
        errors=[],
        review={"decision": "accept"},
        quality={"verification": "pass"},
    )
    assert case.case_id == "run-x"
    assert case.config["model"] == "nnunet"
    assert case.metrics["dice"] == 0.87


def test_memorize_writes_and_roundtrips(tmp_path) -> None:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        case = curator.build_run_case(
            case_id="run-1",
            task_profile=_profile(),
            config={"model": "nnunet"},
            metrics={"dice": 0.87},
            errors=[],
            review={},
            quality={},
        )
        case_id = curator.memorize(store, case)
        assert case_id == "run-1"
        item = store.get(NS_EPISODIC, "run-1")
        assert item is not None
        restored = RunCase.from_store_item(item.value)
        assert restored.case_id == "run-1"
        assert restored.metrics["dice"] == 0.87
        assert restored.task_profile.target_structure == "mito"
    finally:
        store.conn.close()
