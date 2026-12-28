"""Memory-test fixtures isolate dotenv, embeddings, and the persistent store.

Tests run without loading a developer's local .env or downloading an embedding
model. Tests that need embeddings pass a fake callable directly.
"""

import pytest


@pytest.fixture(autouse=True)
def _isolate_memory(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # noqa: ANN001
    monkeypatch.setattr("em_recon_agent.memory.embeddings._load_dotenv", lambda: None)
    monkeypatch.setattr("em_recon_agent.memory.store._load_dotenv", lambda: None)
    monkeypatch.delenv("EMBED_PROVIDER", raising=False)  # 默认无 embedding（不加载 bge）
    monkeypatch.delenv("EMBED_DIMS", raising=False)
    # 记忆库指向隔离 tmp，避免测试触碰真实 data/memory/store.sqlite
    monkeypatch.setenv("EM_MEMORY_DB", str(tmp_path / "isolated_mem.sqlite"))
