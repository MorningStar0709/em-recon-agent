"""Runtime resource lookup tests for source and non-editable installs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from em_recon_agent import defaults
from em_recon_agent import llm
from em_recon_agent.memory import store
from em_recon_agent.nodes import data_prep
from em_recon_agent.tools import mitonet_adapter, nnunet_adapter, sam_adapter, segneuron_adapter
from em_recon_agent.tools.nnunet_adapter import NnUNetAdapter

ROOT = Path(__file__).resolve().parents[1]


def test_config_environment_directory_has_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    expected = config_dir / "tool_groups.yaml"
    expected.write_text("groups: []\n", encoding="utf-8")
    monkeypatch.setenv("EM_RECON_CONFIG_DIR", str(config_dir))

    assert defaults.get_config_dir() == config_dir
    assert defaults.resolve_config_file("tool_groups.yaml") == expected


def test_missing_environment_file_falls_back_to_bundled_or_source_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EM_RECON_CONFIG_DIR", str(tmp_path / "empty"))

    resolved = defaults.resolve_config_file("tool_groups.yaml")

    assert resolved.is_file()
    assert resolved.name == "tool_groups.yaml"


def test_all_runtime_configs_resolve_in_source_tree() -> None:
    for filename in (
        "tool_groups.yaml",
        "converters.yaml",
        "nnunet_lucchi.yaml",
        "mitonet.yaml",
        "sam.yaml",
        "segneuron.yaml",
        "lucchi_pp.yaml",
    ):
        assert defaults.resolve_config_file(filename).is_file(), filename


@pytest.mark.parametrize(
    "wrapper_path",
    [
        mitonet_adapter._WRAPPER,
        nnunet_adapter.NnUNetAdapter._WRAPPER,
        sam_adapter._WRAPPER,
        segneuron_adapter._WRAPPER,
    ],
)
def test_adapter_wrapper_paths_are_package_relative_and_exist(wrapper_path: str) -> None:
    wrapper = Path(wrapper_path)
    assert wrapper.is_file()
    assert "em_recon_agent" in wrapper.parts
    assert "scripts" in wrapper.parts


def test_nnunet_default_config_and_trainer_directory_exist() -> None:
    adapter = NnUNetAdapter(repo_path=ROOT)
    env: dict[str, str] = {}
    adapter._inject_nnunet_env(env)

    assert Path(NnUNetAdapter._CONFIG_PATH).is_file()
    assert Path(env["nnUNet_extTrainer"]).is_dir()


def test_converter_scripts_resolve_inside_package() -> None:
    registry = data_prep._load_converter_registry()
    assert registry.converters
    for entry in registry.converters:
        script = data_prep._resolve_converter_script(entry.script)
        assert script.is_file(), entry.script
        assert "em_recon_agent" in script.parts
        assert "scripts" in script.parts


def test_dotenv_is_loaded_from_current_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EM_RECON_TEST_DOTENV", raising=False)
    (tmp_path / ".env").write_text("EM_RECON_TEST_DOTENV=loaded\n", encoding="utf-8")

    llm._load_dotenv()

    import os

    assert os.environ["EM_RECON_TEST_DOTENV"] == "loaded"


def test_memory_store_default_and_relative_paths_use_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EM_MEMORY_DB", raising=False)

    assert store._resolve_db_path() == tmp_path / "data" / "memory" / "store.sqlite"
    assert store._resolve_db_path("relative.sqlite") == tmp_path / "relative.sqlite"


def test_benchmark_resource_lookup_prefers_installed_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_path = ROOT / "benchmark" / "src" / "em_sciencebench" / "cli.py"
    spec = importlib.util.spec_from_file_location("sciencebench_cli_test", cli_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    package_root = tmp_path / "site-packages" / "em_sciencebench"
    registry = package_root / "registry" / "datasets.json"
    schema = package_root / "schemas" / "dataset.schema.json"
    registry.parent.mkdir(parents=True)
    schema.parent.mkdir(parents=True)
    registry.write_text('{"datasets": []}', encoding="utf-8")
    schema.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "__file__", str(package_root / "cli.py"))

    assert module.registry_path() == registry
    assert module.schema_dir() == schema.parent


def test_benchmark_resource_lookup_falls_back_to_source_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_path = ROOT / "benchmark" / "src" / "em_sciencebench" / "cli.py"
    spec = importlib.util.spec_from_file_location("sciencebench_cli_source_test", cli_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source_root = tmp_path / "benchmark"
    package_file = source_root / "src" / "em_sciencebench" / "cli.py"
    package_file.parent.mkdir(parents=True)
    registry = source_root / "registry" / "datasets.json"
    registry.parent.mkdir()
    registry.write_text('{"datasets": []}', encoding="utf-8")
    monkeypatch.setattr(module, "__file__", str(package_file))

    assert module.registry_path() == registry
