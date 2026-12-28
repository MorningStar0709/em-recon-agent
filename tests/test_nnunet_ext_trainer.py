"""Tests for the bundled nnUNet trainer without requiring nnunetv2."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import yaml

from em_recon_agent.defaults import resolve_config_file
from em_recon_agent.tools.nnunet_adapter import NnUNetAdapter


def test_yaml_trainer_is_defined_in_default_trainer_directory() -> None:
    config = yaml.safe_load(resolve_config_file("nnunet_lucchi.yaml").read_text(encoding="utf-8"))
    trainer_name = config["trainer"]
    adapter = NnUNetAdapter(repo_path=Path.cwd())
    env: dict[str, str] = {}
    adapter._inject_nnunet_env(env)
    trainer_dir = Path(env["nnUNet_extTrainer"])
    trainer_file = trainer_dir / f"{trainer_name}.py"

    assert trainer_dir.is_dir()
    assert trainer_file.is_file()
    tree = ast.parse(trainer_file.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ClassDef) and node.name == trainer_name for node in tree.body
    )


def test_trainer_forwards_signature_and_sets_five_epochs(
    monkeypatch: Any,
) -> None:
    package_root = Path(__file__).resolve().parents[1] / "src" / "em_recon_agent"
    trainer_file = package_root / "nnunet_ext_trainers" / "NnUNetTrainer5Epochs.py"
    assert trainer_file.is_file()

    received: dict[str, Any] = {}

    class FakeDevice:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda name: FakeDevice()  # type: ignore[attr-defined]

    class FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            received.update(kwargs)
            self.num_epochs = 100

    modules = {
        "torch": fake_torch,
        "nnunetv2": types.ModuleType("nnunetv2"),
        "nnunetv2.training": types.ModuleType("nnunetv2.training"),
        "nnunetv2.training.nnUNetTrainer": types.ModuleType("nnunetv2.training.nnUNetTrainer"),
        "nnunetv2.training.nnUNetTrainer.nnUNetTrainer": types.ModuleType(
            "nnunetv2.training.nnUNetTrainer.nnUNetTrainer"
        ),
    }
    modules["nnunetv2.training.nnUNetTrainer.nnUNetTrainer"].nnUNetTrainer = FakeTrainer  # type: ignore[attr-defined]
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("bundled_nnunet_trainer", trainer_file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plans = {"plans": "test"}
    dataset_json = {"channel_names": {"0": "EM"}}
    trainer = module.NnUNetTrainer5Epochs(plans, "3d_fullres", 0, dataset_json)

    assert trainer.num_epochs == 5
    assert received == {
        "plans": plans,
        "configuration": "3d_fullres",
        "fold": 0,
        "dataset_json": dataset_json,
        "device": received["device"],
    }
    assert isinstance(received["device"], FakeDevice)
