"""Lightweight checks for the public MitoNet fine-tuning reproduction assets."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "mitonet_lucchi_finetune.yaml"


def _load_config() -> dict:
    assert CONFIG_PATH.is_file(), f"Missing reproduction config: {CONFIG_PATH}"
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_finetune_config_split_covers_every_slice_once() -> None:
    config = _load_config()
    split = config["split"]
    parts = split["parts"]

    covered: list[int] = []
    for part_id in (*split["train_ids"], *split["val_ids"]):
        part = parts[part_id]
        covered.extend(range(part["z_start"], part["z_stop_exclusive"]))

    assert sorted(covered) == list(range(165))
    assert len(covered) == len(set(covered))
    assert parts["part0"] == {"z_start": 0, "z_stop_exclusive": 45}
    assert parts["part1"] == {"z_start": 45, "z_stop_exclusive": 90}
    assert parts["part2"] == {"z_start": 90, "z_stop_exclusive": 135}
    assert parts["part3"] == {"z_start": 135, "z_stop_exclusive": 165}
    train_slices = sum(
        parts[part_id]["z_stop_exclusive"] - parts[part_id]["z_start"]
        for part_id in split["train_ids"]
    )
    val_slices = sum(
        parts[part_id]["z_stop_exclusive"] - parts[part_id]["z_start"]
        for part_id in split["val_ids"]
    )
    assert train_slices == 135
    assert val_slices == 30
    assert split["test_volume_is_independent"] is True


def test_finetune_config_model_training_and_calibration_fields() -> None:
    config = _load_config()

    assert config["dataset"]["name"] == "Lucchi++"
    assert config["model"]["name"] == "MitoNet_v1"
    assert config["model"]["url"] == (
        "https://zenodo.org/api/records/6861565/files/MitoNet_v1.pth/content"
    )
    assert re.fullmatch(r"[0-9a-f]{32}", config["model"]["md5"])
    assert config["model"]["md5"] == "b56fce28d877a3c35b7ca970cec73bc9"

    training = config["training"]
    assert training["epochs"] == 100
    assert training["lr"] == 0.0001
    assert training["seed"] == 42
    assert training["save_every"] == 100

    evaluation = config["evaluation"]
    assert evaluation["default_threshold"] == 0.5
    assert evaluation["calibrate_threshold_on_val"] is True
    assert evaluation["primary_metric"] == "dice"
    grid = evaluation["threshold_grid"]
    assert grid["min"] == 0.05
    assert grid["max"] == 0.95
    assert grid["step"] == 0.005
    assert round((grid["max"] - grid["min"]) / grid["step"]) + 1 == 181


SCRIPT_PATH = ROOT / "examples" / "reproduce_mitonet_lucchi_finetune.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location("mitonet_reproduction", SCRIPT_PATH)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
SCRIPT_MODULE = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(SCRIPT_MODULE)


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT_PATH), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_reproduction_help_runs_without_gpu() -> None:
    result = _run_script("--help")

    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout
    assert "--lucchi-root" in result.stdout
    assert "--pretrained" in result.stdout
    assert "--output-dir" in result.stdout
    assert "--dry-run" in result.stdout


def test_reproduction_dry_run_is_read_only(tmp_path: Path) -> None:
    lucchi_root = tmp_path / "Lucchi++"
    for split_name in ("Train_In", "Train_Out", "Test_In", "Test_Out"):
        (lucchi_root / split_name).mkdir(parents=True)
    pretrained = tmp_path / "MitoNet_v1.pth"
    pretrained.write_bytes(b"placeholder")
    output_dir = tmp_path / "repro-output"

    result = _run_script(
        "--config",
        str(CONFIG_PATH),
        "--lucchi-root",
        str(lucchi_root),
        "--pretrained",
        str(pretrained),
        "--output-dir",
        str(output_dir),
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "Dry run" in result.stdout
    assert str(output_dir / "data" / "train_pool") in result.stdout
    assert not output_dir.exists()


def _write_config(tmp_path: Path, **training_overrides: object) -> Path:
    config = _load_config()
    config["training"].update(training_overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_load_config_accepts_effective_training_overrides(tmp_path: Path) -> None:
    path = _write_config(tmp_path, epochs=2, lr=0.0002)

    config = SCRIPT_MODULE.load_config(path)

    assert config["training"]["epochs"] == 2
    assert config["training"]["lr"] == 0.0002


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("optimizer", "SGD"),
        ("batch_size", 2),
        ("train_slices_per_volume_per_epoch", 8),
        ("val_slices_per_volume_per_epoch", 4),
    ],
)
def test_load_config_rejects_wrapper_fixed_training_fields(
    tmp_path: Path, field: str, value: object
) -> None:
    path = _write_config(tmp_path, **{field: value})

    with pytest.raises(ValueError, match="bundled wrapper"):
        SCRIPT_MODULE.load_config(path)


def test_training_driver_applies_yaml_cudnn_flags(tmp_path: Path) -> None:
    config = _load_config()
    config["training"]["cudnn_deterministic"] = False
    config["training"]["cudnn_benchmark"] = True
    output_dir = tmp_path / "output"
    training_dir = output_dir / "training"
    training_dir.mkdir(parents=True)
    (output_dir / "logs").mkdir()
    (training_dir / "training_summary.json").write_text("{}", encoding="utf-8")
    process = MagicMock()
    process.stdout = iter([])
    process.wait.return_value = 0

    with patch.object(SCRIPT_MODULE.subprocess, "Popen", return_value=process) as popen:
        SCRIPT_MODULE.run_training(config, Path("pretrained.pth"), output_dir, output_dir / "logs" / "test.log")

    command = popen.call_args[0][0]
    driver_code = command[command.index("-c") + 1]
    cudnn = SimpleNamespace(deterministic=None, benchmark=None)
    fake_torch = SimpleNamespace(
        manual_seed=lambda _seed: None,
        cuda=SimpleNamespace(manual_seed_all=lambda _seed: None),
        backends=SimpleNamespace(cudnn=cudnn),
    )
    fake_runpy = SimpleNamespace(run_path=lambda *_args, **_kwargs: None)
    old_argv = sys.argv
    try:
        sys.argv = ["-c", "42", "wrapper.py", "0", "1"]
        with patch.dict(sys.modules, {"torch": fake_torch, "runpy": fake_runpy}):
            exec(driver_code, {})  # noqa: S102 - executes the driver built by this module
    finally:
        sys.argv = old_argv

    assert cudnn.deterministic is False
    assert cudnn.benchmark is True


@pytest.mark.parametrize("kind", ["malformed_yaml", "non_mapping_section"])
def test_invalid_yaml_or_config_section_exits_without_traceback(
    tmp_path: Path, kind: str
) -> None:
    if kind == "malformed_yaml":
        content = "training: [unclosed"
    else:
        config = _load_config()
        config["training"] = []
        content = yaml.safe_dump(config)
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(content, encoding="utf-8")
    pretrained = tmp_path / "pretrained.pth"
    pretrained.touch()

    result = _run_script(
        "--config",
        str(config_path),
        "--lucchi-root",
        str(tmp_path),
        "--pretrained",
        str(pretrained),
        "--dry-run",
    )

    assert result.returncode != 0
    assert "error:" in result.stderr
    assert "Traceback" not in result.stdout + result.stderr


def test_validation_loader_concatenates_all_requested_parts(tmp_path: Path) -> None:
    import numpy as np
    import tifffile

    image_dir = tmp_path / "data" / "train_pool" / "imgs"
    gt_dir = tmp_path / "data" / "train_pool" / "gt"
    image_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    first_image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    second_image = np.arange(12, 24, dtype=np.uint8).reshape(2, 2, 3)
    tifffile.imwrite(image_dir / "part0.tif", first_image)
    tifffile.imwrite(image_dir / "part1.tif", second_image)
    tifffile.imwrite(gt_dir / "part0.tif", first_image > 5)
    tifffile.imwrite(gt_dir / "part1.tif", second_image > 15)

    volume, gt = SCRIPT_MODULE.load_validation_volumes(tmp_path, ["part1", "part0"])

    np.testing.assert_array_equal(volume, np.concatenate([second_image, first_image], axis=0))
    np.testing.assert_array_equal(
        gt, np.concatenate([second_image > 15, first_image > 5], axis=0)
    )
    single_volume, single_gt = SCRIPT_MODULE.load_validation_volumes(tmp_path, ["part0"])
    np.testing.assert_array_equal(single_volume, first_image)
    np.testing.assert_array_equal(single_gt, first_image > 5)


def test_concatenate_volumes_rejects_mismatched_shapes() -> None:
    import numpy as np

    with pytest.raises(ValueError, match="same height and width"):
        SCRIPT_MODULE.concatenate_volumes(
            [np.zeros((2, 3, 4), dtype=np.uint8), np.zeros((2, 3, 5), dtype=np.uint8)]
        )
