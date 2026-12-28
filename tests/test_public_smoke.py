"""Synthetic, no-key smoke tests for the repository."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
_SCAN_EXCLUDED_DIRS = {
    ".venv",
    ".git",
    "data",
    "outputs",
    "runs",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "site-packages",
}


def _iter_repo_files(pattern: str, root: Path | None = None):
    """Yield repository files without traversing local data or environment directories."""
    root = root or ROOT
    for path in root.rglob(pattern):
        if _SCAN_EXCLUDED_DIRS.isdisjoint(path.relative_to(root).parts):
            yield path


def _run(command: list[str], *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "LLM_API_KEY": "",
            "MIMO_API_KEY": "",
            "EMBED_PROVIDER": "",
        }
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_repository_file_scan_skips_local_environment_and_data_dirs(tmp_path: Path) -> None:
    for relative in (".venv/bad.yaml", "data/bad.json", "runs/bad.yml", "nested/good.yaml"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    assert [path.relative_to(tmp_path).as_posix() for path in _iter_repo_files("*.yaml", tmp_path)] == [
        "nested/good.yaml"
    ]
    assert list(_iter_repo_files("*.yml", tmp_path)) == []


def test_all_yaml_files_parse() -> None:
    paths = sorted(_iter_repo_files("*.yaml")) + sorted(_iter_repo_files("*.yml"))
    assert paths
    for path in paths:
        yaml.safe_load(path.read_text(encoding="utf-8"))


def test_all_json_files_parse() -> None:
    paths = sorted(_iter_repo_files("*.json"))
    assert paths
    for path in paths:
        json.loads(path.read_text(encoding="utf-8"))


def test_json_schemas_are_valid() -> None:
    schemas = sorted((ROOT / "benchmark" / "schemas").glob("*.json"))
    assert schemas
    for path in schemas:
        schema = json.loads(path.read_text(encoding="utf-8"))
        validator_class = jsonschema.validators.validator_for(schema)
        validator_class.check_schema(schema)


def test_benchmark_registry_conforms_to_dataset_schema() -> None:
    registry_path = ROOT / "benchmark" / "registry" / "datasets.json"
    schema_path = ROOT / "benchmark" / "schemas" / "dataset.schema.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    assert registry["datasets"]
    for dataset in registry["datasets"]:
        validator.validate(dataset)
        assert dataset["license"]["status"] in {"verified", "unknown", "restricted"}
        for asset in dataset["assets"]:
            assert asset["local_status"] == "not-bundled"


def test_benchmark_tasks_reference_known_datasets() -> None:
    datasets = json.loads((ROOT / "benchmark" / "registry" / "datasets.json").read_text())
    tasks = json.loads((ROOT / "benchmark" / "registry" / "tasks.json").read_text())
    dataset_ids = {dataset["id"] for dataset in datasets["datasets"]}

    assert tasks["tasks"]
    assert all(task["dataset_id"] in dataset_ids for task in tasks["tasks"])


def test_lucchi_plus_mirror_preserves_original_provenance_without_duplicate_assets() -> None:
    registry = json.loads((ROOT / "benchmark" / "registry" / "datasets.json").read_text())
    dataset = next(item for item in registry["datasets"] if item["id"] == "lucchi-plus")

    assert len(dataset["assets"]) == 1
    asset = dataset["assets"][0]
    assert asset["id"] == "official-archive"
    assert asset["local_filename"] == "lucchi_pp.zip"
    assert asset["url"] == (
        "https://huggingface.co/pytc/tutorial/resolve/main/"
        "mito_lucchi%2B%2B/lucchi%2B%2B.zip?download=true"
    )
    assert asset["exact_bytes"] == 221241859
    assert asset["sha256"] == "d6c29c25db29780f068b40edf27918ad4af8a1ce7d699f043ed91c6b012a0637"
    assert asset["original_url"] == "https://www.casser.io/files/lucchi_pp.zip"
    assert asset["original_md5"] == "32836ed26644eae4a40d372f1dc91c81"
    assert asset["original_sha256"] == (
        "770ce9e98fc6f29c1b1a250c637e6c5125f2b5f1260e5a7687b55a79e2e8844d"
    )


def test_benchmark_cli_list_is_read_only_json() -> None:
    result = _run(
        [sys.executable, "-B", "-m", "em_sciencebench", "datasets", "list"],
        extra_env={"PYTHONPATH": str(ROOT / "benchmark" / "src")},
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert {row["id"] for row in payload["result"]} >= {"cremi", "lucchi-plus"}


def test_lucchi_plus_plan_uses_reachable_mirror() -> None:
    result = _run(
        [
            sys.executable,
            "-B",
            "-m",
            "em_sciencebench",
            "datasets",
            "plan",
            "lucchi-plus",
            "--asset",
            "official-archive",
        ],
        extra_env={"PYTHONPATH": str(ROOT / "benchmark" / "src")},
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["result"]["will_write"] is False
    assert payload["result"]["url"].startswith("https://huggingface.co/pytc/tutorial/")
    assert payload["result"]["approx_bytes"] == 221241859
    assert payload["result"]["sha256_available"] is True


def test_agent_cli_help_needs_no_key() -> None:
    result = _run(
        [sys.executable, "-B", "-m", "em_recon_agent", "--help"],
        extra_env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == 0, result.stderr
    assert "--data-path" in result.stdout
    assert "--dry-run" in result.stdout


def test_mitonet_wrapper_help_documents_validation_ids() -> None:
    wrapper = ROOT / "src" / "em_recon_agent" / "scripts" / "_mitonet_finetune_wrapper.py"
    result = _run([sys.executable, "-B", str(wrapper), "--help"])

    assert result.returncode == 0, result.stderr
    assert "--val-ids" in result.stdout
    assert "keep held-out test volumes in a separate directory" in " ".join(result.stdout.split())


def test_skill_pipeline_dry_run_with_synthetic_config(tmp_path: Path) -> None:
    config = {
        "input": {
            "path": "vol_a.tif",
            "format": "tiff-stack",
            "data_kind": "image",
            "axis_order": "zyx",
            "voxel_size": [5, 5, 5],
            "voxel_unit": "nm",
            "offset": [0, 0, 0],
        },
        "stages": ["inspect", "convert", "evaluate"],
        "execution": {"dry_run": True, "overwrite": False},
    }
    config_path = tmp_path / "project.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    script = ROOT / "skills" / "em-volume-reconstruction-workflow" / "scripts" / "run_pipeline.py"

    result = _run([sys.executable, "-B", str(script), str(config_path)])

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["unknown_stages"] == []
    assert len(payload["plan"]) == 3


def test_skill_dataset_manifest_validation_with_synthetic_cases(tmp_path: Path) -> None:
    manifest = [
        {
            "case_id": "case-a",
            "specimen_id": "specimen-a",
            "image": "vol_a.tif",
            "label": "vol_a_labels.tif",
            "split": "train",
        },
        {
            "case_id": "case-b",
            "specimen_id": "specimen-b",
            "image": "vol_b.tif",
            "label": "vol_b_labels.tif",
            "split": "val",
        },
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    script = ROOT / "skills" / "em-dataset-prepare" / "scripts" / "check_dataset_manifest.py"

    result = _run([sys.executable, "-B", str(script), str(manifest_path)])

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload == {"valid": True, "case_count": 2, "errors": []}
