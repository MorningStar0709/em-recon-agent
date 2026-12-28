from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parents[2]


def _resource_path(relative_path: str) -> Path:
    """Prefer packaged resources, falling back to the source checkout."""
    package_path = Path(__file__).resolve().parent / relative_path
    if package_path.exists():
        return package_path
    return Path(__file__).resolve().parents[2] / relative_path


def registry_path() -> Path:
    """Return the active dataset registry path."""
    return _resource_path("registry/datasets.json")


def schema_dir() -> Path:
    """Return the active JSON schema directory."""
    return _resource_path("schemas")


REGISTRY = registry_path()
SCHEMA_DIR = schema_dir()
DATA_ROOT = Path.cwd() / "data" / "raw"


def envelope(tool: str, ok: bool, result: Any = None, code: str | None = None, message: str | None = None) -> dict[str, Any]:
    error = None if ok else {"code": code, "message": message}
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "result": result,
        "error": error,
        "provenance": {"tool": tool, "timestamp": datetime.now(timezone.utc).isoformat()},
    }


def load_registry() -> dict[str, Any]:
    return json.loads(registry_path().read_text(encoding="utf-8"))


def find(dataset_id: str, asset_id: str | None = None):
    dataset = next((d for d in load_registry()["datasets"] if d["id"] == dataset_id), None)
    if dataset is None:
        return None, None, envelope("datasets.find", False, code="unknown_dataset", message=f"Unknown dataset: {dataset_id}")
    if asset_id is None:
        return dataset, None, None
    asset = next((a for a in dataset.get("assets", []) if a["id"] == asset_id), None)
    if asset is None:
        return dataset, None, envelope("datasets.find", False, code="unknown_asset", message=f"Unknown asset: {asset_id}")
    return dataset, asset, None


def asset_path(dataset_id: str, asset: dict[str, Any]) -> Path:
    if asset.get("local_filename"):
        return DATA_ROOT / dataset_id / asset["local_filename"]
    suffix = Path(urlparse(asset["url"]).path).suffix or ".bin"
    return DATA_ROOT / dataset_id / f"{asset['id']}{suffix}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_list(_: argparse.Namespace) -> dict[str, Any]:
    rows = [{"id": d["id"], "name": d["name"], "status": d["status"], "license_status": d["license"]["status"], "asset_count": len(d.get("assets", []))} for d in load_registry()["datasets"]]
    return envelope("datasets.list", True, rows)


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    dataset, asset, error = find(args.dataset, args.asset)
    if error:
        return error
    path = asset_path(dataset["id"], asset)
    free = shutil.disk_usage(path.parent if path.parent.exists() else ROOT).free
    size = asset.get("approx_bytes")
    result = {"dataset_id": dataset["id"], "asset_id": asset["id"], "destination": str(path), "url": asset.get("url"), "approx_bytes": size, "free_bytes": free, "fits_with_20_percent_margin": None if size is None else free >= int(size * 1.2), "license_status": dataset["license"]["status"], "redistribution_allowed": dataset["license"]["redistribution_allowed"], "download_policy": asset["download_policy"], "sha256_available": bool(asset.get("sha256")), "will_write": False}
    return envelope("datasets.plan", True, result)


def cmd_fetch(args: argparse.Namespace) -> dict[str, Any]:
    dataset, asset, error = find(args.dataset, args.asset)
    if error:
        return error
    if not asset.get("url"):
        return envelope("datasets.fetch", False, code="missing_url", message="No verified asset URL is registered")
    path = asset_path(dataset["id"], asset)
    partial = path.with_suffix(path.suffix + ".partial")
    if path.exists():
        actual_size = path.stat().st_size
        expected_size = asset.get("exact_bytes")
        if expected_size is None or actual_size == expected_size:
            return envelope("datasets.fetch", True, {"status": "already_downloaded", "path": str(path), "bytes": actual_size})
        if partial.exists():
            return envelope("datasets.fetch", False, code="ambiguous_partial", message="Both completed and partial paths exist; manual review required")
        path.replace(partial)
    size = asset.get("approx_bytes")
    free = shutil.disk_usage(path.parent if path.parent.exists() else ROOT).free
    if size is not None and free < int(size * 1.2):
        return envelope("datasets.fetch", False, code="insufficient_disk", message="Less than the required size plus 20% safety margin")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for _ in range(20):
            start = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(asset["url"], headers={"User-Agent": "EM-ScienceBench/0.1"})
            if start:
                request.add_header("Range", f"bytes={start}-")
            with urllib.request.urlopen(request) as response:
                is_partial_response = response.status == 206
                mode = "ab" if start and is_partial_response else "wb"
                with partial.open(mode) as output:
                    shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
            expected = asset.get("exact_bytes")
            if expected is None or partial.stat().st_size >= expected:
                break
        expected = asset.get("exact_bytes")
        if expected is not None and partial.stat().st_size != expected:
            return envelope("datasets.fetch", False, result={"partial_path": str(partial), "bytes": partial.stat().st_size, "expected_bytes": expected}, code="incomplete_download", message="Transfer ended before the registered exact size")
        partial.replace(path)
    except Exception as exc:
        return envelope("datasets.fetch", False, code="download_failed", message=str(exc))
    return envelope("datasets.fetch", True, {"status": "downloaded", "path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})


def cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    dataset, asset, error = find(args.dataset, args.asset)
    if error:
        return error
    path = asset_path(dataset["id"], asset)
    if not path.exists():
        return envelope("datasets.verify", False, code="not_downloaded", message=str(path))
    actual = sha256(path)
    expected = asset.get("sha256")
    result = {"path": str(path), "bytes": path.stat().st_size, "sha256": actual, "expected_sha256": expected, "verified": expected == actual if expected else None, "status": "checksum-matched" if expected == actual else ("checksum-unregistered" if not expected else "checksum-mismatch")}
    if expected and expected != actual:
        return envelope("datasets.verify", False, result=result, code="checksum_mismatch", message="Downloaded file does not match registry")
    return envelope("datasets.verify", True, result)


def cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    dataset, asset, error = find(args.dataset, args.asset)
    if error:
        return error
    path = asset_path(dataset["id"], asset)
    if not path.exists():
        return envelope("datasets.inspect", False, code="not_downloaded", message=str(path))
    try:
        import h5py

        items: list[dict[str, Any]] = []
        with h5py.File(path, "r") as handle:
            def collect(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    attrs = {key: value.tolist() if hasattr(value, "tolist") else value for key, value in obj.attrs.items()}
                    items.append({"path": name, "shape": list(obj.shape), "dtype": str(obj.dtype), "attributes": attrs})
            handle.visititems(collect)
    except Exception as exc:
        return envelope("datasets.inspect", False, code="invalid_container", message=str(exc))
    return envelope("datasets.inspect", True, {"dataset_id": dataset["id"], "asset_id": asset["id"], "split": asset.get("split"), "path": str(path), "datasets": items})


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="em-sciencebench")
    group = root.add_subparsers(dest="group", required=True)
    datasets = group.add_parser("datasets")
    commands = datasets.add_subparsers(dest="command", required=True)
    commands.add_parser("list").set_defaults(func=cmd_list)
    for name, func in (("plan", cmd_plan), ("fetch", cmd_fetch), ("verify", cmd_verify), ("inspect", cmd_inspect)):
        command = commands.add_parser(name)
        command.add_argument("dataset")
        command.add_argument("--asset", required=True)
        command.set_defaults(func=func)
    return root


def main() -> None:
    args = parser().parse_args()
    response = args.func(args)
    print(json.dumps(response, ensure_ascii=False, indent=2))
    sys.exit(0 if response["ok"] else 2)


if __name__ == "__main__":
    main()
