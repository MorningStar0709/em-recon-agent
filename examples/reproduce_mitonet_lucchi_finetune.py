"""Reproduce the public MitoNet_v1 fine-tuning experiment on Lucchi++.

The script prepares the official train/test PNG pairs, calibrates thresholds on
validation slices from the training volume, fine-tunes the bundled MitoNet
wrapper, and reports independent test-volume metrics. All artifacts are written
under
``--output-dir``; the source dataset is read-only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "mitonet_lucchi_finetune.yaml"
WRAPPER = REPO_ROOT / "src" / "em_recon_agent" / "scripts" / "_mitonet_finetune_wrapper.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments without importing GPU dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"YAML protocol config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--lucchi-root",
        type=Path,
        required=True,
        help="Dataset root containing Train_In, Train_Out, Test_In, and Test_Out",
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
        required=True,
        help="MitoNet_v1 TorchScript .pth file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("repro_mitonet_ft"),
        help="Directory for all generated artifacts (default: ./repro_mitonet_ft)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the plan without writing files or using a GPU",
    )
    return parser.parse_args(argv)


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the public reproduction config."""
    import yaml

    with path.open(encoding="utf-8") as handle:
        try:
            config = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")

    dataset = config["dataset"]
    split = config["split"]
    expected_slices = int(dataset["expected_slices_per_volume"])
    train_ids = list(split["train_ids"])
    val_ids = list(split["val_ids"])
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        raise ValueError("Training and validation IDs must be non-empty and disjoint")
    if split.get("test_volume_is_independent") is not True:
        raise ValueError("The official test volume must remain independent")

    covered: list[int] = []
    for part_id in (*train_ids, *val_ids):
        part = split["parts"][part_id]
        start = int(part["z_start"])
        stop = int(part["z_stop_exclusive"])
        if not 0 <= start < stop <= expected_slices:
            raise ValueError(f"Invalid z range for {part_id}: [{start}, {stop})")
        covered.extend(range(start, stop))
    if sorted(covered) != list(range(expected_slices)) or len(covered) != len(set(covered)):
        raise ValueError("Split parts must cover every training slice exactly once")

    model = config["model"]
    if not re.fullmatch(r"[0-9a-f]{32}", str(model["md5"])):
        raise ValueError("model.md5 must be a lowercase 32-character MD5 digest")
    if model["name"] != "MitoNet_v1":
        raise ValueError("This reproduction protocol requires MitoNet_v1")

    training = config["training"]
    if int(training["epochs"]) <= 0 or float(training["lr"]) <= 0:
        raise ValueError("training.epochs and training.lr must be positive")
    if int(training["save_every"]) <= 0:
        raise ValueError("training.save_every must be positive")
    fixed_fields = {
        "optimizer": "Adam",
        "batch_size": 1,
        "train_slices_per_volume_per_epoch": 4,
        "val_slices_per_volume_per_epoch": 2,
    }
    for field, expected in fixed_fields.items():
        if training.get(field) != expected:
            raise ValueError(
                f"training.{field} must be {expected!r}; the bundled wrapper fixes this value"
            )
    for field in ("cudnn_deterministic", "cudnn_benchmark"):
        if not isinstance(training.get(field), bool):
            raise ValueError(f"training.{field} must be a boolean")

    evaluation = config["evaluation"]
    grid = evaluation["threshold_grid"]
    grid_min = float(grid["min"])
    grid_max = float(grid["max"])
    grid_step = float(grid["step"])
    if not 0 < grid_min < grid_max < 1 or grid_step <= 0:
        raise ValueError("Invalid calibration threshold grid")
    if evaluation.get("calibrate_threshold_on_val") is not True:
        raise ValueError("This protocol requires validation-set threshold calibration")
    return config


def validate_input_paths(
    config: dict[str, Any], lucchi_root: Path, pretrained: Path, output_dir: Path
) -> None:
    """Check read-only inputs and reject outputs inside the source dataset."""
    for split_name in ("Train_In", "Train_Out", "Test_In", "Test_Out"):
        directory = lucchi_root / split_name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {directory}")
    if not pretrained.is_file():
        raise FileNotFoundError(f"Missing pretrained weights: {pretrained}")
    if not WRAPPER.is_file():
        raise FileNotFoundError(f"Missing bundled wrapper: {WRAPPER}")
    if output_dir == lucchi_root or lucchi_root in output_dir.parents:
        raise ValueError("--output-dir must be outside --lucchi-root")
    if int(config["dataset"]["expected_slices_per_volume"]) != 165:
        raise ValueError("The public Lucchi++ protocol expects 165 slices per volume")


def numeric_map(directory: Path) -> dict[int, Path]:
    """Map PNG files by the final numeric component of each filename stem."""
    paths: dict[int, Path] = {}
    for path in directory.glob("*.png"):
        numbers = re.findall(r"\d+", path.stem)
        if not numbers:
            raise ValueError(f"No numeric ID in {path}")
        key = int(numbers[-1])
        if key in paths:
            raise ValueError(f"Duplicate numeric ID {key} in {directory}")
        paths[key] = path
    return paths


def paired_paths(
    lucchi_root: Path, split_name: str, expected_slices: int
) -> tuple[dict[int, Path], dict[int, Path], list[int]]:
    """Pair train or test PNGs by numeric ID and validate the complete volume."""
    images = numeric_map(lucchi_root / f"{split_name}_In")
    labels = numeric_map(lucchi_root / f"{split_name}_Out")
    ids = sorted(images.keys() & labels.keys())
    if (
        len(images) != expected_slices
        or len(labels) != expected_slices
        or len(ids) != expected_slices
    ):
        raise ValueError(
            f"{split_name}: expected {expected_slices}/{expected_slices}/{expected_slices} "
            f"image/label/paired files, got {len(images)}/{len(labels)}/{len(ids)}"
        )
    if ids != list(range(expected_slices)):
        raise ValueError(f"{split_name}: IDs are not exactly 0..{expected_slices - 1}")
    return images, labels, ids


def read_pair(image_path: Path, label_path: Path, shape_hw: tuple[int, int]) -> tuple[Any, Any]:
    """Read one image/label pair, converting the label to uint8 0/255."""
    import numpy as np
    from PIL import Image

    with Image.open(image_path) as image:
        image_array = np.asarray(image.convert("L"))
    with Image.open(label_path) as label:
        label_array = np.asarray(label.convert("L"))
    if image_array.shape != shape_hw or label_array.shape != shape_hw:
        raise ValueError(
            f"Unexpected shapes for {image_path.name}/{label_path.name}: "
            f"{image_array.shape}/{label_array.shape}, expected {shape_hw}"
        )
    return image_array, (label_array > 0).astype(np.uint8) * 255


def stack_volume(
    lucchi_root: Path,
    split_name: str,
    ids: list[int],
    shape_hw: tuple[int, int],
) -> tuple[Any, Any]:
    """Stack one complete PNG volume in numeric z order."""
    import numpy as np

    images, labels, all_ids = paired_paths(lucchi_root, split_name, len(ids))
    if ids != all_ids:
        raise ValueError("Requested IDs do not match the complete paired volume")
    image_stack = np.empty((len(ids), *shape_hw), dtype=np.uint8)
    label_stack = np.empty_like(image_stack)
    for output_z, source_z in enumerate(ids):
        image_stack[output_z], label_stack[output_z] = read_pair(
            images[source_z], labels[source_z], shape_hw
        )
    return image_stack, label_stack


def concatenate_volumes(volumes: list[Any]) -> Any:
    """Concatenate same-height/width volumes along z in the supplied order."""
    import numpy as np

    if not volumes:
        raise ValueError("At least one validation volume is required")
    arrays = [np.asarray(volume) for volume in volumes]
    if any(array.ndim != 3 for array in arrays):
        raise ValueError("Validation volumes must be three-dimensional")
    expected_hw = arrays[0].shape[1:]
    if any(array.shape[1:] != expected_hw for array in arrays):
        raise ValueError("Validation volumes must have the same height and width")
    return np.concatenate(arrays, axis=0)


def load_validation_volumes(output_dir: Path, val_ids: list[str]) -> tuple[Any, Any]:
    """Load and concatenate every configured validation part for calibration."""
    import tifffile

    if not val_ids:
        raise ValueError("At least one validation ID is required")
    pool = output_dir / "data" / "train_pool"
    images = [tifffile.imread(pool / "imgs" / f"{val_id}.tif") for val_id in val_ids]
    labels = [tifffile.imread(pool / "gt" / f"{val_id}.tif") for val_id in val_ids]
    return concatenate_volumes(images), concatenate_volumes(labels) > 0


def write_json(path: Path, payload: Any) -> None:
    """Write a human-readable JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def log(message: str, log_path: Path | None = None) -> None:
    """Print a progress line and append it to the run log when available."""
    print(message, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")


def prepare_data(
    config: dict[str, Any], lucchi_root: Path, output_dir: Path, log_path: Path
) -> dict[str, Any]:
    """Create leakage-safe train-pool and independent-test TIFF volumes."""
    import numpy as np
    import tifffile

    dataset = config["dataset"]
    expected_slices = int(dataset["expected_slices_per_volume"])
    shape_hw = tuple(int(value) for value in dataset["image_shape_hw"])
    train_pool = output_dir / "data" / "train_pool"
    test_dir = output_dir / "data" / "test"
    for directory in (train_pool / "imgs", train_pool / "gt", test_dir):
        directory.mkdir(parents=True, exist_ok=True)

    log("Preparing official training volume (read-only PNG source)", log_path)
    train_images, train_labels = stack_volume(
        lucchi_root, "Train", list(range(expected_slices)), shape_hw
    )
    part_records = []
    for part_id in (*config["split"]["train_ids"], *config["split"]["val_ids"]):
        part = config["split"]["parts"][part_id]
        start = int(part["z_start"])
        stop = int(part["z_stop_exclusive"])
        image_path = train_pool / "imgs" / f"{part_id}.tif"
        label_path = train_pool / "gt" / f"{part_id}.tif"
        tifffile.imwrite(image_path, train_images[start:stop], photometric="minisblack")
        tifffile.imwrite(label_path, train_labels[start:stop], photometric="minisblack")
        part_records.append(
            {
                "id": part_id,
                "z_start": start,
                "z_stop_exclusive": stop,
                "slices": stop - start,
                "image": str(image_path.relative_to(output_dir)),
                "gt": str(label_path.relative_to(output_dir)),
            }
        )
    train_foreground = int(np.count_nonzero(train_labels))
    train_total = int(train_labels.size)
    del train_images, train_labels
    gc.collect()

    log("Preparing independent official test volume (read-only PNG source)", log_path)
    test_images, test_labels = stack_volume(
        lucchi_root, "Test", list(range(expected_slices)), shape_hw
    )
    test_image_path = test_dir / "test_img.tif"
    test_label_path = test_dir / "test_gt.tif"
    tifffile.imwrite(test_image_path, test_images, photometric="minisblack")
    tifffile.imwrite(test_label_path, test_labels, photometric="minisblack")
    test_foreground = int(np.count_nonzero(test_labels))
    test_total = int(test_labels.size)
    del test_images, test_labels
    gc.collect()

    manifest = {
        "dataset": dataset["name"],
        "source_root": str(lucchi_root),
        "pairing_rule": dataset["pairing_rule"],
        "image_shape_hw": list(shape_hw),
        "gt_encoding": dataset["ground_truth_encoding"],
        "train": {
            "paired_slices": expected_slices,
            "foreground_pixels": train_foreground,
            "total_pixels": train_total,
            "foreground_ratio": train_foreground / train_total,
            "parts": part_records,
        },
        "test": {
            "paired_slices": expected_slices,
            "foreground_pixels": test_foreground,
            "total_pixels": test_total,
            "foreground_ratio": test_foreground / test_total,
            "image": str(test_image_path.relative_to(output_dir)),
            "gt": str(test_label_path.relative_to(output_dir)),
        },
        "split": {
            "train": list(config["split"]["train_ids"]),
            "train_slices": sum(
                int(config["split"]["parts"][part_id]["z_stop_exclusive"])
                - int(config["split"]["parts"][part_id]["z_start"])
                for part_id in config["split"]["train_ids"]
            ),
            "val": list(config["split"]["val_ids"]),
            "val_slices": sum(
                int(config["split"]["parts"][part_id]["z_stop_exclusive"])
                - int(config["split"]["parts"][part_id]["z_start"])
                for part_id in config["split"]["val_ids"]
            ),
            "test_slices": expected_slices,
            "leakage_control": "Test TIFFs are outside train_pool and never passed to the wrapper.",
        },
    }
    write_json(output_dir / "data" / "data_manifest.json", manifest)
    log(f"Data ready: {manifest['split']}", log_path)
    return manifest


def verify_md5(path: Path, expected: str) -> None:
    """Verify the pretrained checkpoint against the configured MD5 digest."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Pretrained MD5 mismatch: expected {expected}, got {actual}")


def extract_semantic(output: Any) -> Any:
    """Extract raw semantic logits using the bundled wrapper's output rules."""
    import torch

    if isinstance(output, dict):
        for key in ("sem_logits", "sem", "semantic", "semantic_logits"):
            if key in output:
                return output[key]
        for value in output.values():
            if isinstance(value, torch.Tensor) and value.dim() == 4:
                return value
        return list(output.values())[0]
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def load_model(pretrained: Path, best_model: Path | None, device: str) -> Any:
    """Load MitoNet TorchScript and optionally apply a fine-tuned state dict."""
    import torch

    model = torch.jit.load(str(pretrained), map_location="cpu")
    if best_model is not None:
        state = torch.load(str(best_model), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model.to(device).eval()


def infer_volume(
    model: Any,
    volume: Any,
    device: str,
    label: str,
    log_path: Path,
) -> tuple[Any, float]:
    """Infer a volume and retain probabilities in memory as float32."""
    import numpy as np
    import torch

    probabilities = np.empty(volume.shape, dtype=np.float32)
    started = time.perf_counter()
    with torch.no_grad():
        for z in range(volume.shape[0]):
            slc = volume[z].astype(np.float32) / 255.0
            slc_t = torch.from_numpy(slc).unsqueeze(0).unsqueeze(0).to(device)
            output = model(slc_t)
            sem_logits = extract_semantic(output)
            expected_shape = (1, 1, *volume.shape[1:])
            if tuple(sem_logits.shape) != expected_shape:
                raise ValueError(
                    f"Unexpected semantic shape at z={z}: {tuple(sem_logits.shape)}"
                )
            probability = torch.sigmoid(sem_logits)[0, 0].detach().cpu().numpy()
            if probability.dtype != np.float32:
                raise ValueError(f"Expected float32 probabilities, got {probability.dtype}")
            probabilities[z] = probability
            if (z + 1) % 25 == 0 or z == 0 or z + 1 == volume.shape[0]:
                log(f"{label}: inferred {z + 1}/{volume.shape[0]} slices", log_path)
    return probabilities, time.perf_counter() - started


def volume_metrics(gt: Any, probabilities: Any, threshold: float) -> dict[str, Any]:
    """Compute micro/volume-level confusion counts, Dice, and IoU."""
    import numpy as np

    prediction = probabilities >= threshold
    tp = int(np.count_nonzero(gt & prediction))
    fp = int(np.count_nonzero(~gt & prediction))
    fn = int(np.count_nonzero(gt & ~prediction))
    dice_den = 2 * tp + fp + fn
    iou_den = tp + fp + fn
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": 1.0 if dice_den == 0 else 2 * tp / dice_den,
        "iou": 1.0 if iou_den == 0 else tp / iou_den,
        "gt_foreground_pixels": int(np.count_nonzero(gt)),
        "total_pixels": int(gt.size),
    }


def threshold_grid(config: dict[str, Any]) -> list[float]:
    """Return the configured inclusive calibration grid."""
    grid = config["evaluation"]["threshold_grid"]
    minimum = float(grid["min"])
    maximum = float(grid["max"])
    step = float(grid["step"])
    count = round((maximum - minimum) / step) + 1
    return [round(minimum + index * step, 10) for index in range(count)]


def calibrate_threshold(
    gt: Any, probabilities: Any, config: dict[str, Any]
) -> dict[str, Any]:
    """Select the first threshold maximizing validation volume-level Dice."""
    best_threshold: float | None = None
    best_metrics: dict[str, Any] | None = None
    candidates = threshold_grid(config)
    for threshold in candidates:
        metrics = volume_metrics(gt, probabilities, threshold)
        if best_metrics is None or metrics["dice"] > best_metrics["dice"]:
            best_threshold = threshold
            best_metrics = metrics
    if best_threshold is None or best_metrics is None:
        raise ValueError("Calibration produced no threshold")
    return {
        "threshold": best_threshold,
        "candidate_count": len(candidates),
        "candidate_min": candidates[0],
        "candidate_max": candidates[-1],
        "candidate_step": float(config["evaluation"]["threshold_grid"]["step"]),
        "selection_metric": "volume-level Dice on validation " + ", ".join(config["split"]["val_ids"]),
        "validation_metrics": best_metrics,
    }


def evaluate_model(
    model: Any,
    val_volume: Any,
    val_gt: Any,
    test_volume: Any,
    test_gt: Any,
    device: str,
    config: dict[str, Any],
    label: str,
    log_path: Path,
) -> dict[str, Any]:
    """Evaluate default and validation-calibrated thresholds on the test volume."""
    log(f"{label}: inferring validation {', '.join(config['split']['val_ids'])}", log_path)
    val_probabilities, val_seconds = infer_volume(model, val_volume, device, label, log_path)
    calibration = calibrate_threshold(val_gt, val_probabilities, config)
    log(f"{label}: validation t*={calibration['threshold']:.3f}", log_path)
    del val_probabilities
    gc.collect()

    log(f"{label}: inferring independent test volume", log_path)
    test_probabilities, test_seconds = infer_volume(model, test_volume, device, label, log_path)
    default_metrics = volume_metrics(
        test_gt, test_probabilities, float(config["evaluation"]["default_threshold"])
    )
    calibrated_metrics = volume_metrics(test_gt, test_probabilities, calibration["threshold"])
    del test_probabilities
    gc.collect()
    return {
        "default": default_metrics,
        "val_calibrated": calibrated_metrics,
        "calibration": calibration,
        "validation_inference_seconds": val_seconds,
        "test_inference_seconds": test_seconds,
    }


def run_training(
    config: dict[str, Any],
    pretrained: Path,
    output_dir: Path,
    log_path: Path,
) -> dict[str, Any]:
    """Invoke the bundled wrapper in a seeded subprocess and capture its log."""
    training = config["training"]
    training_dir = output_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    training_log = output_dir / "logs" / "training.log"
    driver_code = """
import runpy
import sys
import numpy as np
import torch

seed = int(sys.argv[1])
wrapper = sys.argv[2]
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = sys.argv[3] == "1"
torch.backends.cudnn.benchmark = sys.argv[4] == "1"
sys.argv = [wrapper, *sys.argv[5:]]
runpy.run_path(wrapper, run_name="__main__")
"""
    command = [
        sys.executable,
        "-B",
        "-c",
        driver_code,
        str(int(training["seed"])),
        str(WRAPPER),
        "1" if training["cudnn_deterministic"] else "0",
        "1" if training["cudnn_benchmark"] else "0",
        "--data",
        str(output_dir / "data" / "train_pool" / "imgs"),
        "--gt",
        str(output_dir / "data" / "train_pool" / "gt"),
        "--pretrained",
        str(pretrained),
        "--output",
        str(training_dir),
        "--epochs",
        str(int(training["epochs"])),
        "--lr",
        str(float(training["lr"])),
        "--train-ids",
        ",".join(config["split"]["train_ids"]),
        "--val-ids",
        ",".join(config["split"]["val_ids"]),
        "--save-every",
        str(int(training["save_every"])),
    ]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log("Starting seeded MitoNet fine-tuning subprocess", log_path)
    started = time.perf_counter()
    with training_log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("Could not capture training subprocess output")
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            log(line.rstrip(), log_path)
        return_code = process.wait()
    wall_seconds = time.perf_counter() - started
    if return_code != 0:
        raise RuntimeError(f"MitoNet training failed with exit code {return_code}")
    summary_path = training_dir / "training_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Training finished without {summary_path}")
    wrapper_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "optimizer": training["optimizer"],
        "epochs": int(training["epochs"]),
        "lr": float(training["lr"]),
        "seed": int(training["seed"]),
        "save_every": int(training["save_every"]),
        "batch_size": int(training["batch_size"]),
        "train_slices_per_volume_per_epoch": int(
            training["train_slices_per_volume_per_epoch"]
        ),
        "val_slices_per_volume_per_epoch": int(training["val_slices_per_volume_per_epoch"]),
        "cudnn_deterministic": bool(training["cudnn_deterministic"]),
        "cudnn_benchmark": bool(training["cudnn_benchmark"]),
        "train_ids": list(config["split"]["train_ids"]),
        "val_ids": list(config["split"]["val_ids"]),
        "wall_time_seconds": wall_seconds,
        "wrapper_summary": wrapper_summary,
    }


def print_summary(metrics: dict[str, Any], log_path: Path) -> None:
    """Print the four primary test metrics in a compact table."""
    lines = [
        "",
        "MitoNet_v1 Lucchi++ reproduction summary",
        "Model                  Threshold       Dice        IoU          TP         FP          FN",
    ]
    for model_name, key in (("Pre-trained", "before"), ("Fine-tuned", "after")):
        evaluation = metrics["evaluation"][key]
        for mode_name, mode_key in (("Default", "default"), ("Val-calibrated", "val_calibrated")):
            row = evaluation[mode_key]
            threshold = f"{row['threshold']:.3f}"
            lines.append(
                f"{model_name + ' ' + mode_name:<24} {threshold:>8} "
                f"{row['dice']:>11.7f} {row['iou']:>11.7f} "
                f"{row['tp']:>11} {row['fp']:>11} {row['fn']:>11}"
            )
    lines.append(
        f"Training wall time: {metrics['training']['wall_time_seconds']:.3f} s; "
        f"wrapper time: {metrics['training']['wrapper_summary']['total_time_seconds']:.3f} s"
    )
    lines.append(f"Metrics JSON: {metrics['artifacts']['reproduction_metrics']}")
    log("\n".join(lines), log_path)


def run(args: argparse.Namespace) -> int:
    """Execute the complete reproduction or a read-only dry run."""
    config_path = args.config.expanduser().resolve()
    lucchi_root = args.lucchi_root.expanduser().resolve()
    pretrained = args.pretrained.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    config = load_config(config_path)
    validate_input_paths(config, lucchi_root, pretrained, output_dir)

    if args.dry_run:
        print("Dry run: no files will be written and no GPU is required.")
        print(f"Config: {config_path}")
        print(f"Lucchi++ root: {lucchi_root}")
        print(f"Pretrained weights: {pretrained}")
        print(f"Output directory: {output_dir}")
        print("Planned steps:")
        print(f"  1. Prepare train_pool TIFFs under {output_dir / 'data' / 'train_pool'}")
        print(f"  2. Prepare independent test TIFFs under {output_dir / 'data' / 'test'}")
        print(f"  3. Infer Before and calibrate on validation {', '.join(config['split']['val_ids'])}")
        print(f"  4. Fine-tune with {WRAPPER}")
        print(f"  5. Infer After and calibrate on validation {', '.join(config['split']['val_ids'])}")
        print(f"  6. Write {output_dir / 'reproduction_metrics.json'}")
        return 0

    import numpy as np
    import torch
    import tifffile

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Fine-tuning requires a CUDA GPU; the bundled wrapper has no CPU fallback"
        )
    device = "cuda"
    verify_md5(pretrained, str(config["model"]["md5"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "logs" / "reproduction.log"
    log(f"Reproduction started; device={torch.cuda.get_device_name(0)}", log_path)

    manifest = prepare_data(config, lucchi_root, output_dir, log_path)
    val_volume, val_gt = load_validation_volumes(output_dir, config["split"]["val_ids"])
    test_volume = tifffile.imread(output_dir / "data" / "test" / "test_img.tif")
    test_gt = tifffile.imread(output_dir / "data" / "test" / "test_gt.tif") > 0
    expected_hw = tuple(int(value) for value in config["dataset"]["image_shape_hw"])
    expected_val_shape = (int(manifest["split"]["val_slices"]), *expected_hw)
    expected_test_shape = (int(config["dataset"]["expected_slices_per_volume"]), *expected_hw)
    if val_volume.shape != expected_val_shape or test_volume.shape != expected_test_shape:
        raise ValueError(
            f"Unexpected prepared volume shapes: {val_volume.shape}, {test_volume.shape}"
        )
    if val_gt.shape != val_volume.shape or test_gt.shape != test_volume.shape:
        raise ValueError("Prepared ground-truth shapes do not match image volumes")

    log("Before: loading pretrained MitoNet_v1", log_path)
    before_model = load_model(pretrained, None, device)
    before = evaluate_model(
        before_model,
        val_volume,
        val_gt,
        test_volume,
        test_gt,
        device,
        config,
        "Before",
        log_path,
    )
    del before_model
    torch.cuda.empty_cache()
    gc.collect()

    training_summary = run_training(config, pretrained, output_dir, log_path)
    best_model = output_dir / "training" / "best_model.pth"
    if not best_model.is_file():
        raise RuntimeError(f"Missing fine-tuned checkpoint: {best_model}")

    log("After: loading fine-tuned MitoNet_v1", log_path)
    after_model = load_model(pretrained, best_model, device)
    after = evaluate_model(
        after_model,
        val_volume,
        val_gt,
        test_volume,
        test_gt,
        device,
        config,
        "After",
        log_path,
    )
    del after_model
    torch.cuda.empty_cache()
    gc.collect()

    split_summary = {
        "train_ids": list(config["split"]["train_ids"]),
        "val_ids": list(config["split"]["val_ids"]),
        "train_slices": manifest["split"]["train_slices"],
        "val_slices": manifest["split"]["val_slices"],
        "test_slices": manifest["split"]["test_slices"],
        "test_volume_is_independent": True,
        "parts": config["split"]["parts"],
    }
    metrics_path = output_dir / "reproduction_metrics.json"
    metrics = {
        "schema_version": "1.0",
        "experiment": "MitoNet_v1 pretrained vs fine-tuned on public Lucchi++",
        "dataset": {
            "name": config["dataset"]["name"],
            "source_root": str(lucchi_root),
            "paired_train_slices": int(config["dataset"]["expected_slices_per_volume"]),
            "paired_test_slices": int(config["dataset"]["expected_slices_per_volume"]),
            "image_shape_hw": list(config["dataset"]["image_shape_hw"]),
        },
        "split": split_summary,
        "model": {
            "name": config["model"]["name"],
            "md5": config["model"]["md5"],
        },
        "training": training_summary,
        "evaluation": {"before": before, "after": after},
        "improvement_after_minus_before_default": {
            "dice": after["default"]["dice"] - before["default"]["dice"],
            "iou": after["default"]["iou"] - before["default"]["iou"],
            "tp": after["default"]["tp"] - before["default"]["tp"],
            "fp": after["default"]["fp"] - before["default"]["fp"],
            "fn": after["default"]["fn"] - before["default"]["fn"],
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "device_name": torch.cuda.get_device_name(0),
        },
        "protocol": {
            "preprocessing": "uint8 TIFF slice -> float32 / 255.0 -> [1,1,H,W]",
            "semantic_extraction": "raw sem_logits; sigmoid applied exactly once",
            "probability_dtype": "float32 in memory; no float16 metric intermediate",
            "aggregation": "micro/volume-level over the complete volume",
            "threshold_rule": "probability >= threshold",
            "threshold_selection": (
                "validation " + ", ".join(config["split"]["val_ids"])
                + " only; independent test volume never used"
            ),
        },
        "artifacts": {
            "reproduction_metrics": str(metrics_path),
            "data_manifest": str(output_dir / "data" / "data_manifest.json"),
            "training_summary": str(output_dir / "training" / "training_summary.json"),
            "training_log": str(output_dir / "logs" / "training.log"),
        },
    }
    write_json(metrics_path, metrics)
    print_summary(metrics, log_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
