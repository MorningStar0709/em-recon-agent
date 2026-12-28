"""MitoNet Fine-tune Wrapper — 基于 empanada-dl 的线粒体模型微调。

用法:
    conda run -n myenv python _mitonet_finetune_wrapper.py \
        --data <images_dir> --gt <mito_dir> --epochs 100 \
        --pretrained <MitoNet_v1.pth> --output <dir>

防御措施:
    - GPU 强制（无 CPU 降级）
    - 断点续传（--resume）
    - ETA 动态估算
    - CUDA OOM 捕获 + 显存清理
    - 文件名配对（非排序 zip）
    - 路径存在性预检
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def log(msg: str) -> None:
    """带时间戳的日志输出。"""
    ts = time.strftime("%H:%M:%S")
    print(f"{ts} [MitoNet-FT] {msg}", flush=True)


def check_gpu_available(min_free_mb: int = 2000) -> tuple[bool, str]:
    """前置 GPU 显存检查（nvidia-smi + torch.cuda）。"""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split("\n")[0].split(",")
            free_mb = int(parts[0].strip())
            total_mb = int(parts[1].strip())
            if free_mb < min_free_mb:
                return False, f"GPU free={free_mb}MB < required={min_free_mb}MB"
            return True, f"GPU ready: free={free_mb}MB / total={total_mb}MB"
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass

    # fallback: torch check
    import torch

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        free_mb = free // (1024 * 1024)
        if free_mb < min_free_mb:
            return False, f"GPU free={free_mb}MB < required={min_free_mb}MB"
        return True, f"GPU ready (torch): free={free_mb}MB"

    return False, "No CUDA device available"


def pair_data_files(data_dir: Path, gt_dir: Path) -> list[tuple[Path, Path]]:
    """按文件名 stem 配对 Image 和 GT（非排序 zip）。"""
    gt_map: dict[str, Path] = {}
    for f in gt_dir.iterdir():
        if f.suffix.lower() in (".tif", ".tiff"):
            gt_map[f.stem] = f

    pairs: list[tuple[Path, Path]] = []
    for f in sorted(data_dir.iterdir()):
        if f.suffix.lower() not in (".tif", ".tiff"):
            continue
        if f.stem in gt_map:
            pairs.append((f, gt_map[f.stem]))

    return pairs


def parse_volume_ids(value: str) -> set[str]:
    """Parse a comma-separated list of volume IDs."""
    return {item.strip() for item in value.split(",") if item.strip()}


def split_volume_pairs(
    pairs: list[tuple[Path, Path]],
    *,
    train_ids: str = "",
    val_ids: str = "",
    val_ratio: float = 0.25,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Split paired volumes while preserving the wrapper's legacy defaults.

    Explicit validation IDs take precedence. Without them, explicit training
    IDs keep the historical behavior of treating every other pair as
    validation. With neither option, the final ``int(len(pairs) * val_ratio)``
    pairs (at least one) are used for validation.
    """
    available_ids = {image.stem for image, _gt in pairs}
    requested_train = parse_volume_ids(train_ids) if train_ids else set()
    requested_val = parse_volume_ids(val_ids) if val_ids else set()
    for option, requested in (("--train-ids", requested_train), ("--val-ids", requested_val)):
        unknown = requested - available_ids
        if unknown and requested & available_ids:
            raise ValueError(
                f"{option} contains unknown volume ID(s): " + ", ".join(sorted(unknown))
            )

    if val_ids:
        val_set = parse_volume_ids(val_ids)
        if not val_set:
            raise ValueError("--val-ids must contain at least one volume ID")
        val_pairs = [(img, gt) for img, gt in pairs if img.stem in val_set]
        if not val_pairs:
            raise ValueError(f"--val-ids '{val_ids}' matched no volumes")

        if train_ids:
            train_set = parse_volume_ids(train_ids)
            if not train_set:
                raise ValueError("--train-ids must contain at least one volume ID")
            overlap = train_set & val_set
            if overlap:
                raise ValueError(
                    "--train-ids and --val-ids overlap: " + ", ".join(sorted(overlap))
                )
            train_pairs = [(img, gt) for img, gt in pairs if img.stem in train_set]
            if not train_pairs:
                raise ValueError(f"--train-ids '{train_ids}' matched no volumes")
        else:
            train_pairs = [(img, gt) for img, gt in pairs if img.stem not in val_set]
            if not train_pairs:
                raise ValueError("No training volumes remain after selecting --val-ids")
        return train_pairs, val_pairs

    if train_ids:
        train_set = parse_volume_ids(train_ids)
        if not train_set:
            raise ValueError("--train-ids must contain at least one volume ID")
        train_pairs = [(img, gt) for img, gt in pairs if img.stem in train_set]
        val_pairs = [(img, gt) for img, gt in pairs if img.stem not in train_set]
        if not train_pairs:
            raise ValueError(f"--train-ids '{train_ids}' matched no volumes")
        return train_pairs, val_pairs

    n_val = max(1, int(len(pairs) * val_ratio))
    return pairs[:-n_val], pairs[-n_val:]


def load_checkpoint(
    resume_path: Path, device: str
) -> tuple[Any, Any, int, float]:
    """加载断点续传 checkpoint。

    Note: weights_only=False 因为需要反序列化 optimizer state。
    仅加载本工具自身生成的 checkpoint，不接受外部不可信文件。
    """
    import torch

    ckpt = torch.load(str(resume_path), map_location=device, weights_only=False)  # noqa: S614
    return ckpt["model_state"], ckpt["optimizer_state"], ckpt["epoch"], ckpt["best_loss"]


def save_checkpoint(
    model: Any, optimizer: Any, epoch: int, best_loss: float, path: Path
) -> None:
    """保存训练 checkpoint（模型 + 优化器 + 状态）。"""
    import torch

    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_loss": best_loss,
        },
        str(path),
    )


def main() -> int:  # noqa: C901
    """MitoNet 微调主入口。"""
    parser = argparse.ArgumentParser(
        description="MitoNet fine-tuning (TorchScript model, GPU required)"
    )
    parser.add_argument("--data", required=True, help="Training images directory")
    parser.add_argument("--gt", required=True, help="Ground truth labels directory")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--output", default="", help="Output directory")
    parser.add_argument("--pretrained", default="", help="Pretrained TorchScript model (.pth)")
    parser.add_argument("--resume", default="", help="Resume from checkpoint (.pt)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.25,
        help=(
            "When neither --train-ids nor --val-ids is set, use the final "
            "max(1, int(number_of_pairs * val_ratio)) pairs for validation."
        ),
    )
    parser.add_argument(
        "--train-ids",
        default="",
        help=(
            "Comma-separated volume IDs for training (for example, 'vol_a,vol_b'). "
            "WARNING: when --val-ids is omitted, val defaults to all non-train pairs in "
            "--data; keep held-out test volumes in a separate directory."
        ),
    )
    parser.add_argument(
        "--val-ids",
        default="",
        help=(
            "Comma-separated volume IDs for validation. If --train-ids is also set, "
            "the two ID sets must be disjoint; otherwise all remaining pairs are used "
            "for training."
        ),
    )
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as f_nn
    from torch.optim import Adam

    # === 1. 路径预检 ===
    data_dir = Path(args.data)
    gt_dir = Path(args.gt)
    if not data_dir.is_dir():
        log(f"ERROR: Data directory not found: {data_dir}")
        return 1
    if not gt_dir.is_dir():
        log(f"ERROR: GT directory not found: {gt_dir}")
        return 1

    if args.pretrained and not Path(args.pretrained).is_file():
        log(f"ERROR: Pretrained model not found: {args.pretrained}")
        return 1

    if args.resume and not Path(args.resume).is_file():
        log(f"ERROR: Resume checkpoint not found: {args.resume}")
        return 1

    # === 2. GPU 强制检查 ===
    gpu_ok, gpu_msg = check_gpu_available()
    if not gpu_ok:
        log(f"ERROR: {gpu_msg}. Fine-tuning requires GPU (no CPU fallback).")
        return 1
    log(gpu_msg)

    device = "cuda"

    # === 3. 数据配对（按文件名 stem 匹配） ===
    pairs = pair_data_files(data_dir, gt_dir)
    if not pairs:
        log(f"ERROR: No paired Image-GT files found (data={data_dir}, gt={gt_dir})")
        return 1

    # Train/Val 分离
    try:
        train_pairs, val_pairs = split_volume_pairs(
            pairs,
            train_ids=args.train_ids,
            val_ids=args.val_ids,
            val_ratio=args.val_ratio,
        )
    except ValueError as exc:
        log(f"ERROR: {exc}")
        return 1
    if args.train_ids and not args.val_ids:
        log(
            "WARNING: val defaults to all non-train pairs in --data; "
            "keep held-out test volumes in a separate directory."
        )
    if not val_pairs:
        log("WARNING: No validation volumes (all assigned to train)")
    log(f"Data paired: {len(pairs)} volumes (train={len(train_pairs)}, val={len(val_pairs)})")
    for img_f, gt_f in pairs:
        log(f"  {img_f.stem}: {img_f.name} <-> {gt_f.name}")

    # === 4. 加载模型 (TorchScript) ===
    if args.pretrained:
        log(f"Loading TorchScript model: {args.pretrained}")
        model = torch.jit.load(args.pretrained, map_location="cpu")
    else:
        log("ERROR: --pretrained is required for fine-tuning")
        return 1

    model.train().to(device)
    log(f"Device: {device}, Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # === 5. 优化器 + 断点续传 ===
    optimizer = Adam(model.parameters(), lr=args.lr)
    start_epoch = 0
    best_loss = float("inf")

    if args.resume:
        log(f"Resuming from checkpoint: {args.resume}")
        model_state, opt_state, start_epoch, best_loss = load_checkpoint(
            Path(args.resume), device
        )
        model.load_state_dict(model_state)
        optimizer.load_state_dict(opt_state)
        log(f"Resumed at epoch {start_epoch}, best_loss={best_loss:.4f}")

    # === 6. 输出目录 ===
    output_dir = Path(args.output) if args.output else data_dir.parent / "mitonet_finetune"
    output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output: {output_dir}")

    # === 7. 训练循环 ===
    epoch_times: list[float] = []
    total_epochs = args.epochs

    try:
        for epoch in range(start_epoch, total_epochs):
            t_start = time.time()
            epoch_loss = 0.0
            n_samples = 0

            # --- Training ---
            model.train()
            for img_file, gt_file in train_pairs:
                volume = tifffile_imread(img_file)
                labels = tifffile_imread(gt_file)
                depth = volume.shape[0]
                # 每体积随机采样 4 层
                indices = np.random.choice(depth, min(depth, 4), replace=False)

                for z in indices:
                    slc = volume[z].astype(np.float32) / 255.0
                    lab = (labels[z] > 0).astype(np.float32)

                    slc_t = torch.from_numpy(slc).unsqueeze(0).unsqueeze(0).to(device)
                    lab_t = torch.from_numpy(lab).unsqueeze(0).unsqueeze(0).to(device)

                    optimizer.zero_grad()
                    out = model(slc_t)
                    sem_out = _extract_semantic(out)

                    # 维度 + 尺寸对齐
                    if sem_out.dim() != lab_t.dim():
                        # 维度不匹配时强制 reshape
                        sem_out = sem_out.reshape(lab_t.shape)
                    elif sem_out.shape[-2:] != lab_t.shape[-2:]:
                        lab_t = f_nn.interpolate(
                            lab_t, size=sem_out.shape[-2:], mode="nearest"
                        )

                    loss = f_nn.binary_cross_entropy_with_logits(sem_out, lab_t)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    n_samples += 1

                    # 及时释放切片张量
                    del slc_t, lab_t, out, sem_out, loss

                del volume, labels

            # --- Validation ---
            val_loss = 0.0
            val_n = 0
            model.eval()
            with torch.no_grad():
                for img_file, gt_file in val_pairs:
                    volume = tifffile_imread(img_file)
                    labels = tifffile_imread(gt_file)
                    depth = volume.shape[0]
                    indices = np.random.choice(depth, min(depth, 2), replace=False)

                    for z in indices:
                        slc = volume[z].astype(np.float32) / 255.0
                        lab = (labels[z] > 0).astype(np.float32)

                        slc_t = torch.from_numpy(slc).unsqueeze(0).unsqueeze(0).to(device)
                        lab_t = torch.from_numpy(lab).unsqueeze(0).unsqueeze(0).to(device)

                        out = model(slc_t)
                        sem_out = _extract_semantic(out)
                        if sem_out.dim() != lab_t.dim():
                            sem_out = sem_out.reshape(lab_t.shape)
                        elif sem_out.shape[-2:] != lab_t.shape[-2:]:
                            lab_t = f_nn.interpolate(
                                lab_t, size=sem_out.shape[-2:], mode="nearest"
                            )
                        v_loss = f_nn.binary_cross_entropy_with_logits(sem_out, lab_t)
                        val_loss += v_loss.item()
                        val_n += 1

                    del volume, labels

            # --- Epoch 统计 ---
            train_avg = epoch_loss / max(n_samples, 1)
            val_avg = val_loss / max(val_n, 1)
            elapsed = time.time() - t_start
            epoch_times.append(elapsed)

            # ETA 估算（滚动平均）
            recent = epoch_times[-5:]
            avg_epoch_time = sum(recent) / len(recent)
            remaining = (total_epochs - epoch - 1) * avg_epoch_time
            eta_str = f"{remaining / 60:.1f}m" if remaining < 3600 else f"{remaining / 3600:.1f}h"

            log(
                f"Epoch {epoch + 1}/{total_epochs} | "
                f"train_loss={train_avg:.4f} | val_loss={val_avg:.4f} | "
                f"time={elapsed:.1f}s | [ETA] ~{eta_str}"
            )

            # --- 保存最佳模型（无 val 时用 train_loss 作为判据） ---
            selection_metric = val_avg if val_pairs else train_avg
            if selection_metric < best_loss:
                best_loss = selection_metric
                best_path = output_dir / "best_model.pth"
                torch.save(model.state_dict(), str(best_path))
                log(f"  New best (loss={selection_metric:.4f}) -> {best_path.name}")

            # --- 定期 checkpoint（断点续传） ---
            if (epoch + 1) % args.save_every == 0:
                ckpt_path = output_dir / f"checkpoint_epoch{epoch + 1}.pt"
                save_checkpoint(model, optimizer, epoch + 1, best_loss, ckpt_path)
                log(f"  Checkpoint saved: {ckpt_path.name}")

            # --- CUDA 显存清理 ---
            torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError:
        log("FATAL: CUDA Out of Memory! Reducing batch or patch size may help.")
        torch.cuda.empty_cache()
        return 2

    except KeyboardInterrupt:
        log("Interrupted! Saving emergency checkpoint...")
        save_checkpoint(model, optimizer, epoch, best_loss, output_dir / "interrupted.pt")
        return 130

    finally:
        # GPU 资源释放
        del model, optimizer
        torch.cuda.empty_cache()
        log("GPU memory released (finally block)")

    # === 8. 训练完成 ===
    log(f"Training complete. Best val_loss: {best_loss:.4f}")
    log(f"Best model: {output_dir / 'best_model.pth'}")

    # 写入训练摘要
    summary = {
        "epochs_completed": total_epochs,
        "best_val_loss": best_loss,
        "train_volumes": len(train_pairs),
        "val_volumes": len(val_pairs),
        "total_time_seconds": sum(epoch_times),
        "avg_epoch_seconds": sum(epoch_times) / max(len(epoch_times), 1),
    }
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    log(f"Summary: {summary_path}")

    return 0


def _extract_semantic(output: Any) -> Any:
    """从模型输出中提取语义分支。

    MitoNet_v1 TorchScript 输出格式:
        {'sem_logits': [B,1,H,W], 'ctr_hmp': [B,1,H,W], 'offsets': [B,2,H,W]}
    """
    import torch

    if isinstance(output, dict):
        # 按优先级尝试已知键名
        for key in ("sem_logits", "sem", "semantic", "semantic_logits"):
            if key in output:
                return output[key]
        # fallback: 取第一个 4D tensor
        for v in output.values():
            if isinstance(v, torch.Tensor) and v.dim() == 4:
                return v
        return list(output.values())[0]
    if isinstance(output, (tuple, list)):
        return output[0]
    if isinstance(output, torch.Tensor):
        return output
    return output


def tifffile_imread(path: Path) -> Any:
    """安全的 TIFF 读取（带错误提示）。"""
    import tifffile

    try:
        return tifffile.imread(str(path))
    except Exception as e:
        log(f"ERROR: Failed to read {path}: {e}")
        raise


if __name__ == "__main__":
    sys.exit(main())
