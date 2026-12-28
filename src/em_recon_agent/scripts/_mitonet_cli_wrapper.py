"""MitoNet CLI Wrapper — 基于 empanada-dl 的线粒体分割（批量推理）。

用法:
    conda run -n myenv python _mitonet_cli_wrapper.py \
        --input <path_or_dir> --output <output_dir> \
        --model models/MitoNet_v1.pth \
        --seg-thr 0.5 --min-size 200

支持:
    - 单文件输入: --input volume.tif
    - 目录批量输入: --input ./Images/ (串行处理所有 .tif)
    - 输出: HDF5 概率图 (兼容 count_mitochondria)
    - 汇总: summary.json (每体块计数)

empanada API:
    - MitoNet_v1.pth 是 TorchScript 格式 (torch.jit.load)
    - 推理引擎: empanada.inference.engines.PanopticDeepLabEngine3d
    - 注意: PanopticDeepLab 使用 2D ResNet encoder, 需逐层推理
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MitoNet] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def check_gpu_available(min_free_mb: int = 2000) -> tuple[bool, str]:
    """检查 GPU 是否可用且有足够显存。

    Args:
        min_free_mb: 最低空闲显存要求 (MB)。

    Returns:
        (available, message)
    """
    import subprocess as _sp

    try:
        import torch

        if not torch.cuda.is_available():
            return False, "CUDA not available (no GPU or driver issue)"
    except ImportError:
        return False, "PyTorch not installed"

    # 通过 nvidia-smi 检查显存占用
    try:
        result = _sp.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            line = result.stdout.strip().split("\n")[0]
            parts = [int(x.strip()) for x in line.split(",")]
            free_mb, used_mb, total_mb = parts[0], parts[1], parts[2]
            if free_mb < min_free_mb:
                return False, (
                    f"GPU busy: free={free_mb}MB, used={used_mb}MB, "
                    f"total={total_mb}MB (need >={min_free_mb}MB free)"
                )
            return True, f"GPU ready: free={free_mb}MB / total={total_mb}MB"
    except (_sp.TimeoutExpired, FileNotFoundError, ValueError):
        pass

    # nvidia-smi 不可用时仅依赖 torch.cuda.is_available()
    return True, "GPU available (nvidia-smi not reachable, skip memory check)"


def infer_volume(
    model: Any,
    engine: Any,
    volume_path: Path,
    output_dir: Path,
    seg_thr: float,
    device: str,
    timeout_per_volume: int = 600,
) -> dict:
    """对单个 TIFF 体块执行推理，输出 HDF5 概率图。

    Args:
        timeout_per_volume: 单体积超时秒数（防止损坏文件挂起）。
    """
    import h5py
    import numpy as np
    import tifffile
    import torch

    t0 = time.time()
    volume = tifffile.imread(str(volume_path))
    logger.info("  Input: %s, shape=%s, dtype=%s", volume_path.name, volume.shape, volume.dtype)

    depth = volume.shape[0]
    sem_probs = []

    for z in range(depth):
        # 单体积超时保护
        if time.time() - t0 > timeout_per_volume:
            raise TimeoutError(
                f"Volume '{volume_path.name}' exceeded {timeout_per_volume}s "
                f"(processed {z}/{depth} slices)"
            )

        slc = volume[z].astype(np.float32) / 255.0
        slc_tensor = torch.from_numpy(slc).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            result = engine.infer(slc_tensor)

        prob = result["sem"].squeeze(0).cpu().numpy()
        sem_probs.append(prob[0])

        # 每 10 层清理一次中间张量引用
        if z % 10 == 9:
            del slc_tensor, result
            torch.cuda.empty_cache()

    sem_vol = np.stack(sem_probs, axis=0).astype(np.float32)

    # 输出 HDF5 概率图
    out_name = volume_path.stem + "_pred.h5"
    out_path = output_dir / out_name
    with h5py.File(str(out_path), "w") as f:
        f.create_dataset("prediction", data=sem_vol, compression="gzip")

    elapsed_vol = time.time() - t0
    logger.info("  Output: %s, shape=%s (%.1fs)", out_name, sem_vol.shape, elapsed_vol)
    return {
        "volume": volume_path.stem,
        "prediction_path": str(out_path),
        "shape": list(sem_vol.shape),
        "elapsed_seconds": round(elapsed_vol, 1),
    }


def _write_summary(
    output_dir: Path, args: Any, tiff_files: list[Path], skipped: int
) -> None:
    """写入全跳过时的 summary.json。"""
    results = [
        {
            "volume": f.stem,
            "prediction_path": str(output_dir / (f.stem + "_pred.h5")),
            "status": "skipped",
        }
        for f in tiff_files
    ]
    summary = {
        "model": args.model,
        "device": "cuda",
        "seg_thr": args.seg_thr,
        "min_size": args.min_size,
        "total_volumes": len(tiff_files),
        "skipped": skipped,
        "elapsed_seconds": 0,
        "results": results,
    }
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    logger.info("Summary written to: %s", summary_path)


def main() -> int:
    """MitoNet 批量推理主入口。"""
    parser = argparse.ArgumentParser(description="MitoNet segmentation via empanada (batch)")
    parser.add_argument("--input", required=True, help="Input TIFF file or directory")
    parser.add_argument("--output", required=True, help="Output directory for HDF5 predictions")
    parser.add_argument("--model", default="", help="MitoNet model weight path (.pth, TorchScript)")
    parser.add_argument(
        "--checkpoint", default="",
        help="Fine-tuned state_dict checkpoint (.pth). Requires --model as base architecture.",
    )
    parser.add_argument("--seg-thr", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--min-size", type=int, default=200, help="Min object size (voxels)")
    args = parser.parse_args()

    # 1. 收集输入文件
    input_path = Path(args.input)
    if input_path.is_file():
        tiff_files = [input_path]
    elif input_path.is_dir():
        tiff_files = sorted(
            list(input_path.glob("*.tif")) + list(input_path.glob("*.tiff")),
            key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem),
        )
    else:
        logger.error("Input path not found: %s", input_path)
        return 1

    if not tiff_files:
        logger.error("No TIFF files found in: %s", input_path)
        return 1

    logger.info("Found %d volumes", len(tiff_files))

    # 2. 断点续传预检（在加载模型前，避免无谓 GPU 占用）
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        f for f in tiff_files
        if not (output_dir / (f.stem + "_pred.h5")).is_file()
    ]
    skipped_count = len(tiff_files) - len(pending)
    if skipped_count > 0:
        logger.info("Resume: %d already done, %d pending", skipped_count, len(pending))
    if not pending:
        logger.info("All volumes already processed. Nothing to do.")
        _write_summary(output_dir, args, tiff_files, skipped_count)
        return 0

    # 3. GPU 前置检查（强制 GPU，仅在有任务时检查）
    gpu_ok, gpu_msg = check_gpu_available(min_free_mb=2000)
    if not gpu_ok:
        logger.error("GPU check FAILED: %s", gpu_msg)
        logger.error("This task requires GPU. Wait for current GPU task to finish.")
        return 1
    logger.info("GPU check: %s", gpu_msg)

    # 4. 加载模型 (TorchScript + 可选 fine-tune checkpoint)
    if not args.model:
        logger.error("No model path specified. Use --model models/MitoNet_v1.pth")
        return 1

    model_path = Path(args.model)
    if not model_path.is_file():
        logger.error("Model file not found: %s", model_path)
        return 1

    import torch

    logger.info("Loading TorchScript model: %s", model_path)
    model = torch.jit.load(str(model_path), map_location="cpu")

    # 加载微调 checkpoint（state_dict 覆盖）
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_file():
            logger.error("Checkpoint file not found: %s", ckpt_path)
            return 1
        logger.info("Loading fine-tuned checkpoint: %s", ckpt_path)
        state_dict = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        logger.info("Fine-tuned weights loaded successfully")

    device = "cuda"  # 强制 GPU，已通过前置检查
    model.eval().to(device)
    logger.info("Device: %s", device)

    # 5. 创建推理引擎
    from empanada.inference.engines import PanopticDeepLabEngine3d  # type: ignore[import-not-found]

    engine = PanopticDeepLabEngine3d(
        model,
        thing_list=[1],
        confidence_thr=args.seg_thr,
    )

    # 6. 串行推理（try/finally 保障 GPU 释放）
    results: list[dict] = []
    # 先记录已跳过的体块
    for f in tiff_files:
        if (output_dir / (f.stem + "_pred.h5")).is_file():
            results.append({
                "volume": f.stem,
                "prediction_path": str(output_dir / (f.stem + "_pred.h5")),
                "status": "skipped",
            })

    t_start = time.time()

    try:
        for i, tif_file in enumerate(pending, 1):
            logger.info(
                "[%d/%d] Processing %s ...", i, len(pending), tif_file.name
            )
            try:
                info = infer_volume(
                    model, engine, tif_file, output_dir, args.seg_thr, device
                )
                results.append(info)
            except torch.cuda.OutOfMemoryError:
                logger.error("  OOM on %s — clearing cache, skipping", tif_file.name)
                torch.cuda.empty_cache()
                results.append({
                    "volume": tif_file.stem,
                    "error": "CUDA OOM",
                    "error_code": "OOM",
                })
            except TimeoutError as e:
                logger.error("  TIMEOUT: %s", e)
                torch.cuda.empty_cache()
                results.append({
                    "volume": tif_file.stem,
                    "error": str(e),
                    "error_code": "TIMEOUT",
                })
            except Exception as e:
                logger.error("  FAILED: %s", e)
                torch.cuda.empty_cache()
                results.append({"volume": tif_file.stem, "error": str(e)})

            # 体块间显存清理
            torch.cuda.empty_cache()
    finally:
        # 无论如何释放 GPU 显存
        del model, engine
        torch.cuda.empty_cache()
        logger.info("GPU memory released (finally block)")

    elapsed = time.time() - t_start
    logger.info("Batch complete: %d/%d volumes in %.1fs", len(results), len(tiff_files), elapsed)

    # 7. 写入 summary.json
    summary = {
        "model": str(model_path),
        "device": device,
        "seg_thr": args.seg_thr,
        "min_size": args.min_size,
        "total_volumes": len(tiff_files),
        "elapsed_seconds": round(elapsed, 1),
        "results": results,
    }
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    logger.info("Summary written to: %s", summary_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
