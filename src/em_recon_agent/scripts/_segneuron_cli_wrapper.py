"""SegNeuron CLI Wrapper — EM 神经元实例分割（Affinity 推理）。

用法:
    conda run -n myenv python _segneuron_cli_wrapper.py \\
        --input <tiff_path> --output <path> \\
        --model <SegNeuronModel.ckpt>

源码位置: third_party/segneuron/Train_and_Inference/
模型架构: MNet(1, kn=(32,64,96,128,256), FMU='sub') — 纯 PyTorch
输出: 3 通道 Affinity Maps (TIFF, float32)

后处理（FRMC 实例分割）需额外安装 python-elf，暂不在本 wrapper 中集成。
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


def _get_segneuron_root() -> Path:
    """定位 SegNeuron 源码目录（third_party/segneuron/）。"""
    # wrapper 在 src/em_recon_agent/scripts/ → 项目根在 4 层 parent
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    return project_root / "third_party" / "segneuron"


def _load_model(model_path: str, device: str = "cuda") -> Any:
    """加载 SegNeuron MNet 模型。"""
    import torch

    segneuron_root = _get_segneuron_root()
    sys.path.insert(0, str(segneuron_root / "Train_and_Inference"))

    from model.Mnet import MNet  # type: ignore[import-not-found]

    # 与 inference.py 一致的参数
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["model_weights"]

    # 去除 DataParallel 的 'module.' 前缀
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "") if "module" in k else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model = model.to(device)
    model.eval()
    print(f"[SegNeuron] Model loaded from {model_path}")
    return model


def _sliding_window_inference(
    volume: np.ndarray,
    model: Any,
    crop_size: list[int] | None = None,
    stride: list[int] | None = None,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """滑动窗口推理，返回 affinity maps 和 boundary maps。"""
    import torch
    from tqdm import tqdm  # type: ignore[import-untyped]

    if crop_size is None:
        crop_size = [20, 128, 128]
    if stride is None:
        stride = [10, 64, 64]

    data_shape = list(volume.shape)  # (D, H, W)

    # 计算 padding 和窗口数量
    num_z = (data_shape[0] - crop_size[0]) // stride[0] + 2
    num_y = (data_shape[1] - crop_size[1]) // stride[1] + 2
    num_x = (data_shape[2] - crop_size[2]) // stride[2] + 2

    pad_z = ((num_z - 1) * stride[0] + crop_size[0] - data_shape[0]) // 2
    pad_y = ((num_y - 1) * stride[1] + crop_size[1] - data_shape[1]) // 2
    pad_x = ((num_x - 1) * stride[2] + crop_size[2] - data_shape[2]) // 2

    # 反射 padding
    volume_padded = np.pad(
        volume,
        ((pad_z, pad_z), (pad_y, pad_y), (pad_x, pad_x)),
        mode="reflect",
    )
    padded_shape = list(volume_padded.shape)

    # 输出缓冲: 3 通道 affinity + 1 通道 boundary
    out_affs = np.zeros([3] + padded_shape, dtype=np.float32)
    out_bounds = np.zeros([1] + padded_shape, dtype=np.float32)
    weight_sum = np.zeros([1] + padded_shape, dtype=np.float32)

    # Gaussian 权重
    zz, yy, xx = np.meshgrid(
        np.linspace(-1, 1, crop_size[0], dtype=np.float32),
        np.linspace(-1, 1, crop_size[1], dtype=np.float32),
        np.linspace(-1, 1, crop_size[2], dtype=np.float32),
        indexing="ij",
    )
    dd = np.sqrt(zz * zz + yy * yy + xx * xx)
    weight = 1e-6 + np.exp(-(dd**2 / (2.0 * 0.2**2)))
    weight = weight[np.newaxis, ...]  # (1, cz, cy, cx)

    total_iters = num_z * num_y * num_x
    pbar = tqdm(total=total_iters, desc="[SegNeuron] Inference")

    for iz in range(num_z):
        for iy in range(num_y):
            for ix in range(num_x):
                from_z = iz * stride[0]
                from_y = iy * stride[1]
                from_x = ix * stride[2]

                # 边界处理
                end_z = min(from_z + crop_size[0], padded_shape[0])
                end_y = min(from_y + crop_size[1], padded_shape[1])
                end_x = min(from_x + crop_size[2], padded_shape[2])
                from_z = end_z - crop_size[0]
                from_y = end_y - crop_size[1]
                from_x = end_x - crop_size[2]

                # 裁剪并归一化
                patch = volume_padded[from_z:end_z, from_y:end_y, from_x:end_x]
                patch = patch.astype(np.float32) / 255.0
                patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred_affs, pred_bounds = model(patch_tensor)

                pred_affs_np = pred_affs.squeeze(0).cpu().numpy()  # (3, cz, cy, cx)
                pred_bounds_np = pred_bounds.squeeze(0).cpu().numpy()  # (1, cz, cy, cx)

                # 加权累积
                out_affs[:, from_z:end_z, from_y:end_y, from_x:end_x] += pred_affs_np * weight
                out_bounds[:, from_z:end_z, from_y:end_y, from_x:end_x] += pred_bounds_np * weight
                weight_sum[:, from_z:end_z, from_y:end_y, from_x:end_x] += weight

                pbar.update(1)

    pbar.close()

    # 归一化
    out_affs = out_affs / weight_sum
    out_bounds = out_bounds / weight_sum

    # 去除 padding
    if pad_z > 0:
        out_affs = out_affs[:, pad_z:-pad_z, :, :]
        out_bounds = out_bounds[:, pad_z:-pad_z, :, :]
    if pad_y > 0:
        out_affs = out_affs[:, :, pad_y:-pad_y, :]
        out_bounds = out_bounds[:, :, pad_y:-pad_y, :]
    if pad_x > 0:
        out_affs = out_affs[:, :, :, pad_x:-pad_x]
        out_bounds = out_bounds[:, :, :, pad_x:-pad_x]

    return out_affs, out_bounds


def main() -> int:
    """SegNeuron EM 神经元分割主入口。"""
    parser = argparse.ArgumentParser(description="SegNeuron EM neuron segmentation")
    parser.add_argument("--input", required=True, help="Input TIFF volume path")
    parser.add_argument("--output", required=True, help="Output affinity maps path (TIFF)")
    parser.add_argument("--model", required=True, help="SegNeuronModel.ckpt path")
    parser.add_argument(
        "--output-bounds",
        default="",
        help="Optional: output boundary maps path (TIFF)",
    )
    args = parser.parse_args()

    import imageio.v3 as iio  # type: ignore[import-not-found]
    import torch

    # 0. 检查文件
    if not Path(args.model).is_file():
        print(f"[SegNeuron] ERROR: Model weights not found: {args.model}")
        return 1
    if not Path(args.input).is_file():
        print(f"[SegNeuron] ERROR: Input file not found: {args.input}")
        return 1

    # 1. 读取 TIFF 体积
    volume = iio.imread(args.input)
    print(f"[SegNeuron] Input volume shape: {volume.shape}, dtype: {volume.dtype}")

    # 2. 加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = _load_model(args.model, device)
    except Exception as e:
        print(f"[SegNeuron] ERROR: Failed to load model: {e}")
        return 1

    # 3. 滑动窗口推理
    try:
        out_affs, out_bounds = _sliding_window_inference(volume, model, device=device)
    except Exception as e:
        print(f"[SegNeuron] ERROR: Inference failed: {e}")
        return 1

    # 4. 保存 affinity maps (3, D, H, W) → TIFF
    import tifffile

    output_path = args.output
    if not output_path.endswith((".tif", ".tiff")):
        _p = Path(output_path)
        if _p.is_dir() or not _p.suffix:
            output_path = str(_p / "affinity_maps.tif")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    tifffile.imwrite(output_path, out_affs.astype(np.float32))
    print(f"[SegNeuron] Affinity maps saved to {output_path}")
    print(f"[SegNeuron] Output shape: {out_affs.shape}")

    # 5. 可选：保存 boundary maps
    if args.output_bounds:
        bounds_path = args.output_bounds
        if not bounds_path.endswith((".tif", ".tiff")):
            _bp = Path(bounds_path)
            if _bp.is_dir() or not _bp.suffix:
                bounds_path = str(_bp / "boundary_maps.tif")
            Path(bounds_path).parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(bounds_path, out_bounds.astype(np.float32))
        print(f"[SegNeuron] Boundary maps saved to {bounds_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
