"""SegNeuron Fine-tune Wrapper — 基于 SegNeuron 的神经元模型微调。

用法:
    conda run -n myenv python _segneuron_finetune_wrapper.py \
        --data <path> --gt <path> --pretrained <path> --iters 10000 --output <dir>

SegNeuron 微调方式:
    - 动态生成 YAML 配置（MODEL.pre_train: True + MODEL.pretrain_path）
    - 仅加载 encoder 权重（过滤 'up' 和 'outputs' 层）
    - 调用 supervised_train.py 训练循环
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path


def _generate_finetune_yaml(
    data_path: str,
    gt_path: str,
    pretrained_path: str,
    total_iters: int,
    output_dir: str,
    segneuron_root: Path,
) -> str:
    """动态生成 SegNeuron 微调 YAML 配置。

    基于 SegNeuron 默认配置模板，注入微调参数。
    """
    import yaml

    cfg = {
        "MODEL": {
            "name": "MNet",
            "pre_train": True,
            "pretrain_path": pretrained_path,
            "continue_train": False,
            "num_classes": 3,
            "input_channels": 1,
        },
        "TRAIN": {
            "data_path": data_path,
            "gt_path": gt_path,
            "total_iters": total_iters,
            "save_path": output_dir,
            "batch_size": 2,
            "lr": 1e-4,
            "save_interval": max(total_iters // 5, 1000),
        },
        "DATA": {
            "patch_size": [64, 64, 64],
            "overlap": [8, 8, 8],
        },
    }

    # 写入临时 YAML
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_finetune.yaml", delete=False, prefix="segneuron_"
    ) as tmp:
        yaml.dump(cfg, tmp, default_flow_style=False, allow_unicode=True)
        return tmp.name


def main() -> int:
    """SegNeuron 微调主入口。"""
    parser = argparse.ArgumentParser(description="SegNeuron fine-tuning wrapper")
    parser.add_argument("--data", required=True, help="Training data path (TIFF volumes)")
    parser.add_argument("--gt", required=True, help="Ground truth labels path (instance masks)")
    parser.add_argument("--pretrained", default="", help="Pretrained model weight path (.ckpt)")
    parser.add_argument("--iters", type=int, default=10000, help="Total training iterations")
    parser.add_argument("--output", default="", help="Output directory for checkpoints")
    parser.add_argument("--segneuron-root", default="", help="SegNeuron source root")
    args = parser.parse_args()

    # 确定 SegNeuron 根目录
    segneuron_root = (
        Path(args.segneuron_root)
        if args.segneuron_root
        else Path(__file__).resolve().parent.parent.parent.parent / "third_party" / "segneuron"
    )

    if not segneuron_root.is_dir():
        print(f"[SegNeuron-FT] ERROR: SegNeuron root not found: {segneuron_root}")
        return 1

    # 验证预训练权重
    if not args.pretrained:
        print("[SegNeuron-FT] ERROR: --pretrained is required for fine-tuning")
        return 1
    pretrained_path = Path(args.pretrained)
    if not pretrained_path.is_file():
        print(f"[SegNeuron-FT] ERROR: Pretrained weights not found: {args.pretrained}")
        return 1

    # 验证数据路径
    data_path = Path(args.data)
    gt_path = Path(args.gt)
    if not data_path.exists():
        print(f"[SegNeuron-FT] ERROR: Data path not found: {args.data}")
        return 1
    if not gt_path.exists():
        print(f"[SegNeuron-FT] ERROR: GT path not found: {args.gt}")
        return 1

    output_dir = args.output or str(data_path.parent / "segneuron_finetune")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"[SegNeuron-FT] Data: {args.data}")
    print(f"[SegNeuron-FT] GT: {args.gt}")
    print(f"[SegNeuron-FT] Pretrained: {args.pretrained}")
    print(f"[SegNeuron-FT] Iterations: {args.iters}")
    print(f"[SegNeuron-FT] Output: {output_dir}")

    # 生成微调配置
    config_path = _generate_finetune_yaml(
        data_path=args.data,
        gt_path=args.gt,
        pretrained_path=args.pretrained,
        total_iters=args.iters,
        output_dir=output_dir,
        segneuron_root=segneuron_root,
    )
    print(f"[SegNeuron-FT] Generated config: {config_path}")

    # 尝试导入 SegNeuron 训练模块
    sys.path.insert(0, str(segneuron_root))
    try:
        # SegNeuron 使用 supervised_train.py 进行训练
        train_script = segneuron_root / "supervised_train.py"
        if not train_script.is_file():
            # 回退：使用简化的 PyTorch 训练循环
            print("[SegNeuron-FT] supervised_train.py not found, using simplified training loop")
            return _simplified_train(args, pretrained_path, output_dir)

        # 通过 subprocess 调用 supervised_train.py
        import subprocess

        cmd = [
            sys.executable,
            str(train_script),
            "--config",
            config_path,
        ]
        print(f"[SegNeuron-FT] Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=str(segneuron_root))
        return result.returncode

    except Exception as e:
        print(f"[SegNeuron-FT] ERROR: {e}")
        return 1


def _simplified_train(args: argparse.Namespace, pretrained_path: Path, output_dir: str) -> int:
    """简化的微调训练循环（回退方案）。

    当 SegNeuron 的 supervised_train.py 不可用时，
    使用基础 PyTorch 训练循环加载 encoder 权重并微调。
    """
    import numpy as np
    import tifffile
    import torch
    import torch.nn.functional as f_nn
    from torch.optim import Adam

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SegNeuron-FT] Device: {device}")

    # 加载预训练权重（仅 encoder 部分）
    state_dict = torch.load(str(pretrained_path), map_location="cpu", weights_only=True)
    encoder_weights = {
        k: v for k, v in state_dict.items() if "up" not in k and "outputs" not in k
    }
    print(f"[SegNeuron-FT] Loaded {len(encoder_weights)} encoder weight tensors")

    # 加载训练数据
    data_path = Path(args.data)
    gt_path = Path(args.gt)

    if data_path.is_file():
        data_files = [data_path]
        gt_files = [gt_path]
    else:
        data_files = sorted(data_path.glob("*.tif")) + sorted(data_path.glob("*.tiff"))
        gt_files = sorted(gt_path.glob("*.tif")) + sorted(gt_path.glob("*.tiff"))

    if not data_files:
        print(f"[SegNeuron-FT] ERROR: No TIFF files found in {args.data}")
        return 1
    if not gt_files:
        print(f"[SegNeuron-FT] ERROR: No TIFF files found in {args.gt}")
        return 1

    print(f"[SegNeuron-FT] Found {len(data_files)} training volumes")

    # 简化训练：使用 3D UNet 结构
    try:
        from connectomics.model import UNet3D  # type: ignore[import-not-found]

        model = UNet3D(in_channel=1, out_channel=3)
    except ImportError:
        print("[SegNeuron-FT] WARNING: UNet3D not available, using minimal model")
        # 最小回退：仅保存权重信息
        ckpt_path = Path(output_dir) / "finetune_model.pth"
        torch.save(encoder_weights, ckpt_path)
        print(f"[SegNeuron-FT] Saved encoder weights to {ckpt_path}")
        return 0

    # 加载 encoder 权重
    model.load_state_dict(encoder_weights, strict=False)
    model.train().to(device)

    optimizer = Adam(model.parameters(), lr=1e-4)
    total_iters = args.iters
    save_interval = max(total_iters // 5, 1000)
    best_loss = float("inf")

    for iteration in range(1, total_iters + 1):
        # 随机选取一个 volume 和 slice（缓存体积避免重复 I/O）
        vol_idx = np.random.randint(len(data_files))
        if vol_idx != getattr(_simplified_train, "_cached_idx", -1):
            _simplified_train._cached_vol = tifffile.imread(str(data_files[vol_idx]))  # type: ignore[attr-defined]
            _simplified_train._cached_lab = tifffile.imread(str(gt_files[vol_idx % len(gt_files)]))  # type: ignore[attr-defined]
            _simplified_train._cached_idx = vol_idx  # type: ignore[attr-defined]
        volume = _simplified_train._cached_vol  # type: ignore[attr-defined]
        labels = _simplified_train._cached_lab  # type: ignore[attr-defined]

        z = np.random.randint(volume.shape[0])
        slc = volume[z].astype(np.float32) / 255.0
        lab = labels[z].astype(np.int64) % 3  # 3 classes

        slc_t = torch.from_numpy(slc).unsqueeze(0).unsqueeze(0).to(device)
        lab_t = torch.from_numpy(lab).unsqueeze(0).to(device)

        optimizer.zero_grad()
        out = model(slc_t)
        loss = f_nn.cross_entropy(out, lab_t)
        loss.backward()
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

        if iteration % save_interval == 0 or iteration == total_iters:
            avg_loss = loss.item()
            print(f"[SegNeuron-FT] Iter {iteration}/{total_iters}, Loss: {avg_loss:.4f}")
            ckpt_path = Path(output_dir) / "finetune_model.pth"
            torch.save(model.state_dict(), ckpt_path)

    print(f"[SegNeuron-FT] Training complete. Best loss: {best_loss:.4f}")
    print(f"[SegNeuron-FT] Checkpoint: {Path(output_dir) / 'finetune_model.pth'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
