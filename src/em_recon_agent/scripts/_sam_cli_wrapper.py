"""SAM CLI Wrapper — 基于 micro-sam 的全自动分割。

用法:
    conda run -n myenv python _sam_cli_wrapper.py \
        --input <path> --output <path> \
        --model-type vit_b_em_organelles --ndim 3 --mode ais
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    """micro-sam 全自动分割主入口。"""
    parser = argparse.ArgumentParser(description="micro-sam automatic segmentation")
    parser.add_argument("--input", required=True, help="Input TIFF volume path")
    parser.add_argument("--output", required=True, help="Output mask path")
    parser.add_argument(
        "--model-type",
        default="vit_b_em_organelles",
        choices=["vit_b", "vit_b_em_organelles", "vit_l", "vit_h"],
        help="micro-sam model type (vit_b_em_organelles = EM organelles)",
    )
    parser.add_argument("--ndim", type=int, default=3, choices=[2, 3], help="2D or 3D segmentation")
    parser.add_argument(
        "--mode",
        default="ais",
        choices=["amg", "ais", "apg"],
        help="amg = Automatic Mask Generator, ais = Automatic Instance Segmentation, "
        "apg = Automatic Prompt Generation",
    )
    parser.add_argument("--points-per-side", type=int, default=32, help="Grid point density")
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88, help="IoU threshold")
    parser.add_argument(
        "--stability-score-thresh", type=float, default=0.95, help="Stability score threshold"
    )
    args = parser.parse_args()

    try:
        import numpy as np
        import tifffile
        from micro_sam.automatic_segmentation import (  # type: ignore[import-not-found]
            automatic_3d_segmentation,
            get_predictor_and_segmenter,
        )
    except ImportError as e:
        print(f"[micro-sam] ERROR: import failed: {e}")
        return 1

    # 1. 读取输入
    volume = tifffile.imread(args.input)
    print(f"[micro-sam] Input: shape={volume.shape}, dtype={volume.dtype}")

    # 2. 获取 predictor 和 segmentor
    predictor, segmentor = get_predictor_and_segmenter(
        model_type=args.model_type,
        segmentation_mode=args.mode,
    )
    print(f"[micro-sam] Model: {args.model_type}, mode: {args.mode}, ndim: {args.ndim}")

    # 3. 执行推理
    if args.ndim == 3:
        result = automatic_3d_segmentation(
            volume=volume,
            predictor=predictor,
            segmentor=segmentor,
            verbose=True,
        )
    else:
        # 2D 模式：逐层推理并堆叠结果
        from micro_sam.automatic_segmentation import automatic_2d_segmentation

        result = automatic_2d_segmentation(
            volume=volume,
            predictor=predictor,
            segmentor=segmentor,
            verbose=True,
        )
    print(f"[micro-sam] Output: shape={result.shape}, dtype={result.dtype}")

    # 4. 保存结果
    tifffile.imwrite(args.output, result.astype(np.uint16))
    print(f"[micro-sam] Segmentation saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
