# EM-ReconAgent

[English · 英文说明](README.md)

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25706686-blue.svg)](https://doi.org/10.5281/zenodo.25706686) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25706803-blue.svg)](https://doi.org/10.5281/zenodo.25706803)

EM-ReconAgent 是一个基于 LangGraph 的电子显微镜 (EM) 图像分割与分析编排框架。统一的工具适配器层与 CLI 封装可驱动异构分割后端，包括 nnU-Net、PyTorch Connectomics / MedNeXt、MitoNet、micro-SAM 和 SegNeuron。仓库还包含数据准备 Skills，以及位于 [`benchmark/`](benchmark/) 的公开数据集元数据脚手架。

## 架构

编译后的计算图遵循以下主路径：

```text
Parser → Router → Planner → DataPrep → EnvManager → Executor → Verifier
                                                                  |
                                                          retry / pass
                                                                  v
                                                             Evaluator
                                                                  |
                                                   auto / human review
                                                                  v
                                                             Presenter
                                                                  v
                                                           MemoryWriter → END
```

条件边还支持人工审核决策、通过训练器进行微调、训练告警，以及在未配置 LLM 时回退到基于规则的规划器。

| 路径 | 职责 |
|---|---|
| `src/em_recon_agent/graph.py` | LangGraph `StateGraph` 构建与条件路由 |
| `src/em_recon_agent/cli.py` | 命令行入口与结果展示 |
| `src/em_recon_agent/nodes/` | 解析、路由、规划、数据准备、执行、验证、评估、训练与审核节点 |
| `src/em_recon_agent/tools/` | `ToolAdapter` 接口、适配器工厂、转换器与后端适配器 |
| `src/em_recon_agent/tool_groups/` | 基于 YAML 的工具组注册表与候选筛选 |
| `src/em_recon_agent/memory/` | 基于 SQLite 的运行案例记忆，支持可选嵌入 |
| `src/em_recon_agent/scripts/` | 转换、评估、监控与后端 CLI 封装 |
| `configs/` | 公开数据集与后端配置示例 |
| `skills/` | 十个可组合的 EM 数据准备与重建 Skills |
| `benchmark/` | 公开数据集与任务注册表、schema 定义、CLI 与数据卡片 |

## 安装

需要 Python 3.11 或更高版本。在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

开发时可改用可编辑模式安装：

```bash
python -m pip install -e .
```

两种模式都会包含随包附带的配置文件和封装脚本。

`pyproject.toml` 是依赖声明的规范来源，`requirements.txt` 仅委托给它。仅当运行需要 GPU 的模型训练或推理时才需要 GPU 支持。请安装与你的平台和 CUDA 版本匹配的 PyTorch 构建。

外部分割后端均为可选，本仓库未内置 (vendored) 其上游源码。请按照各后端的上游说明，仅安装你计划使用的后端：

- nnUNet v2：https://github.com/MIC-DKFZ/nnUNet
- PyTorch Connectomics：https://github.com/PytorchConnectomics/pytorch_connectomics
- MedNeXt：https://github.com/MIC-DKFZ/MedNeXt
- MitoNet / empanada-dl：https://github.com/volume-em/empanada
- MitoNet_v1 权重：https://doi.org/10.5281/zenodo.6861565
- micro-SAM：https://github.com/computational-cell-analytics/micro-sam
- SegNeuron：https://github.com/yanchaoz/SegNeuron

许可证与上游参考信息见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

### LLM 配置

复制占位环境变量文件，并设置你自己的 OpenAI 兼容 API 凭据：

```bash
cp .env.example .env
```

编辑 `.env`，设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。框架还支持 `.env.example` 中记录的 `MIMO_*` 可选变量。`.env` 已被 Git 忽略，不得提交。未提供 API key 时，规划器会回退到确定性的基于规则的规划；基于 API 的规划未在免 key 冒烟测试中验证。

后端路径可通过 `PYTC_REPO_PATH`、`NNUNET_DATA_ROOT`、`SEGNEURON_PATH`、`SAM_PATH` 和 `MITONET_PATH` 配置。Conda 发现顺序为 `CONDA_PATH`、`CONDA_EXE`、`PATH` 上的 `conda`，随后是常见的用户级与 POSIX 安装位置。

## 免 key 快速开始

以下命令已在无 LLM API key、无 GPU 的条件下成功运行：

```bash
em-recon-agent --help
PYTHONPATH=benchmark/src python -m em_sciencebench --help
PYTHONPATH=benchmark/src python -m em_sciencebench datasets list
PYTHONPATH=benchmark/src python -m em_sciencebench datasets plan cremi --asset sample-a-cropped
PYTHONPATH=benchmark/src python -m em_sciencebench datasets plan lucchi-plus --asset official-archive
python src/em_recon_agent/scripts/_mitonet_finetune_wrapper.py --help
```

`datasets plan` 是只读的，会报告计划目标路径、预期大小、许可证状态和人工确认策略。它不会下载数据。

如需运行真实的 agent，请提供自然语言查询和数据路径：

```bash
em-recon-agent "Segment mitochondria" --data-path /path/to/volume --dry-run
```

此命令要求所选后端环境可用。它未包含在免 key 冒烟测试中，因为后端就绪状态取决于用户的本地安装。

## 公开数据流水线验证

Lucchi++ 最初由 Casser 等人提供，出处为 *Fast Mitochondria Detection for Connectomics*，MIDL 2020，PMLR 121:111–120 (https://proceedings.mlr.press/v121/casser20a.html)。原始项目站点 https://casser.io/connectomics/ 及其 ZIP URL 在 2026-12-28 不可达（HTTPS HEAD 请求超时且无 HTTP 响应）。当前可达的镜像是 PyTorch Connectomics 官方 Hugging Face 仓库：https://huggingface.co/pytc/tutorial/tree/main/mito_lucchi%2B%2B，直接归档位于 https://huggingface.co/pytc/tutorial/resolve/main/mito_lucchi%2B%2B/lucchi%2B%2B.zip?download=true。PyTC 还在其官方教程说明中记录了 `just download lucchi++` 这一获取途径。镜像归档是重新打包的副本，因此其实际大小与 SHA-256 均与原始 ZIP 不同；registry 保留原始 URL 和校验和作为溯源。

官方划分包含一个训练体数据和一个留作测试的体数据，形状均为 `(165, 768, 1024)`。以下结果是端到端流水线验证：数据转换、从头训练、推理，以及在留作测试的体数据上进行的独立体素级前景二值评估。Dice 与 IoU 均根据未后处理的原始预测和真值重新计算。

| 后端 | 配置 | Dice | IoU | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| nnU-Net v2.8.1 | `PlainConvUNet`、`3d_fullres`、`fold all`，5 个 epoch，从头训练 | 0.9172 | 0.8471 | 8,192,117 | 994,460 | 484,768 |
| PyTorch Connectomics MedNeXt-S | 10 个 epoch，从头训练，`external_weights_path: null` | 0.8842 | 0.7924 | 7,803,246 | 1,170,888 | 873,639 |

这些少 epoch 的运行验证了公开数据转换、训练和独立评测链路的正确性，并不构成对最先进 (state-of-the-art) 精度的声明。nnU-Net `fold all` 训练内验证 Dice 0.9463 并非独立测试指标，因此未列入表中。

### 预训练微调适配（MitoNet）

官方 165 层训练体数据沿 z 轴连续划分为三个训练子体数据（`part0`–`part2`，135 层）和一个验证子体数据（`part3`，30 层，通过 `--val-ids` 传入）。官方 165 层测试体数据保持独立。微调使用 Adam、`lr=1e-4`、100 个 epoch、随机种子 42、批大小为单张 2D 切片，并且在每个 epoch 中从每个训练子体数据随机采样四张切片。在固定阈值 0.5 下，假阴性像素减少了 71.6%；164/165 个测试切片的 Dice 更高，Dice 增量的 95% 配对切片置信区间 (CI) 为 `[0.142, 0.154]`。

| 模型 | 阈值 | 测试 Dice | 测试 IoU |
|---|---|---:|---:|
| 预训练 MitoNet_v1 | 默认（0.5） | 0.7749 | 0.6326 |
| 预训练 MitoNet_v1 | 验证集校准 | 0.8571 | 0.7499 |
| 微调后 MitoNet_v1 | 默认（0.5） | 0.9217 | 0.8547 |
| 微调后 MitoNet_v1 | 验证集校准 | 0.9182 | 0.8487 |

阈值仅在验证集 `part3` 上选取，通过在 0.05 到 0.95 范围内、步长为 0.005 的 181 个候选中最大化体数据级 Dice 得到。参考运行在微调前模型（Before，即表中的预训练模型）上选出 `t*=0.11`，在微调后模型（After，即表中的微调后模型）上选出 `t*=0.605`。因此校准本身不能单独解释这一增益：微调后模型在阈值 0.5 处的 Dice 比校准后的微调前模型高约 0.0646，说明除阈值移动外还存在额外的领域自适应。表中记录的是参考运行结果。使用相同随机种子重复运行可精确复现预训练基线；GPU 非确定性使微调 Dice 的偏移不超过约 0.0002（在阈值 0.5 下为 0.9215-0.9217），并使验证集选出的微调后阈值在 0.605-0.610 之间。

仓库包含公开协议与复现 CLI：

```bash
python examples/reproduce_mitonet_lucchi_finetune.py --config configs/mitonet_lucchi_finetune.yaml --lucchi-root /path/to/Lucchi++ --pretrained /path/to/MitoNet_v1.pth --output-dir ./repro_mitonet_ft
```

`--output-dir` 可放在任意工作目录。脚本仅在该目录之下写入所有 TIFF、检查点、指标 JSON 和日志，绝不写回 Lucchi++ 源目录或其他仓库位置。由于随附的封装脚本没有 CPU 回退路径，因此需要 CUDA GPU。脚本使用现有的 `torch`、`tifffile`、`numpy`、`pyyaml` 和 `pillow` 依赖。

Lucchi++ 必须按照原始提供方的条款使用。该数据集的许可证未明确标识，因此其在 registry 中的状态保持 `unknown`。本仓库不会重新分发数据集图像或标签。

## 工具路由检查

SegNeuron 路由已在公开的 SNEMI3D 和 CREMI 样本上检查。两个用例均路由到 SegNeuron 适配器（2/2 正确），且 Verifier 通过了全部四项接口检查（4/4）。这是路由与接口检查，不是分割精度基准。

## 技能 (Skills)

`skills/` 包含十个 Skills，覆盖数据集准备、体数据转换、切块 (tiling)、实例重建、后处理、评估、形态学、点云配准、Neuroglancer 发布和端到端工作流协调。每个 Skill 都保留其 `SKILL.md`、参考文档与脚本。

合成冒烟测试在不接触真实数据的情况下，检验工作流试运行和数据集清单校验器：

```bash
python -m pytest tests/test_public_smoke.py tests/test_mitonet_finetune_split.py tests/test_defaults.py
```

MitoNet 微调封装脚本接受显式的 `--train-ids` 与 `--val-ids`。两者同时提供时，其 ID 集合必须互不相交。仅提供 `--val-ids` 时，其余所有配对体数据都用于训练。为保持向后兼容，仅提供 `--train-ids` 时，会将数据目录中的其他每一对数据都视为验证集，并发出警告，提示将留作测试的体数据放在单独目录中。

## Benchmark 脚手架

`benchmark/` 为 CREMI、SNEMI3D、Lucchi、Lucchi++、AC3/AC4 和 MitoEM 提供元数据与任务契约。标记为 `unknown` 的数据集许可证保持为 `unknown`；下载和使用必须遵循各原始提供方的条款。本仓库不会重新许可或重新分发数据集文件。

请先阅读 [`benchmark/README.md`](benchmark/README.md)，然后查看 `benchmark/registry/`、`benchmark/schemas/` 和 `benchmark/docs/datasets/`。

## 测试

公开冒烟测试套件使用合成数据且无需 key。它校验 YAML 与 JSON 解析、JSON Schema 有效性、benchmark registry 一致性、CLI 帮助、MitoNet 训练/验证划分、conda 发现以及 Skills 试运行行为：

```bash
python -m pip install pytest pyyaml jsonschema
python -m pytest tests/test_public_smoke.py tests/test_mitonet_finetune_split.py tests/test_defaults.py
```

需要 PyTorch、CUDA、外部后端包或模型权重的测试，必须在已安装这些依赖的环境中运行。

## 许可证与引用

EM-ReconAgent 自身的代码、测试、配置与文档均按 Apache License 2.0 发布。详见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE) 和 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

如果你在研究中使用本软件，请以 [`CITATION.cff`](CITATION.cff) 引用。

配套技术报告 [*EM-ReconAgent: A Tool-Orchestrated Agent Framework for Electron Microscopy Segmentation Workflows*](https://doi.org/10.5281/zenodo.25706803) 已在 Zenodo 公开（概念 DOI：`10.5281/zenodo.25706802`）。本软件的归档源码版本也托管在 Zenodo（概念 DOI：`10.5281/zenodo.25706686`；v0.1.0 快照：[10.5281/zenodo.25706687](https://doi.org/10.5281/zenodo.25706687)）。

## 数据与代码可用性

所有已报告的实验均使用从原始提供方获取的公开数据集。
