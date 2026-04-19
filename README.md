# Zero-Shot Image Captioning: SynC (Optimized) & PCM-Net (Reproduced)

此仓库整合了两个关于严格零样本图像描述生成（Zero-shot Image Captioning，即跨数据集泛化，模型在训练时仅依赖文本，或不接触目标域图像数据）的顶级会议工作的优化与复现。

本项目主要包含对原作者仓库 **[SynC (MM 2025)](https://github.com/boreng0817/SynC)** 的内存优化版本，以及对 **[PCM-Net (ECCV 2024)](https://github.com/jianjieluo/PCM-Net)** 的代码架构复现与实现分析。

## 📁 目录结构

```text
.
├── SynC/         # 经过内存消耗优化的 SynC 项目代码
├── PCM/          # 完整复现的 PCM-Net 项目代码
└── README.md
```

## 🚀 项目概览与贡献

### 1. SynC (Synthetic Image Caption Dataset Refinement)

**原论文**: *Synthetic Image Caption Dataset Refinement with One-to-many Mapping for Zero-shot Image Captioning* (ACM MM 2025)

#### 本仓库贡献 (Memory Optimization)

重构并优化了原代码中的相似度计算模块，具体实现位于 `SynC/src/similarity_calculator.py`。

- 在完全不影响原始逻辑和精度的基础上，显著降低了运行时的内存消耗（Memory Footprint）。
- 使得在显存受限的设备上处理大规模合成数据对成为可能。

---

### 2. PCM-Net (Unleashing Text-to-Image Diffusion Prior)

**原论文**: *Unleashing Text-to-Image Diffusion Prior for Zero-Shot Image Captioning* (ECCV 2024)

#### 本仓库贡献 (Reproduction)

较为完整地复现了原论文的代码架构，包含以下核心模块的实现：

- CLIP 空间图文相似度检测功能
- 视觉-文本特征融合模块
- CLIP 加权交叉熵损失的计算过程

## 🛠️ 环境配置指南

由于两个项目依赖的底层库和环境可能存在差异，强烈建议为 SynC 和 PCM-Net 分别创建独立的 Conda 虚拟环境，以避免依赖包（如不同版本的 PyTorch 或 Diffusers）发生冲突。

## 📊 结果与复现说明

本仓库当前重点提供可执行的工程复现代码、训练/评估脚本与数据构建流程。由于仓库内暂未整理统一的实验日志、最终指标表与预训练权重下载说明，README 目前不直接给出论文数值对照表，而以“复现范围 + 验证入口”的方式说明当前进展。

### SynC 复现说明

- 首先需要进入PCM的原始仓库下载好需要的数据集（原作者已提供），运行数据准备脚本 `SynC/prepare_data_for_sync/preprocess.py`，准备SynC后续实验需要用到的数据。
- 入口脚本为 `SynC/main.py`，支持围绕 `PCM-Net` 数据构建流程执行相似度计算与样本筛选。
- 当前默认参数使用 `retrieval` 相似度、`oneToMany` 映射策略与 `t2iClip` 检索策略，输出由 `SynC/src/dataset_builder.py` 生成。
- 生成结果会按阈值和样本数量导出为 `.pkl`文件，可用于后续下游零样本图像描述模型训练，下游如果直接接PCM-Net，则只需直接将该输出的`.pkl`文件作为输入即可，具体是将`.pkl`（测试集和验证集部分）放入一个单独的文件夹，测试集部分的`.pkl`可以直接复用 PCM 原有的，接着修改 PCM-Net 中的 train.yaml 中的 `ANNO_FOLDER` 的文件夹路径即可。
- 我的 SynC 实验在 MSCOCO-SD 数据集，以及使用 `ViT-B/32` backbone 训练时，最终的CIDEr指标是110.5

### PCM-Net 复现说明

- 训练脚本位于 `PCM/scripts/train.sh`，覆盖 MSCOCO-SD 和 Flickr30k-SD 的 in-domain 训练配置，并区分 `ViT-B/32` 与 `ViT-L/14` 两类 CLIP backbone。
- 评估脚本位于 `PCM/scripts/final_eval_for_paper.sh`，覆盖论文风格的 in-domain 与 cross-domain 测试入口。
- `PCM/scripts/train_data_eff.sh` 额外提供了 data-efficient 设置，可用于复现实验中不同数据比例下的训练行为。
- 当前仓库已包含配置文件、训练/测试入口和部分特征文件，但 `release_models/` 与具体的数据集需要到原作者仓库下载。


## 🙏 致谢

本项目基于以下优秀的开源工作进行二次开发、工程优化与复现实现，感谢原作者的公开发布与学术贡献。

- [SynC (MM 2025)](https://github.com/boreng0817/SynC)
- [PCM-Net (ECCV 2024)](https://github.com/jianjieluo/PCM-Net)
- [X-Modaler](https://github.com/YehLi/xmodaler)
- [DenseCLIP](https://github.com/raoyongming/DenseCLIP)

此仓库仅用于代码扩展、性能优化与学术复现，相关方法、模型与原始资源的核心版权归原作者或原发布方所有。

## 📚 引用

如果你在研究中参考了本仓库，请优先引用对应的原始论文：

### PCM-Net (ECCV 2024)

```bibtex
@inproceedings{luo2024unleashing,
  title={Unleashing Text-to-Image Diffusion Prior for Zero-Shot Image Captioning},
  author={Luo, Jianjie and others},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2024}
}
```

### SynC (MM 2025)

```bibtex
@inproceedings{sync2025,
  title={Synthetic Image Caption Dataset Refinement with One-to-many Mapping for Zero-shot Image Captioning},
  author={Ren, Bo and others},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia (ACM MM)},
  year={2025}
}
```

## 免责声明

本仓库仅供学习与学术交流使用。相关模型权重、预训练代码和生成数据的版权归原作者及原数据集发布方所有。如存在任何侵权问题，请提交 Issue，我们将第一时间处理。
