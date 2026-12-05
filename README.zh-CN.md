# PS-ImmunoFormer

用于人类泛肉瘤单细胞 RNA 测序数据辅助注释的研究软件。输入 `.h5ad` 表达文件，输出候选细胞标签、预测分数、人工复核标记和运行记录。本仓库配套未发表稿件的投稿。

安装和命令示例见 [English README](README.md)。模型权重与源代码分开提供，可用文件见仓库 [Releases](https://github.com/boneoncology/PS-ImmunoFormer/releases/tag/v0.1.0a2)。请完整解压模型包，保留原始文件名及校验信息。

- **PS-ImmunoFormer / PSIF**：`p34m-20261105`，选定的微调注释模型。
- **PS-ImmunoFormer-Base / PSIF-Base**：`p34j-20261025`，开发起始模型和比较对象。

输入须明确指定表达矩阵和表达尺度。默认要求至少覆盖固定训练基因轴的 95%；Xenium 等靶向空间面板不是已验证的输入。预测分数未经概率校准，不能用于确认恶性、病理诊断或疗效。现有性能证据来自反复使用的内部开发验证集，不是独立外部验证。

仓库提供注释推理、示例、合成测试和模型说明，不包含患者数据，也不代表完整的论文复现或模型训练流程。项目源代码和权重尚未指定分发许可；保留 scGPT 的上游 MIT 声明。详细信息见[模型说明](docs/MODEL_CARD.md)、[研究范围](docs/RESEARCH_SCOPE.md)和[许可状态](docs/LICENSING.md)。
