# 舌象研究源码快速开始

本包提供18项舌象特征的训练、分组交叉验证、评估和本地推理代码，同时保留已确认的20项定性标注规程及历史聚合结果。代码采用AGPL-3.0-only许可证，数据与模型权重的权限另行管理。

历史所选ConvNeXt模型在反复使用的127人开发队列中，汇总折外Macro-F1为0.553487、macro AP为0.573046。这些指标属于开发证据。公开22标签任务采用另一套标签体系；48张公开图像采用稀疏辅助复核，证据性质各有不同。完整说明见[结果说明](RESULTS.md)。

## 安装与验证

```sh
uv venv
uv pip install .
uv run --no-project python -m unittest discover -s tests -v
uv run --no-project tongue-research smoke --convnext
```

冒烟测试在临时目录生成随机特征和随机噪声图像，实际执行训练、模型保存与重载、留出折评估及推理。测试完成后清理临时产物。该检查用于验证软件执行；历史性能以附带聚合表为依据。

## 准备本地研究清单

按[数据契约](DATA_CONTRACT.md)创建JSON清单，标签顺序采用`tongue_research/labels18.json`。每项取值为1、0或null，分别表示有、无和未知。参与者多次访视采用同一参与者标识，已知重复图像使用同一重复组标识。分组工具将这些关联连接为完整组，再分配到各折。

图像模式接收已经完成舌体区域准备的ROI。图像解码、白底填充、缩放和归一化在本地进行。历史自动检测及分割组件需要独立配置；当前发布范围为研究分类代码。固定特征模式支持使用另行记录的编码器输出，并在训练子集上估计标准化参数。

```sh
tongue-research split study/manifest.json study/grouped.json --folds 5
tongue-research train study/grouped.json runs/bce --cv --initializer assets/convnext_tiny.pt --device cuda
tongue-research evaluate study/grouped.json runs/bce/fold-1/model.pt runs/fold1_metrics.json --fold 1
tongue-research infer study/grouped.json runs/bce/fold-1/model.pt runs/fold1_predictions.json --fold 1
```

`--initializer`指向自行获取并核实权限的官方torchvision ConvNeXt-Tiny权重。省略此参数时从随机权重开始训练。`--loss asl`启用历史加权掩码非对称损失；`--freeze-features`冻结特征提取器。各组实验写入不同的新目录，记录实际参数、环境、观测数与输入哈希。

## 标注与适用范围

[20项定性标注规程](protocol/annotation_guide20_zh.md)保留已确认的判读标准与不确定情形，其中白沫、舌尖红是新增标注目标。已训练输出仍为18项。新增图像和新访视的未知标签持续保留为null，原始表格的空白解释仅适用于其历史来源。

模型输出描述可见舌象特征。临床诊断、独立外部效度和临床用途仍需相应研究验证。将研究清单、图像、训练权重和逐样本预测保存在本地受控目录，发布时使用本包的明确文件清单。
