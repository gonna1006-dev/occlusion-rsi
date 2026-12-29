# 基于可见区域再遮挡的图像修复实验

已知遮挡位置时，原图中被挡住的像素无法直接用于训练。本实验在可见区域再遮住一小块，用该区域的原始像素计算重建误差。网络根据缺口两侧的颜色和距离，学习水平、竖直和两个对角方向的插值权重。

每轮训练后，用验证集决定是否保留新权重。自适应组还根据各训练图的误差更新下一轮的抽样概率。六组实验各运行 5 个随机种子，每次 10 轮。

## 运行环境与复现

实验环境为 Python 3.12、PyTorch 2.8.0（CPU）、NumPy 2.2.3 和 Pillow 11.1.0。合成图像由程序生成，公开测试图像保存在 `data/`，来源见 [DATA.md](DATA.md)。

```bash
python -m pip install -r requirements.txt
python reproduce.py --out rerun
```

运行结果写入新目录 `rerun/`，训练结束后与 `reference/` 中的记录比较。单独运行 `python audit.py` 可根据已保存的权重重新计算各轮误差和采样概率，检查模型的保留情况。

## 实验结果

| 方法 | 合成图像 MAE | 公开图像 MAE |
| --- | ---: | ---: |
| 初始等权插值 | 0.091190 | 0.100096 |
| 均匀采样 | 0.065058 | 0.091988 |
| 自适应采样 | 0.065571 | 0.091724 |

表中只统计遮挡区域。自适应采样在合成图像上的误差比初始等权插值降低了 28.09%，与均匀采样相比，误差高出 0.000513。

![局部修复结果，从左到右依次为遮挡输入、等权插值、均匀采样、自适应采样和原图](reference/cases.png)

## 代码与记录

| 文件 | 内容 |
| --- | --- |
| `scene.py`、`loop.py` | 掩膜生成、方向插值、网络训练和采样更新 |
| `evaluate.py`、`counterfactual.py` | 独立测试和同一起点下的采样对照 |
| `reproduce.py`、`audit.py`、`test_protocol.py` | 实验复现、逐轮核验和单元测试 |
| `edit.py`、`figures.py` | 单图修复和实验绘图 |
| [summary.json](reference/summary.json)、[cases.csv](reference/cases.csv) | 各组指标与逐图结果 |
| [locked.json](reference/locked.json) | 超参数、随机种子和各组最终采用的模型编号 |
| [probe.json](reference/probe.json)、[counterfactual.json](reference/counterfactual.json) | 首末轮采样分布对照与逐轮回放结果 |

每组的训练记录按方法和随机种子分目录保存。例如，`reference/adaptive/11/` 中的 [trace.json](reference/adaptive/11/trace.json) 记录了第 4 轮验证误差由 0.065822 升至 0.067432，第 5 轮继续从第 3 轮的权重开始训练。对应的 `.pt` 文件保存模型权重，`.npz` 文件保存逐图误差、采样概率和验证结果。
