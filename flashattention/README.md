# FlashAttention Explained

从数据搬运到 Online Softmax：一份带完整手算、原创示意图和可运行代码的中文教程。

**[开始阅读正文 →](docs/FlashAttention_Explained_CN.md)**

这里不只回答“FlashAttention 是什么”，还回答几个容易卡住的问题：

- Softmax 需要整行信息，为什么还能分块计算？
- 新最大值出现后，为什么分母和输出累积都要 rescale？
- K/V 仍然会重复读取，为什么总数据搬运量反而更少？
- CPU 已经有 cache blocking 和优化的 BLAS，FlashAttention 又多解决了什么？

## 内容

| 文件 | 用途 |
| --- | --- |
| [中文教程](docs/FlashAttention_Explained_CN.md) | 从直觉、数值例子到前向与反向推导 |
| [NumPy 教学实现](examples/attention_numpy.py) | 普通前向、分块前向、重计算反向、状态打印 |
| [CPU 工作集算例](examples/cpu_working_set.py) | 复算 FP32/FP64 数据预算，不是性能或缓存测量 |
| [测试](tests/test_attention.py) | 输出一致性、mask、极端 score、梯度与有限差分 |
| [验证记录](TEST_RESULTS.md) | 已运行的环境、测试范围与未验证事项 |
| [绘图脚本](assets/build_figures.py) | 重新生成教程中的原创 SVG/PNG 示意图 |
| [发布前检查](PUBLISHING.md) | GitHub 文件组织、引用和许可提醒 |

## 在 CPU 上运行

需要 Python 3.10 或更新版本；算法示例和测试只依赖 NumPy，不需要 GPU、CUDA 或 PyTorch。

以下命令均在本仓库的 `flashattention/` 目录执行；若当前位于 LLMExp 根目录，请先运行 `cd flashattention`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/attention_numpy.py
python -m unittest discover -s tests -v
```

Windows 激活命令为 `.venv\Scripts\activate`。

示例会显示以下关键结果，并打印每个 block 的 `m / l / accumulator`：

```text
Standard output:       [[2.   1.25]]
Blockwise output:      [[2.   1.25]]
Wrong block average:   [1.73333333 1.13333333]
Masked output:        [[2.         0.85714286]]
```

最后一个结果使用只允许前三个 key 的布尔 mask，等价于正文中第 3 个 query 位置的 causal 可见范围。一般方阵 causal attention 另有测试。

**这不是高性能 FlashAttention kernel。** Python 循环和 NumPy 临时数组没有控制 GPU 寄存器、shared memory 或 kernel fusion；它们用于验证数学。不要用这里的 CPU 耗时评价 FlashAttention 性能。

## 阅读路线

- 快速建立直觉：正文第 1–3 节。
- 讲清算法：第 4–6 节，尤其是完整输出与 rescale 示例。
- 理解系统收益：第 7 节，区分显存、I/O 和 FLOPs。
- 对照 CPU：第 [7.7 节](docs/FlashAttention_Explained_CN.md#cpu)，理解 cache blocking、packing、融合与 160 KiB 工作集算例。
- 理解训练：第 8 节，沿用前向数据检查反向梯度。
- 了解后续优化：第 9 节介绍 FA2/FA3；本仓库不是所有后续版本的完整综述。

正文以通用的 Q-block 外层遍历方式教学，并采用最后统一归一化的写法；它更接近 FA2 前向的组织方式，不声称逐行复刻 FA1 的原始 Algorithm 1。

CPU 工作集算例可独立运行：`python examples/cpu_working_set.py`。它只计算字节预算，不分配大矩阵，也不声称本仓库的 Python 分块代码比优化 BLAS 更快。

## 重画示意图

已有 SVG 和 PNG 可直接使用。只有重新绘图时才需要额外安装 Matplotlib：

```bash
python -m pip install matplotlib
python assets/build_figures.py
```

图片采用英文短标签，正文提供中文解释；可编辑的源脚本一并保留。

## 范围与来源

正文主要讨论单 head、无 dropout 的 dense attention，并覆盖 causal mask。Batch、多 head、GQA、低精度和性能测量的边界在正文说明。论文链接与定位见[参考资料](docs/FlashAttention_Explained_CN.md#references)。所有手算输入均为教学构造，不是模型实测数据；示意图不是性能测量图。

本目录是 LLMExp 的 FlashAttention 教程与实验。当前未单独附加开源许可证；后续更新或再发布时可参考 [PUBLISHING.md](PUBLISHING.md)。
