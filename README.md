# LLMExp

LLM 原理学习与可复现的小实验。

| 主题 | 内容 | 入口 |
| --- | --- | --- |
| Sequence Packing | CPU notebook | [sequence_packing_cpu.ipynb](sequence_packing_cpu.ipynb) |
| FlashAttention | 中文教程、完整手算、CPU/GPU 优化对照、NumPy 前后向示例与测试 | [教程与运行说明](flashattention/README.md) |

## FlashAttention

[直接阅读中文教程](flashattention/docs/FlashAttention_Explained_CN.md)

从“为什么要搬运完整 S/P”出发，依次解释分块为何卡在 softmax、怎样累计分子分母、为什么减 max，以及最大值变化时如何 rescale。包含完整手算、[数据搬运对照图](flashattention/assets/normal-vs-flashattention-dataflow.svg)、真实矩阵推广、CPU 对比与简短反向传播附录。正文不含代码；更深入的内容另有[进阶参考](flashattention/docs/Advanced_Notes_CN.md)。

```bash
cd flashattention
python -m pip install -r requirements.txt
python examples/attention_numpy.py
python examples/cpu_working_set.py
python -m unittest discover -s tests -v
```

示例可在 CPU 上运行，不需要 CUDA 或 PyTorch。它们用于验证数学与字节预算，不是高性能 kernel 或性能 benchmark。
