# LLMExp

LLM 原理学习与可复现的小实验。

| 主题 | 内容 | 入口 |
| --- | --- | --- |
| Sequence Packing | CPU notebook | [sequence_packing_cpu.ipynb](sequence_packing_cpu.ipynb) |
| FlashAttention | 中文教程、完整手算、CPU/GPU 优化对照、NumPy 前后向示例与测试 | [教程与运行说明](flashattention/README.md) |

## FlashAttention

[直接阅读中文教程](flashattention/docs/FlashAttention_Explained_CN.md)

先用一个输出为 25 的加权平均，逐步解释分配律、结合律与指数法则，再理解 Online Softmax、rescale 和 CPU/GPU 数据复用。反向传播等细节另有[进阶参考](flashattention/docs/Advanced_Notes_CN.md)。

```bash
cd flashattention
python -m pip install -r requirements.txt
python examples/attention_numpy.py
python examples/cpu_working_set.py
python -m unittest discover -s tests -v
```

示例可在 CPU 上运行，不需要 CUDA 或 PyTorch。它们用于验证数学与字节预算，不是高性能 kernel 或性能 benchmark。
