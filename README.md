# LLMExp

LLM 原理学习与可复现的小实验。

| 主题 | 内容 | 入口 |
| --- | --- | --- |
| Sequence Packing | CPU notebook | [sequence_packing_cpu.ipynb](sequence_packing_cpu.ipynb) |
| FlashAttention | 中文教程、完整手算、CPU/GPU 优化对照、NumPy 前后向示例与测试 | [教程与运行说明](flashattention/README.md) |

## FlashAttention

[直接阅读中文教程](flashattention/docs/FlashAttention_Explained_CN.md)

从 Online Softmax 和 rescale 的具体数字出发，理解分块、数据搬运、反向重计算，以及 CPU cache blocking 与 GPU 优化的联系。

```bash
cd flashattention
python -m pip install -r requirements.txt
python examples/attention_numpy.py
python examples/cpu_working_set.py
python -m unittest discover -s tests -v
```

示例可在 CPU 上运行，不需要 CUDA 或 PyTorch。它们用于验证数学与字节预算，不是高性能 kernel 或性能 benchmark。
