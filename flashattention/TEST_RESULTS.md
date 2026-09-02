# 验证记录

本文件记录交付前实际执行的检查，不是性能 benchmark。

## 环境与命令

Python 3.12.13，NumPy 2.3.5，CPU，float64 教学实现。

在 LLMExp 仓库的 `flashattention/` 目录执行以下命令。

```bash
python examples/attention_numpy.py
python examples/cpu_working_set.py
python -m unittest discover -s tests -v
```

结果：**16 项 unittest 测试全部通过**：原有 14 项 attention 测试，加上 2 项 CPU 工作集预算测试。部分测试包含多个 block size、mask 和 shape 子用例。

## 核对内容

- 完整手算的标准输出与分块输出均为 `[2, 1.25]`。
- 两个 block 的 running max、指数和、输出累积符合正文。
- 只允许前三个 key 时，输出为 `[2, 6/7]`。
- 多种块大小、非整除边界、非方阵输入和不同 value 维度。
- K/V 同步置换的不变性。
- 方阵 causal mask、全部被 mask 的行及初始全 mask 的块。
- 大 scores 的数值稳定性，以及新块最大值不增加的情况。
- 演示局部输出直接平均会得到错误结果。
- 前向结果、LSE、Q/K/V 梯度与显式 dense 基线一致。
- 同一手算例子的解析梯度。
- 使用独立的中央有限差分检验 Q/K/V 梯度，包括全 mask 行。
- 输入类型、shape、块大小和 mask 等接口约束。
- CPU 算例：FP32 完整 S/P 合计 128 MiB，单活跃 tile 集合 160 KiB，m/l 额外 512 bytes；FP64 同一模型的字节数翻倍。
- 工作集预算在小矩阵、超出序列长度的块大小及非法输入下的行为。

三幅示意图均由仓库中的绘图脚本生成，并已查看 PNG 确认文字与布局。正文的本地文件链接、目录锚点及 Markdown 代码围栏已检查。

没有执行 GPU kernel、CPU/GPU 性能测试、硬件 cache 测量或实际模型训练。CPU 字节数是解析预算，不是 NumPy 进程峰值内存。不能据此声称实现了生产级 FlashAttention，或得出任何加速倍数。
