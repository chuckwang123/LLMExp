# FlashAttention 进阶参考：矩阵例子、I/O、反向传播与版本差异

建议先读[从问题到解法的主线](FlashAttention_Explained_CN.md)。主线包含数据搬运对照图、逐步手算、CPU 对比与简短反向附录；本文保留更完整的技术细节，适合按问题查阅，不要求第一次从头读完。

注意两份文档的例子不同：主线使用标量 values `[10,20,30,40]`，输出为 `25`，并扩展为输出 `[25,250]` 的二维例子；本篇使用另一组二维 values，输出为 `[2,1.25]`。两份文档采用相同的 scores，但不要混用输出累积量。

> 数学表达式不变，计算过程可以完全不同。

FlashAttention 最值得理解的地方，不是“用了一个更快的矩阵乘法”，而是它把 attention 改写成了一个适合 GPU 存储层级的执行过程：分块计算、立刻消费中间结果，再用少量统计量把各块合并。

读完这篇教程，你应当能自己解释：softmax 为什么可以跨块合并，为什么分子和分母都要 rescale，以及为什么不保存完整 attention matrix 仍然能做 backward。

**读者与范围。** 假设你知道 Q/K/V、点积与 softmax，不要求 CUDA 背景。正文先讨论单 batch、单 head，令 key/query 维度与 value 维度都为 $d$；示例代码也支持不同的 value 维度。先忽略 dropout，再加入 mask。后文的 Q-block 外层循环及未归一化输出累积是教学选择，更接近 FA2 前向写法，而不是对 FA1 原始伪代码逐行翻译。

FlashAttention 的原始工作把 attention 的优化重点扩展到 HBM 与片上存储之间的 I/O，同时利用分块和重计算避免保存大型中间矩阵。[原论文](https://arxiv.org/abs/2205.14135)

## 目录

1. [普通 Attention 到底做了什么](#standard)
2. [GPU 为什么会等数据](#memory)
3. [分块带来的新问题](#tiling)
4. [完整手算：先得到标准答案](#worked)
5. [Online Softmax：从例子推到公式](#online)
6. [Causal mask 与完整前向流程](#forward)
7. [省显存、少搬数据、少计算，是三件事](#cost)
   - [CPU 对照：cache blocking、packing 与融合](#cpu)
8. [没有保存 P，Backward 怎么算](#backward)
9. [FA2 和 FA3 改进了什么](#versions)
10. [运行代码与自测](#practice)
11. [常见问题](#faq)
12. [参考资料](#references)

<a id="standard"></a>
## 1. 普通 Attention 到底做了什么

先固定一个 head。若序列长为 $N$，每个 token 的 query、key、value 都是一个长度为 $d$ 的向量，则：

$$
Q,K,V\in\mathbb R^{N\times d},\qquad
S=\frac{QK^\top}{\sqrt d},\qquad
P=\operatorname{softmax}_{\text{row}}(S),\qquad
O=PV.
$$

| 对象 | Shape | 一行代表什么 |
| --- | --- | --- |
| $Q$ | $N\times d$ | 一个 token 发出的 query |
| $K$ | $N\times d$ | 一个 token 提供的 key |
| $K^\top$ | $d\times N$ | 为矩阵乘法转置后的 keys |
| $S$ | $N\times N$ | 一个 query 对全部 keys 的 scores |
| $P$ | $N\times N$ | 这一行经过 softmax 后的权重 |
| $V$ | $N\times d$ | 各个 token 提供的 value |
| $O$ | $N\times d$ | 用权重加权求和后的输出 |

对第 $i$ 个 query 而言：

$$
o_i=\sum_{j=1}^{N}p_{ij}v_j.
$$

注意，最终只要一个长度为 $d$ 的向量 $o_i$，普通写法却先产生一整行长度为 $N$ 的权重。把所有 query 行合起来，就是两个潜在的 $N\times N$ 中间矩阵：scores $S$ 和 probabilities $P$。

### 1.1 一个具体的显存账单

以下是**单个 head、单个矩阵、每元素 2 bytes** 的存储需求，不是整个模型的显存：

| $N$ | $N^2$ 个元素 | 单个 $S$ 或 $P$ 的大小 |
| --- | ---: | ---: |
| 4,096 | 16,777,216 | 32 MiB |
| 8,192 | 67,108,864 | 128 MiB |
| 16,384 | 268,435,456 | 512 MiB |

序列长度翻倍，中间矩阵大小变成四倍。再乘 batch size 和 head 数，量级增长很快。例如 $B=1,H=32,N=8192$ 时，仅一个这样的矩阵就是 4 GiB。

但要区分：**张量有多大**，与**它被读写了几次**，不是同一件事。

### 1.2 大矩阵还要在算子之间传递

考虑一种未融合的实现：

1. 矩阵乘法算出 $S$，写回 HBM。
2. Softmax 读取 $S$，算出 $P$，再写回 HBM。
3. 第二次矩阵乘法读取 $P$，算出 $O$。

仅 $S/P$ 的生产与消费就涉及四次 $N^2$ 规模的逻辑读写：写 $S$、读 $S$、写 $P$、读 $P$。实际 kernel 和缓存行为可能产生不同的物理流量；这里是在建立数据流模型，不是在声称硬件恰好执行四次完整 HBM 扫描。

![普通 attention 将 S/P 写入全局显存；分块融合路径在片上消费 score 和 probability tile。](../assets/dataflow.svg)

图中 Flash 路径表示 Q-block 常驻的简化前向组织方式。训练时还会保存少量行统计量；不同版本的读写顺序并不完全相同。

**这一节的结论：** 不仅是“矩阵大”，还因为中间结果跨算子存取。能不能只计算最终需要的 $O$，而不把完整 $S/P$ 存下来？

<a id="memory"></a>
## 2. GPU 为什么会等数据

先用一个不完全精确、但有帮助的类比：HBM 像仓库，片上存储像操作台。仓库容量很大；操作台很小，但正在处理的数据放在那里更方便。

| 存储或执行单元 | 本文中的角色 | 需要避免的误解 |
| --- | --- | --- |
| HBM / global memory | 保存大型输入、输出等张量 | 不等于 CPU 内存 |
| L2 cache | 由硬件管理，可能复用全局访问的数据 | 简化 I/O 模型忽略它，不代表它不存在 |
| Shared memory | SM 上显式管理的片上存储，可让线程协作复用数据 | 容量不是整张 GPU 的 HBM 容量 |
| Registers | 保存线程的工作数据和累积状态 | 不是无限大的临时空间 |
| Tensor Cores 等计算单元 | 执行矩阵运算等计算 | 计算发生在执行单元，不是“SRAM 自己做乘法” |

论文讨论 HBM/SRAM 两级模型，是为了突出算法需要控制的数据搬运。实际实现还涉及寄存器、缓存、同步和不同硬件的专用存储。关于 SM、thread block、warp 及存储层级的关系，可参见 [FA2 论文 §2.1](https://tridao.me/publications/flash2/flash2.pdf)。

### 2.1 为什么更少 FLOPs 不一定更快

一个粗略的思考工具是：

$$
t\gtrsim\max\left(
\frac{\text{FLOPs}}{\text{有效计算吞吐}},
\frac{\text{搬运 bytes}}{\text{有效带宽}}
\right).
$$

这不是精确的计时公式，还没有包括 launch、同步等开销；它只提醒我们存在两种不同限制。

如果主要时间花在搬运数据，那么只减少乘加次数不一定显著降低时间。反过来，有时多算一点，却少读写一个巨大张量，总时间反而更短。

也不要走向另一个极端：attention 并非在所有 shape、所有版本、所有 GPU 上都只有 bandwidth 瓶颈。解决 HBM 流量后，矩阵乘法、softmax、片上通信或并行度都可能成为新的限制。

**这一节的结论：** 设计计算顺序时，要问“中间数据在哪里、何时被消费”，不只问“做了多少次乘法”。

这个问题不只属于 GPU。CPU 上也有缓存分块、寄存器复用等优化；读完 online softmax 后，可以在 [§7.7 的 CPU 对照](#cpu) 中看到它们与 FlashAttention 的联系。

<a id="tiling"></a>
## 3. 分块解决了空间问题，却带来 softmax 问题

把 $Q$ 按 query 行切成大小为 $B_r\times d$ 的块，把 $K/V$ 按 token 行切成大小为 $B_c\times d$ 的块。

对某个 query block $Q_i$，只计算当前 key block 的 score tile：

$$
S_{ij}=Q_iK_j^\top/\sqrt d\in\mathbb R^{B_r\times B_c}.
$$

然后消费这个 tile，更新输出，再处理下一个 $K/V$ block。这里 $B_r$ 和 $B_c$ 不必相等，也不是固定的 256；块大小受 head dimension、片上资源和调度约束。

![8×8 scores 的逻辑网格；每块为 2×2。固定 query 行块，顺序处理不同 key/value 列块。](../assets/tiling.svg)

图只是展示 pair 的逻辑关系，**不表示实际分配了完整 8×8 scores**。下面先将 $B_r$ 简化为 1：一次只研究一个 query，避免多行符号掩盖关键数学。

### 3.1 矩阵乘法可以分块，softmax 为什么不能随便分

矩阵乘法的加法累积很好分块；但是 softmax 中，某个位置的权重依赖整行的分母：

$$
p_j=\frac{e^{s_j}}{\sum_k e^{s_k}}.
$$

如果只看到前两个 scores，就不知道后面的 scores 会让分母增加多少。先在每个块里做 softmax、再把局部输出直接相加或平均，通常不对。

这里需要特别区分：

- **全局依赖**：最终每个权重的分母包含这一行所有可见 keys。
- **同时驻留**：这一行所有 scores 是否必须同时放在片上。

前者是数学要求，后者不是。我们接下来寻找一种可以逐块更新、但不丢失全局信息的表示。

### 3.2 为什么 softmax 要减最大值

对任意有限常数 $c$，都有：

$$
\frac{e^{s_j-c}}{\sum_k e^{s_k-c}}
=\frac{e^{-c}e^{s_j}}{e^{-c}\sum_k e^{s_k}}
=\frac{e^{s_j}}{\sum_k e^{s_k}}.
$$

因此减去同一个常数不改变概率。选 $c=\max_j s_j$，所有指数的输入就不大于 0，避免很大的正数进入 exp 导致溢出。

例如 $[1000,1001]$ 可以改成 $[-1,0]$ 后再求指数。这里改变的是数值表示，不是 attention 的定义。

问题随之变成：**看到新块后最大值变大了，旧结果如何换到新的基准？**

<a id="worked"></a>
## 4. 完整手算：先得到标准答案

下面所有数字都专门为教学构造。我们选择自然对数，让指数变成小整数，以便把注意力放在合并过程上。

取一个 query：

$$
q=[\sqrt2,0],\qquad d=2.
$$

共有 4 个 keys 和 4 个 values：

| 位置 $j$ | $k_j$ | $v_j$ | $s_j=qk_j^\top/\sqrt2$ | $e^{s_j}$ |
| --- | --- | --- | --- | ---: |
| 1 | $[\ln2,0]$ | $[1,0]$ | $\ln2$ | 2 |
| 2 | $[0,0]$ | $[0,2]$ | 0 | 1 |
| 3 | $[\ln4,0]$ | $[3,1]$ | $\ln4$ | 4 |
| 4 | $[0,0]$ | $[2,4]$ | 0 | 1 |

例如第一个 score：$\sqrt2\times\ln2/\sqrt2=\ln2$。矩阵计算的 shape 是 $(1\times2)(2\times4)=1\times4$。

### 4.1 普通计算

原始指数和为：

$$
Z=2+1+4+1=8.
$$

于是：

$$
P=[1/4,1/8,1/2,1/8].
$$

最后用概率加权 values：

$$
\begin{aligned}
O
&=\tfrac14[1,0]+\tfrac18[0,2]+\tfrac12[3,1]+\tfrac18[2,4]\\
&=[2,\tfrac54]=[2,1.25].
\end{aligned}
$$

这就是后面要复现的标准答案。我们不是只核对分母，而是一直算到最终输出向量。

### 4.2 稳定计算仍然得到同一个答案

最大值为 $m=\ln4$，减去它以后：

$$
\exp(S-m)=[1/2,1/4,1,1/4],\qquad \ell=2.
$$

相应的未归一化输出分子是：

$$
\widetilde O
=\tfrac12[1,0]+\tfrac14[0,2]+[3,1]+\tfrac14[2,4]
=[4,5/2].
$$

最后 $O=\widetilde O/\ell=[2,1.25]$。

注意两个“分母”不矛盾：$Z=8$ 是未减 max 的指数和；$\ell=2$ 是减去 $m=\ln4$ 后的指数和。两者满足 $Z=e^m\ell$。后文的 $\ell$ 始终使用后一种定义。

<a id="online"></a>
## 5. Online Softmax：从例子推到公式

现在把 4 个 key/value 分成两块：A 是位置 1、2；B 是位置 3、4。固定同一个 query，只依次看到 A 和 B。

### 5.1 处理 A：保留三类状态

块 A 的 scores 为 $[\ln2,0]$，因此：

$$
\begin{aligned}
m_A&=\ln2,\\
\exp(S_A-m_A)&=[1,1/2],\\
\ell_A&=1+1/2=3/2,\\
\widetilde O_A&=[1,0]+\tfrac12[0,2]=[1,1].
\end{aligned}
$$

如果此时结束，归一化输出是 $[2/3,2/3]$。但我们还没看到 B，所以不能把它当成最终输出。

我们保留 $m_A,\ell_A,\widetilde O_A$，而不是保留 A 的所有概率。对于一个 query，这分别是一个标量、一个标量和一个长度为 $d$ 的向量。

### 5.2 处理 B：新最大值出现了

块 B 的 scores 为 $[\ln4,0]$，全局最大值从 $\ln2$ 变为 $\ln4$。

先别急着相加。A 的旧指数是相对于 $\ln2$ 算的，B 的新指数是相对于 $\ln4$ 算的，它们目前不在同一个尺度上。

对 A 中任一 score $s$，有：

$$
e^{s-m_{\text{new}}}
=e^{s-m_{\text{old}}}\,e^{m_{\text{old}}-m_{\text{new}}}.
$$

因此所有旧贡献只需共同乘一个系数：

$$
\alpha=e^{\ln2-\ln4}=1/2.
$$

这就是 rescale。这里**不是把 value 向量改掉**，也不是发现前一块算错了，而是把“以旧 max 为基准的指数权重”换到新基准。

### 5.3 分母和分子一起 rescale

先更新指数和：

$$
\ell_{\text{new}}
=\underbrace{\tfrac12\cdot\tfrac32}_{\text{旧块换尺度}}
+\underbrace{(1+\tfrac14)}_{\text{新块贡献}}
=2.
$$

再更新输出分子：

$$
\begin{aligned}
\widetilde O_{\text{new}}
&=\underbrace{\tfrac12[1,1]}_{\text{旧块换尺度}}
+\underbrace{[3,1]+\tfrac14[2,4]}_{\text{新块贡献}}\\
&=[4,5/2].
\end{aligned}
$$

最后才归一化：

$$
O=\frac{[4,5/2]}{2}=[2,1.25].
$$

和普通 attention 一致。

![同一组数据的合并：A 的 m、l 和输出分子，经 alpha=1/2 调整后与 B 的贡献相加，得到相同输出。](../assets/rescale.svg)

| 处理进度 | Running max $m$ | 指数和 $\ell$ | 输出分子 $\widetilde O$ | 若此刻归一化 |
| --- | --- | --- | --- | --- |
| 初始化 | $-\infty$ | 0 | $[0,0]$ | 尚未定义 |
| A 后 | $\ln2$ | $3/2$ | $[1,1]$ | $[2/3,2/3]$ |
| A+B 后 | $\ln4$ | 2 | $[4,5/2]$ | $[2,1.25]$ |

### 5.4 为什么每块单独 softmax，再平均不对

A 的局部归一化输出是：

$$
O_A=[2/3,2/3].
$$

B 的局部归一化输出是：

$$
O_B=\frac{4[3,1]+[2,4]}5=[14/5,8/5].
$$

若直接取平均：

$$
\frac{O_A+O_B}{2}=[26/15,17/15]\approx[1.7333,1.1333].
$$

这不是 $[2,1.25]$。错误在于：两块在全局 softmax 中的总概率分别是 $3/8$ 和 $5/8$，而不是各占一半。正确的局部输出合并是：

$$
O=\tfrac38O_A+\tfrac58O_B.
$$

但只存局部归一化输出 $O_A,O_B$，并不知道这些块权重。Online softmax 保留的状态恰好补上了缺失信息，同时使用减 max 的表示维护数值稳定性。

### 5.5 一般递推公式

对一个 query，已经处理过的 keys 构成集合 $A$。状态的含义是：

$$
m=\max_{j\in A}s_j,\qquad
\ell=\sum_{j\in A}e^{s_j-m},\qquad
\widetilde O=\sum_{j\in A}e^{s_j-m}v_j.
$$

读入新块 $B$ 后：

$$
\begin{aligned}
m'&=\max(m,\max_{j\in B}s_j),\\
\alpha&=e^{m-m'},\\
\ell'&=\alpha\ell+\sum_{j\in B}e^{s_j-m'},\\
\widetilde O'&=\alpha\widetilde O+\sum_{j\in B}e^{s_j-m'}v_j.
\end{aligned}
$$

初始化为 $m=-\infty,\ell=0,\widetilde O=0$；第一个包含有效元素的块对应旧贡献系数为 0。全部处理完后 $O=\widetilde O/\ell$。

为什么它始终正确？把旧分子乘上 $\alpha$ 后，就得到 $\sum_{j\in A}e^{s_j-m'}v_j$；再加新分子，正好是 $A\cup B$ 的完整分子。分母完全同理。无需保存旧 scores，也没有舍弃旧 token 的贡献。

若同时处理 $B_r$ 个 query，$m,\ell$ 变成长度为 $B_r$ 的向量，$\widetilde O$ 变成 $B_r\times d$ 的矩阵；每一行独立使用同样的规则。

### 5.6 它算的是 online normalizer，不是提前确定所有概率

只维护 $m,\ell$ 就能得到最终 normalizer，但如果你要求返回整行的所有 softmax 概率，仍然需要保留或重新访问 scores，并写出那一整行概率。

Attention 更有利的地方是：我们通常只要 $PV$，不需要把 $P$ 返回。把输出分子也纳入状态，才能在消费每个 tile 后丢弃它。在线 normalizer 的背景见 [Milakov 与 Gimelshein 的论文](https://arxiv.org/abs/1805.02867)；与输出累积结合的写法见 [FA2 §3.1](https://tridao.me/publications/flash2/flash2.pdf)。

**这一节的结论：** 保留下来的不是“过去每个概率”，而是“足够计算最终加权和的统计量”。数学结果相同不等于浮点实现逐 bit 相同，原因见第 11 节。

<a id="forward"></a>
## 6. Causal mask 与完整前向流程

### 6.1 Causal mask 改的是可见 pair，不是每个 token 的 K/V 长度

把前面的 query 看作序列中第 3 个位置的 query。它能看位置 1、2、3，不能看未来位置 4。

Keys 和 values 仍然各有 4 个向量，每个向量仍有 2 个数。变化的是这个 query 对位置 4 的访问权重：

$$
S_{\text{masked}}=[\ln2,0,\ln4,-\infty],\qquad
P=[2/7,1/7,4/7,0].
$$

因此：

$$
O_{\text{causal}}
=\frac{2[1,0]+[0,2]+4[3,1]}7
=[2,6/7]\approx[2,0.8571].
$$

用分块法再核对一次：A 不变，B 的指数变为 $[1,0]$，于是：

$$
\ell'=\tfrac12\cdot\tfrac32+1=7/4,\qquad
\widetilde O'=\tfrac12[1,1]+[3,1]=[7/2,3/2].
$$

相除仍得到 $[2,6/7]$。注意不能把被遮挡 score 设为 0，因为 $e^0=1$；使用 $-\infty$ 才让其指数贡献为 0。

整个 score tile 都不可见时可以跳过；如果 tile 跨越 causal 边界，就在块内做元素级 mask。

### 6.2 一个需要明确处理的边界：整行都被 mask

如果一行没有任何有效 key，softmax 的数学表达式是 $0/0$，并没有自然定义。直接算 $-\infty-(-\infty)$ 还会产生 NaN。

本教程代码明确约定：这种行返回零输出、LSE 为 $-\infty$，梯度贡献为零。这是为了让教学代码行为可预测而选择的约定，不是宣称所有框架都采用同一策略。

### 6.3 Q-block 常驻的教学伪代码

```python
for each query block Qi:
    m = -inf       # one value per query row
    l = 0         # one value per query row
    acc = 0       # one output vector per query row

    for each key/value block Kj, Vj:
        scores = Qi @ Kj.T / sqrt(d)
        apply_mask(scores)

        m_new = max(m, rowmax(scores))
        alpha = exp(m - m_new)
        weights = exp(scores - m_new)

        l = alpha * l + rowsum(weights)
        acc = alpha[:, None] * acc + weights @ Vj
        m = m_new

    Oi = acc / l[:, None]
    LSEi = m + log(l)
```

这是数学流程，省略了整行 mask 的保护逻辑、同步和资源分配。完整代码在 [attention_numpy.py](../examples/attention_numpy.py)。变量 `weights` 不是最终概率，只是在当前 max 尺度下的未归一化权重。

真正的 kernel 将 tile 计算、统计更新和输出累积融合起来；NumPy 的每个表达式仍可能分配数组并调用独立的计算例程。**写出 Python 分块循环，不等于实现了 GPU FlashAttention。**

<a id="cost"></a>
## 7. 省显存、少搬数据、少计算，是三件事

### 7.1 首先分开三个问题

| 问题 | 衡量的对象 | 分块 attention 的变化 |
| --- | --- | --- |
| 峰值存储 | 某一时刻需要保留多少数据 | 不再要求保留完整 $S/P$ |
| I/O 流量 | 整个计算过程读写了多少数据 | 避免全局 $S/P$ 的存取，但仍读取输入块 |
| 计算量 | 执行了多少运算 | Dense pairwise 计算仍是二次量级；反向还会重算 |

没有 $N\times N$ 张量落 HBM，不代表“只计算了 $N$ 个 pair”，也不代表 HBM 流量一定随 $N$ 线性增长。

### 7.2 FLOPs 为什么仍是二次的

在无 mask 的 self-attention 中，仍有 $N^2$ 个 query-key pair。$QK^\top$ 和 $PV$ 都具有 $O(N^2d)$ 的计算量。按一次乘法加一次加法计为 2 FLOPs，两次矩阵乘法合计约 $4N^2d$，还没有计入 softmax 等操作。

Causal attention 可以跳过一部分未来 pair，大约减少一半 pairwise 工作，但渐近量级仍是 $O(N^2d)$。

### 7.3 存储为什么不再需要二次中间矩阵

对完整 attention 调用，Q/K/V/O 各自是 $O(Nd)$；行统计量是 $O(N)$。临时 score/probability tile 与块大小有关，而不是一个始终驻留的全局 $N\times N$ 张量。

所以常说“attention 显存从二次变为线性”，更准确的理解是：去掉了二次规模的 attention 中间状态，在固定 head dimension 下，输入、输出及保存状态随序列长度线性增长。它不是对整个训练进程的显存保证，参数、优化器状态、MLP activation 等仍需要另外计算。

### 7.4 K/V 重复读取，为什么仍然能少搬

下面是**原创的简化逻辑流量估算，不是实测 HBM 流量**。假设：

- 单 head、无 causal mask，$N=4096,d=128$。
- Q-block 行数 $B_r=256$，因此有 16 个 Q blocks。
- 每个 Q block 处理完全部 K/V 才写最终输出。
- 忽略 L2 复用、padding、统计量、转置、寄存器溢出及 dtype 差异。
- 所有流量先以“元素个数”计。

普通路径仅写/读 $S/P$ 就有：

$$
4N^2=67,108,864\text{ 个元素}.
$$

再简化为 Q/K/V 各读一次、O 写一次：

$$
T_{\text{standard}}\approx4N^2+4Nd=69,206,016.
$$

分块路径中，所有 Q blocks 合计读取 $Nd$；每个 Q block 都读取全部 K/V，总计 $2(N/B_r)Nd$；O 写出 $Nd$：

$$
\begin{aligned}
T_{\text{tiled}}
&\approx2Nd+2\frac{N^2d}{B_r}\\
&=1,048,576+16,777,216\\
&=17,825,792.
\end{aligned}
$$

在这个模型里，约是 $3.88\times$ 的流量差异。若都按 2 bytes/元素换算，是约 132 MiB 对 34 MiB。**这不意味着 latency 必然快 $3.88\times$。**

节约的来源不是 K/V 从此只读一次，而是用较小输入的重复访问，替代了完整 score/probability 中间结果的存取。

### 7.5 序列越长，倍数差距会无限增加吗

在上面固定 $B_r,d$ 的模型中，主导项分别是 $4N^2$ 和 $2N^2d/B_r$。因此：

$$
\frac{T_{\text{standard}}}{T_{\text{tiled}}}
\longrightarrow\frac{2B_r}{d}.
$$

本例趋近于 4，而不是随 $N$ 无限增大。序列变长时，绝对节约的元素数可以增大，但倍数是另一个问题。

原始论文给出的两级存储模型还显式引入片上容量 $M$，其中 $M$ 按可容纳的元素数衡量：在其假设范围内，标准 attention 的 HBM 访问量为 $\Theta(Nd+N^2)$，FlashAttention 为 $\Theta(N^2d^2/M)$。不要把这个 I/O 结论误读成计算复杂度变为线性，也不要忽略 $M$ 的适用条件。[FA1 §3.2](https://arxiv.org/html/2205.14135v2#S3.SS2)

### 7.6 真正做 benchmark 时记录什么

至少记录 GPU、软件版本、dtype、batch、head 数、query/key 长度、head dimension、mask、dropout 和实际执行的 backend。完成 warmup，使用能处理 GPU 异步执行的计时方式，分别报告 forward、forward+backward、峰值显存与端到端训练时间。

尤其注意：现代 attention API 可能已经选择融合后端。不能只按函数名就把一个实现叫“普通基线”。本文不提供未实际测量的性能曲线。

<a id="cpu"></a>
### 7.7 CPU 对照：cache blocking、packing 与融合

**CPU 确实有类似优化。共同目标是：数据搬到更近、更快的存储后，多用几次，再换下一块。** 但 CPU 的缓存管理和 GPU 的 shared-memory 编程不是同一套机制，不能简单替换硬件名词。

#### A. 哪些概念对应，哪些不能直接画等号

| 关注点 | 典型 CPU 实现 | 本文讨论的 GPU FlashAttention |
| --- | --- | --- |
| 大容量存储 | 主内存 DRAM | 显存 HBM；HBM 本身也是 DRAM 的一种 |
| 片上数据复用 | L1/L2，部分架构还有共享的末级缓存；寄存器保存微块累积 | 寄存器、shared memory；也会利用硬件缓存 |
| 谁决定缓存驻留 | 常规 load/store 的 cache line 填充与替换主要由硬件管理；软件通过访问顺序、布局、分块影响命中率 | kernel 可以显式安排 shared-memory tile 的装入与复用；寄存器还受编译器分配影响 |
| 分块的约束 | 缓存容量与冲突、寄存器数、地址转换、线程共享资源 | 每个 SM 的寄存器/shared-memory 容量、并行度、同步等 |
| 计算复用 | 小输出块留在寄存器，用 SIMD 向量指令等反复更新 | 使用 SIMT 线程组织、Tensor Core 等执行 tile 运算 |
| 融合的目的 | 少生成、少反复扫描临时数组，改善跨算子的局部性 | 少让大型中间张量落到 HBM，并减少部分 kernel 边界开销 |

这里是角色对照，不是硬件结构一一对应。CPU cache 通常用 SRAM 实现，但它不是 CUDA 风格、可直接按地址分配的 shared memory；GPU 也不是只有软件管理存储。CPU 缓存阻塞和寄存器微块的经典分析见 [Goto 与 van de Geijn 的论文 §4、§6](https://www.cs.utexas.edu/~pingali/CSE392/2011sp/lectures/a12-goto.pdf)。

#### B. CPU 分块为什么有用：先看一个 2×2 输出块

考虑矩阵乘法 $C=AB$。不要一次把一个 $C_{ij}$ 完全算完，再开始下一个；也可以同时累积一个 $2\times2$ 输出块。对某个固定的归约下标 $k$，假设：

$$
A_{i:i+2,k}=[2,3]^\top,\qquad B_{k,j:j+2}=[5,7].
$$

它对输出块的贡献是外积：

$$
\begin{bmatrix}2\\3\end{bmatrix}[5,7]
=\begin{bmatrix}10&14\\15&21\end{bmatrix}.
$$

从数据依赖看，只需要这 4 个输入数，就能更新 4 个输出：2 和 3 各使用两次，5 和 7 也各使用两次。让输出微块保留在寄存器中，再对下一个 $k$ 累加，就能把这份复用落实到执行过程。这个小例子展示的是复用机会，不是保证某个编译器恰好发出 4 次 load，更不是 DRAM 读数测量。

实际高性能 GEMM 还会在外层做更大的 cache blocking，并可能把分散或跨步访问的数据复制到连续的临时布局，这叫 **packing**。多一次复制并不一定更慢：若之后能反复、连续地读取该布局，复制成本就可能被摊薄。寄存器分块、SIMD、缓存分块和 packing 如何组合，可以顺着 [GotoBLAS/BLIS 作者团队的逐步教程](https://github.com/flame/how-to-optimize-gemm/wiki) 看；这里的 $2\times2$ 数字是本教程自拟。

#### C. 如果 CPU 的矩阵乘法已经分块，为什么还需要 FlashAttention 的思路

关键是区分两个优化范围：

| 优化范围 | 能解决什么 | 不会自动解决什么 |
| --- | --- | --- |
| 单个 GEMM 内部的分块 | 高效计算 $QK^\top$ 或 $PV$，复用输入数据 | 若调用者要求返回完整 S/P，仍须产生这些结果 |
| 整段 attention 的分块与融合 | 算完 score tile 就做 softmax 状态更新和输出累积 | 仍需设计高效微内核、数据布局与线程分工 |

例如按三个独立步骤运行 `S = Q @ K.T`、`P = softmax(S)`、`O = P @ V`：即使两个 `@` 都由很好的 BLAS 实现，调用者仍然要求它们之间存在完整 S/P。BLAS 通常不会凭空知道“下一步是 softmax，而且最终只需要 PV”。

Online softmax 提供了跨越这个边界的数学条件：无需等待完整 S/P，当前 tile 就能更新 $m,\ell,\widetilde O$。**CPU 同样可以使用这组递推式；GPU 特有的是如何把它高效映射到具体执行资源，而不是递推式本身。**

CPU 也存在算子融合。比如 oneDNN 的 post-ops API 可以将受支持的后续运算附加到 primitive，以降低内存带宽压力；但这不代表任意一串算子都能自动融合，尤其不能把整行 softmax 当作普通逐元素函数随意拼接。[oneDNN post-ops 文档](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_post_ops.html)

#### D. 一笔具体的 CPU 工作集账单

仍取单 head、$N=4096,d=128$，这次为说明 CPU 工作集，**显式改用 FP32，即 4 bytes/元素**，并选择 $B_r=B_c=64$。这不同于 §7.4 的 2 bytes 与 $B_r=256$ 假设，不能混用两节的数字。

先看显式保存的完整中间矩阵：一个 S 为 $4096^2\times4=64$ MiB，单独的 P 也是 64 MiB。两者同时保留共 128 MiB；若原地覆盖 S，则不是两份同时存在，但仍有完整的大矩阵被扫描。

再看处理一个 tile 时的**简化活跃数据集合**：

| 对象 | Shape | FP32 字节数 |
| --- | --- | ---: |
| 当前 Q tile | $64\times128$ | 32 KiB |
| 当前 K tile | $64\times128$ | 32 KiB |
| 当前 V tile | $64\times128$ | 32 KiB |
| 输出累积 tile | $64\times128$ | 32 KiB |
| Score tile | $64\times64$ | 16 KiB |
| 未归一化权重 tile | $64\times64$ | 16 KiB |
| 合计，不含统计量等 | — | **160 KiB** |

以每元素 $b$ bytes 表示，这份估算是：

$$
W_{\text{tile}}
\approx b\left(2B_rd+2B_cd+2B_rB_c\right).
$$

若 $m,\ell$ 也用 FP32，两者再加 $2\times64\times4=512$ bytes。这只是预算草图：没有计入 packing 缓冲、额外表达式临时数组、线程栈、双缓冲等；某些实现也可能原地复用 S/权重缓冲，减少空间。

这里必须分清三件事：

1. **160 KiB 是单个活跃 tile 集合，不是整个 attention 的总内存。** 完整 Q/K/V/O 此时各为 2 MiB，合计仍有 8 MiB；多线程工作区也可能增加占用。
2. **160 KiB 不意味着一定装进 L1。** 要结合目标 CPU 的每级可用容量、共享线程、冲突和微块划分来设计；容量之和也不是缓存命中的保证。
3. **128 MiB 对 160 KiB 不是速度比，也不是总内存缩减比。** 前者只统计全局 S/P，后者统计另一组局部对象。对比的意义是“不再跨算子保存整个概率空间，而只保留当前处理的数据”。

此外，CPU 写一个临时数组不等于每次都立刻写到 DRAM；读取也可能命中缓存。因此 §7.4 的逻辑元素读写模型不能直接当成 CPU 实际内存流量。要判断性能，需要缓存/带宽等测量以及耗时，而不只是张量 shape。

可运行 [cpu_working_set.py](../examples/cpu_working_set.py) 复算这笔账。脚本不分配大矩阵、不读硬件缓存信息，也不做性能测试；它同时打印 FP32 与 FP64 的预算，避免把本仓库 float64 教学代码与 FP32 算例混淆。

```bash
python examples/cpu_working_set.py
```

#### E. 现有 NumPy 示例为什么可能反而慢

`numpy.matmul` 在适用时会使用优化过的 BLAS。因此，现有 dense 基线的两个大矩阵乘法并不是纯 Python 的朴素三重循环。[NumPy 官方文档](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)

在此基础上，Python 级别的外层分块可能增加循环调度、许多小矩阵乘法调用和临时数组；较小 GEMM 也可能更难发挥底层库的效率。这是在解释可能出现的结果，**本教程没有通过计时声称哪个版本更快**。正确性测试只能说明两种计算方式输出一致，不能证明已经实现了好的 CPU cache 调度。

优化的 CPU attention 并非只有理论可能性。oneDNN 文档明确列出了 CPU 上优化的 SDPA 推理实现，并列明 shape、runtime 与并行条件；这不等于所有 CPU、dtype、训练路径或框架调用都会命中该实现。[oneDNN SDPA 文档](https://uxlfoundation.github.io/oneDNN/dev_guide_graph_sdpa.html)

如果之后补 CPU benchmark，应分别比较“同一 CPU 上的 dense 基线与优化 attention”，不要把“CPU 对 GPU”混成同一个问题。记录 CPU 型号、线程数、BLAS/后端、dtype、shape、mask、线程亲和性与 NUMA 条件；对齐语义后 warmup、多次计时，再讨论收益。

**讲解时可以这样收束：CPU cache blocking 已经体现了‘搬来一块，多用几次’；FlashAttention 把这一思想延伸到整段 attention，并用 online softmax 解决跨块归一化的依赖。**

<a id="backward"></a>
## 8. 没有保存 P，Backward 怎么算

训练需要计算 loss 对 Q/K/V 的梯度。假设来自后续层的梯度是 $G=\partial\mathcal L/\partial O$，下面用 `dO` 表示它。

### 8.1 前向留下什么

Q/K/V 等输入仍需可用；通常还保留 O，以及每个 query 行的 log-sum-exp：

$$
L_i=\log\sum_j e^{s_{ij}}=m_i+\log\ell_i.
$$

如果重新算出一个 score tile，就能恢复对应概率：

$$
P_{ij}=\exp(S_{ij}-L_i).
$$

在前面的无 mask 示例中：

$$
L=\ln4+\ln2=\ln8.
$$

重算位置 3 的 score 为 $\ln4$，得到 $p_3=e^{\ln4-\ln8}=1/2$；位置 4 的 score 为 0，得到 $p_4=1/8$。无需读取一张保存下来的全局概率矩阵。

只额外保存少量统计量，不等于 backward 只需要这些统计量；输入、输出和上游梯度也在计算中发挥作用。重计算与保存状态的背景可对照 [FA1 §3.1 与附录 B](https://arxiv.org/html/2205.14135v2#S3.SS1)。

### 8.2 Softmax 的反向为什么也能分块

由 $O=PV$：

$$
dV=P^\top dO,\qquad dP=dO\,V^\top.
$$

对一行 softmax：

$$
dS_{ij}=P_{ij}\left(dP_{ij}-D_i\right),\qquad
D_i=\sum_kP_{ik}dP_{ik}.
$$

看起来 $D_i$ 又需要完整的一行。关键是它可以从已经有的 O 和 dO 算出来：

$$
\begin{aligned}
D_i
&=\sum_k P_{ik}(dO_i\cdot V_k)\\
&=dO_i\cdot\left(\sum_kP_{ik}V_k\right)\\
&=dO_i\cdot O_i.
\end{aligned}
$$

因此先算每行的标量 $D_i$，然后逐 tile 重构 P、计算 dP 和 dS。最后：

$$
dQ=dS\,K/\sqrt d,\qquad
dK=dS^\top Q/\sqrt d.
$$

各个 tile 的梯度贡献要正确累加到 dQ/dK/dV；“可以分块”不意味着这些 reduction 自动消失。

### 8.3 沿用同一例子，检查一行梯度

选一个简单 loss：$\mathcal L=O_1$，即输出向量的第一个分量。所以 $dO=[1,0]$。

已知 $O=[2,5/4]$：

$$
D=dO\cdot O=2,\qquad dP=dO\,V^\top=[1,0,3,2].
$$

因此：

$$
dS=P\odot(dP-D)
=[-1/4,-1/4,1/2,0].
$$

这行梯度的元素和为 0，与“给整行 scores 加同一个常数不改变 softmax”的性质一致。

进一步得到：

$$
\begin{aligned}
dV&=\begin{bmatrix}1/4&0\\1/8&0\\1/2&0\\1/8&0\end{bmatrix},\\
dK&=\begin{bmatrix}-1/4&0\\-1/4&0\\1/2&0\\0&0\end{bmatrix},\\
dQ&=[3\ln2/(4\sqrt2),0].
\end{aligned}
$$

测试代码会验证这些结果，并对随机小矩阵使用中央有限差分检查梯度。后者不是调用同一套梯度公式相互比较，而是实际扰动 Q/K/V、观察 loss 的变化。

### 8.4 为什么重算可能反而更快

重算不是免费操作，确实增加了运算。但矩阵运算可能高效使用计算单元，而保存、读取巨大的 P 会消耗带宽和显存。

这是“多做部分计算，换取更少 I/O”的权衡，不是“重算总比读取便宜”的普遍定律。收益最终要由具体 shape、硬件和实现验证。

<a id="versions"></a>
## 9. FA2 和 FA3 改进了什么

这一节只建立两代优化的心智模型，不是当前所有版本或支持矩阵的完整目录。

### 9.1 FA2：工作如何分给 GPU

FA2 的重点包括减少非矩阵运算、沿 query sequence 增加 thread-block 并行，以及改进 block 内 warp 分工、减少 shared-memory 通信。长序列配小 batch 时，仅沿 batch 和 head 分配任务可能不足以充分利用 GPU；独立的 query blocks 可以提供更多任务。[FA2 原论文](https://tridao.me/publications/flash2/flash2.pdf)

这里的不同 blocks 是在**一张 GPU 内**调度到 SM 上，不等于 sequence parallelism 必须使用多张 GPU。

还要区分两个容易都被叫作“rescale”的操作：

| 操作 | 是否能统一留到最后 |
| --- | --- |
| 用 $\ell$ 把输出分子归一化成 O | 可以，本文一直保留 $\widetilde O$ |
| 因为 max 改变，给旧贡献乘 $e^{m_{old}-m_{new}}$ | 不能直接省略；本文每次都对齐尺度 |

所以“FA2 不再在循环里做任何 rescale”是不准确的。本文的块 B 中仍然必须出现 $\alpha=1/2$，否则无法得到正确结果。

### 9.2 FA3：让不同硬件单元重叠工作

FA3 针对 Hopper 利用异步 Tensor Core 指令与 TMA 等能力，通过 warp specialization 重叠搬运和计算，也安排矩阵乘法与 softmax 的交错执行。它还探索 FP8 路径及降低量化误差的方法。[FA3 作者说明](https://tridao.me/blog/2024/flash3/)

不要把它简化成“只是异步拷贝”：softmax 的指数计算与矩阵乘法使用不同的执行资源，能否把它们合理重叠，也是重要问题。

一个可以记住的总结：FA1 强调避免巨大中间矩阵的 I/O；FA2 进一步改善工作分配；FA3 利用 Hopper 的异步能力与低精度路径。它们不是三个互不相关的 attention 定义。

<a id="practice"></a>
## 10. 运行代码与自测

在 LLMExp 仓库的 `flashattention/` 目录运行：

```bash
python -m pip install -r requirements.txt
python examples/attention_numpy.py
python -m unittest discover -s tests -v
```

实现约定如下：

| 接口或选项 | 行为 |
| --- | --- |
| `dense_forward` | 显式生成完整 scores/probabilities，用作数学基线 |
| `blockwise_forward` | Q/K/V 分块，并返回 O、LSE 和可选 trace |
| `blockwise_backward` | 使用 O、LSE 重构概率 tile 并累加梯度 |
| `causal=True` | 仅支持 query/key 长度相等、位置从 0 对齐的方阵 causal 场景 |
| `allowed_mask` | 布尔数组；`True` 表示允许访问，不能和某些 API 的 mask 约定混淆 |
| 一行全部被 mask | 零输出、负无穷 LSE、零梯度贡献 |
| dtype | 教学代码统一使用 float64，便于核对数学与有限差分 |

传入一个完整的 `allowed_mask` 数组本身就占 $O(N_qN_k)$ 空间。它用于教学和测试任意可见性；真正要避免这笔空间时，应按 tile 生成结构化 mask。`causal=True` 的路径就是逐 tile 生成的。

代码没有实现 dropout、GQA 调度、FP16/BF16 Tensor Core 运算或高性能 GPU kernel。`trace=True` 会复制状态供查看，应只用于小例子，不属于算法必要存储。

### 10.1 先预测，再运行

1. 把 key block size 改成 1、2、3、4，输出应该变吗？
2. 给每个 score 加同一个常数，为什么输出不变？代码使用极大且彼此接近的 scores 检查稳定性。
3. 如果新块的最大值更小，$\alpha$ 是多少？为什么旧结果不需要换尺度？
4. 如果只 rescale 分母、忘记 rescale 输出分子，本例会怎样？
5. 为什么分块方法可以不返回 P？如果调用方一定要求完整 attention map 呢？

<details>
<summary>展开参考答案</summary>

1. 数学上不变，浮点加法顺序可能带来极小差异。测试使用数值容差而不是逐 bit 相等。
2. 分子分母同乘一个因子会约掉；稳定 softmax 正是利用了这种不变性。
3. $m'=m$，所以 $\alpha=e^0=1$。新块直接换到旧 max 的基准加入。
4. 错误分子是 $[1,1]+[3.5,2]=[4.5,3]$；即使分母正确为 2，也会得到错误的 $[2.25,1.5]$。
5. 调用方只需要 $PV$ 时可以边算边消费 P。若要求输出完整 dense P，输出本身就有 $N_qN_k$ 个元素，无法同时承诺不存这份结果。

</details>

<a id="faq"></a>
## 11. 常见问题

### FlashAttention 等于 linear attention 吗

不等于。本文计算的仍是 dense softmax attention；减少中间存储和 I/O，不代表去掉了二次规模的 query-key 计算。

### Exact attention 是逐 bit 一致吗

不是。这里指没有用稀疏截断、低秩替代等方式改变目标 attention 运算。在浮点数中，加法和 reduction 的顺序不同，舍入误差可能不同。低精度量化路径还有额外误差，需要独立评估。

### 为什么不直接把全部 Q/K/V 放进 SRAM

片上空间有限，而且不只放 Q/K/V，还要容纳 score tile、输出累积、统计量、流水线缓冲等。块越大也不一定越好：它可能增加寄存器或 shared-memory 压力，减少可并行工作的 blocks。

### “只写一次输出”适用于所有版本吗

不是。本文用 Q-block 外层遍历、输出块处理完成后写出的前向结构教学。FA1 原始 Algorithm 1 的 K/V 外层遍历会读写部分输出和统计量。跨版本最稳定的核心是避免全局 $N\times N$ 的 S/P 落 HBM，不是所有张量只读写一次。[FA1 Algorithm 1](https://arxiv.org/html/2205.14135v2#S3.SS1)

### 单 token decode 也是 $N\times N$ 吗

不是。若一次只有一个 query，访问长度为 $N$ 的 KV cache，score shape 是 $1\times N$。它与训练或长 prompt prefill 的 $N\times N$ 场景不同，不能直接套用本文那笔中间矩阵账单。Decode 的优化还要考虑 KV-cache 读取、batch 和并行分工。

### Causal mask 会让第一个 token 的 K/V 更短吗

不会。每个 token 的 K/V 向量维度固定；mask 限制某个 query 可以与哪些 keys 配对。向量内容可能包含前层上下文，但不是把历史 token 的 K/V 拼进当前 token，导致向量越来越长。

### 加了 dropout 怎么办

本文推导和代码不实现 dropout。训练时如果对概率施加 dropout，forward/backward 必须使用一致的随机 mask 和缩放；重计算需要能重现它。不能把“重算未 dropout 的 P”直接当成所有 dropout backward 情况的完整实现。

### 一句话怎样解释 FlashAttention

**把完整 attention 拆成可以立即消费的小块，用可合并的 softmax 统计量保持数学结果，再用重计算避免保存巨大的反向中间状态。**

<a id="references"></a>
## 12. 参考资料

本文是原创教学解释，不是论文逐段翻译。手算数据、梯度例子和简化 I/O 数值由本教程构造；图片由仓库内脚本绘制，未复制参考截图。

1. [Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, 2022](https://arxiv.org/abs/2205.14135)。重点看 §2、§3.1、§3.2 与附录 B。
2. [Milakov & Gimelshein, Online normalizer calculation for softmax, 2018](https://arxiv.org/abs/1805.02867)。理解在线更新 normalizer 的背景。
3. [Dao, FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, 2023](https://tridao.me/publications/flash2/flash2.pdf)。重点看 §3.1 的输出累积写法、§3.2–3.3 的并行分工。
4. [Shah et al., FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision, 2024](https://arxiv.org/abs/2407.08608)。了解 Hopper 上的异步与低精度优化。
5. [Tri Dao：FlashAttention-3 作者说明](https://tridao.me/blog/2024/flash3/)。配合理解 TMA、WGMMA 与 softmax/GEMM 重叠。
6. [FlashAttention 官方代码仓库](https://github.com/Dao-AILab/flash-attention)。查安装和具体后端支持时，以你选择的版本为准。
7. [Goto & van de Geijn, Anatomy of High-Performance Matrix Multiplication, 2008](https://www.cs.utexas.edu/~pingali/CSE392/2011sp/lectures/a12-goto.pdf)。CPU 多级存储、缓存分块、packing 和寄存器微块。
8. [GotoBLAS/BLIS：矩阵乘法逐步优化教程](https://github.com/flame/how-to-optimize-gemm/wiki)。从输出元素复用，到向量化、blocking 与 packing。
9. [oneDNN：Post-ops](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_post_ops.html) 与 [SDPA](https://uxlfoundation.github.io/oneDNN/dev_guide_graph_sdpa.html)。算子融合与优化 CPU attention 的具体例子；平台支持以所用版本为准。
10. [NumPy：matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)。理解 NumPy 矩阵乘法与底层 BLAS 的关系。

本教程聚焦算法原理与 FA2/FA3 的教学性延伸，不声称列举全部后续版本，也没有给出未经实测的加速承诺。
