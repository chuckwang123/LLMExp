# 发布前检查

本教程位于 LLMExp 的 `flashattention/` 目录。以下清单用于后续维护和再发布。

- 以本目录的 `README.md` 为入口，保留 `docs/`、`assets/`、`examples/`、`tests/` 的相对位置。正文引用 `../assets/*.svg`，移动文件时需同步更新链接。
- 在 `flashattention/` 目录运行 `python -m unittest discover -s tests -v`，确认全部测试通过。
- 在 GitHub 预览正文的数学公式、图片和目录锚点。公式使用 `$...$` 与 `$$...$$`。
- 如需加入已有仓库，先查看它的 `AGENTS.md`、贡献规范与许可证，避免覆盖同名文件。
- 当前没有附加 LICENSE。请选择你希望授予的代码及文档许可，必要时分开说明；不要把引用论文或他人的参考截图重新标成自己的开源素材。
- 原有三组图由 `assets/build_figures.py` 绘制；新增的数据搬运对照图以 `assets/normal-vs-flashattention-dataflow.svg` 和同名 PNG 提供，不由该脚本生成。图均为原创示意图，未复制参考截图；对照图标明了未融合基线、Q-block 外层前向流程与省略范围。论文结论在正文有来源，原创数值例子和简化 I/O 估算分别标注。
- 不要将 NumPy 教学例子的耗时当作 GPU benchmark；若增加性能结果，请附 GPU、dtype、shape、软件版本、实际 backend、warmup 和计时方法。
- CPU 工作集算例也不是 cache 命中率或内存峰值测量。若补 CPU 性能测试，另记 CPU 型号、线程数、BLAS/后端和 NUMA/亲和性条件；不要混淆“同硬件算法对比”与“CPU 对 GPU 硬件对比”。
- 若后续补充新的 FlashAttention 版本，单列出处与核验日期，避免把后续版本的 kernel 行为反推为 FA1 的原始实现。
