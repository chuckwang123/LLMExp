# 策略梯度实验室

双击 policy-gradient.html 即可用浏览器打开。网页完全离线，无需安装、服务器或联网；外部参考链接需联网。

建议顺序：阅读目标约定 → 切换六种方法 → 修改三步轨迹 → 对比梯度权重 → 查看 PyTorch 示例。

网页内可下载同一份 Python 示例，也可直接使用附带的 policy_gradient_demo.py。

运行示例：

```sh
python -m pip install torch
python policy_gradient_demo.py --method 6 --episodes 300
```

--method 接受 1–6。代码使用三步玩具环境，不需要 Gym。

验证：HTML 内 JavaScript 的六种视图与权重计算已检查，包含 gamma=0、0.9、1、负优势与重置逻辑；Python 已通过语法检查。当前制作环境没有 torch，未实际运行训练。浏览器预览连接超时，未完成视觉验收。

六项是可组合的梯度权重与估计方式，不是互斥算法。网页区分起点折扣目标、完整轨迹回报权重、真值与估计值、stopgrad，以及 MC/TD 目标。
