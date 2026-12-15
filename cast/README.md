# 沐曦原生 BF16 与 FP32 转换

在只有 CPU 版 PyTorch 的推理环境里，原有 ATen 路径无法直接转换沐曦显存中的张量。我给 InfiniOps 增加了 MetaX 原生 Cast，用于权重加载和推理时的精度切换。

- [kernel.cuh](kernel.cuh) 分别按输入和输出步长计算地址。BF16 转 FP32 时把编码移到高 16 位。反向转换按最近偶数舍入，单独处理 NaN。
- [kernel.h](kernel.h) 为 MetaX 注册算子，校验设备、地址对齐、存储跨度和可写位置，支持最多 16 维。在调用方的流上启动内核，空张量直接返回。
- [回归测试补丁](test_cast.patch) 增加连续与带步长张量的往返和边界测试，依赖 InfiniOps 自带的测试工具及可用的设备版 PyTorch。

[个人提交 7c81c03](https://github.com/superme1one/InfiniOps/commit/7c81c0391e5fba35d6d6536d3f1751efeb5b6bbb) 是 InfiniOps #1046 对应的完整改动。这里的两个头文件与提交内容相同，在原仓库中的位置为 `src/native/cuda/metax/ops/cast/`。可直接使用该提交进行构建，无需再应用测试补丁。

当时在非默认流上用 C++ 探针直接调用 `Cast::Call`，14 组测试零不匹配。样本包含全部 65,536 种 BF16 编码以及 265,542 个 FP32 随机值、舍入边界和特殊值。非 NaN 按位比对，NaN 按类别比对。探针结果与这里的 Python 测试分开记录。

九格 7B 的 [混合精度对照](../measurements/accuracy.json) 来自项目中 InfiniCore 与 InfiniLM 的联合适配。转换内核本身不承担整个模型的性能改进。
