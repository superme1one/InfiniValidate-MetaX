# 双卡分担九格 7B 的 MLP 预填充

九格 7B 的一次预填充有 16 × 2,048 行。每行经过 GateUp、SwiGLU 和 Down 时都能独立计算，所以可以让第二张 C550 接手部分行。解码和不满足条件的调用继续使用原来的实现。实验只覆盖静态批次、BF16、隐藏维度 3,584、中间维度 18,944、TP1 / PP1、无偏置、未录制计算图的指定负载。

## 核心代码

- [pair_model.hpp](pair_model.hpp) 管理两张卡的流、mcBLAS 句柄、跨卡访问和工作区。主卡保留输入的前半部分，另一部分用 `mcMemcpyPeerAsync` 送往辅助卡，结果按原位置写回。28 层权重在辅助卡上额外占用 10.62 GiB，工作区另计。
- [pair_policy.hpp](pair_policy.hpp) 检查启用条件、层序及清理顺序。最初两边各算 16,384 行，后来改为主卡 17,408 行，辅助卡 15,360 行，让辅助卡少处理一部分计算，给数据传输留时间。
- [模型接入补丁](InfiniLM.patch) 加在 [单卡补丁](../single_gpu/InfiniLM.patch) 之后。使用单卡 GateUp 的权重布局，原始源文件来自项目的 InfiniLM v0.2.9 工作副本。补丁可通过 `git apply --check` 在对应版本上核对。
- [向量化 SwiGLU](exact_vector_kernel.cuh) 和 [导出入口](chain_wrapper_tail.maca) 依赖实验版 InfiniCore 的 BF16 类型、sigmoid、MACA 内核宏和运行库。它们需要在原框架的翻译单元内编译成带 `iv_chain_swiglu` 符号的共享库。

## 运行条件

保留两张可互访的设备，逻辑 0 为主卡。构建时将本目录与单卡 include 目录放到头文件搜索路径。启用 `IV_PAIR_MLP=1` 后，在加载对应的框架扩展时按原驱动程序的顺序调用 `iv_pair_open`、执行前向、`iv_pair_check`、`iv_pair_close`，检查返回码。默认不启用该路径。

公开版本把实验机器上的三个固定库路径和两个 PCI 总线号改成了显式环境变量。请提供 `IV_MCRUNTIME_SO`、`IV_MCBLAS_SO` 和 `IV_CHAIN_SO` 的可信绝对路径，`IV_PRIMARY_PCI` 与 `IV_PEER_PCI` 填写 MACA 返回的对应设备总线号。接口会核对动态符号来源和设备身份。

## 主机复核

在本目录执行 `python -B -m unittest -v test_model_partition`。四项测试检查两个版本的行数、缓冲区大小、分区改动的可逆性及不匹配输入的拒绝。`accepted_pair_*.hpp` 是等分版本，`source_proof.json` 中的摘要对应脱敏后的等分源码。另可用 C++17 编译并执行 `pair_policy_test.cpp`，通过模拟 API 验证错误清理顺序。

[三轮计时](../measurements/dual_gpu.csv) 对应两项独立实验。单卡改双卡均分时，整批请求耗时由 3,520.83 降至 2,926.82 ms。另一次双卡对照中，重新分配行数后由 2,927.64 降至 2,863.46 ms。两组实验各自检查 16 道题，预测和全词表分数都与各自对照一致。
