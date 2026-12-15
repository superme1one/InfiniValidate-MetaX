# InfiniValidate-MetaX

这是我在沐曦 C550 上做类 CUDA 框架适配和九格 7B 推理优化时写的代码、补丁与测试。实验环境为飞腾 ARM64、麒麟 V10、MACA 3.8，模型为 9G7B_MHA。这里保留了与沐曦相关的改动，省去了原框架副本、运行库、模型、数据集和机器配置。

## 从一个精度问题开始

迁移后，用相同提示词做贪心解码，生成的 16 个 token 中有 3 个与参考不同。推理环境只有 CPU 版 PyTorch，原有设备端精度转换依赖 ATen。我为此实现了原生 BF16 和 FP32 双向转换，随后把 QK 矩阵乘和因果 Softmax 改用 FP32 计算，再把注意力概率转回 BF16 与 V 相乘。

固定输入并在每轮前重置缓存，连续 3 轮均与参考逐 token 一致。MMLU 60 题子集从 34 题正确恢复到 37 题。混合精度下，词表分数的均方根误差从 0.424408 降到 0.153738，仍高于 0.05。继续对比 28 层中间输出，确认误差在主干中累积。单独启用全 FP32 计算后，误差降至 0.0000488。

[个人代码提交 7c81c03](https://github.com/superme1one/InfiniOps/commit/7c81c0391e5fba35d6d6536d3f1751efeb5b6bbb) 对应 InfiniOps #1046。提交包含原生 Cast 和测试，整模型数据来自另一次框架联合适配。

## 代码导航

| 工作 | 实现与验证 |
| --- | --- |
| [原生 Cast](cast/) | [舍入与步长计算](cast/kernel.cuh)、[MetaX 设备接入](cast/kernel.h)、[回归测试](cast/test_cast.patch)。C++ 探针在非默认流上验证 14 组用例，零不匹配。 |
| [框架功能](validation/) | [Div / Reduce](validation/infinicore/src/infiniop/ops/)、[事件查询与 GEMM](validation/infinicore/runtime-gemm.patch)、[数值探针](validation/probes/tensor_kernels.maca)、[mcDNN 卷积与 mcBLAS 精度](validation/infinitensor/metax-fp32.patch)。 |
| [模型和训练验证](validation/probes/) | [生成一致性](validation/probes/portable_token_gate.py)、[梯度及优化器数值对照](validation/probes/check_native_training.py)、[逐层误差](measurements/layer_errors.csv)。这部分提供测试和测量记录，完整注意力补丁与 AdamW 训练库需另备。 |
| [单卡优化](single_gpu/) | [KV 缓存、GateUp 和末位置投影](single_gpu/InfiniLM.patch)、[保序 Softmax](single_gpu/include/softmax_virtual.cuh)、[SwiGLU](single_gpu/include/swiglu_rows.cuh)、[RoPE](single_gpu/include/launch_policy.hpp)。 |
| [双卡 MLP](dual_gpu/) | [mcBLAS 与跨卡复制](dual_gpu/pair_model.hpp)、[按行划分策略](dual_gpu/pair_policy.hpp)、[测试](dual_gpu/test_model_partition.py)。 |
| [实测与复算](measurements/) | [原始计时逻辑](measurements/perf_token_timing.py)、[MACA 活动分析](measurements/analysis.py)、[18 次正式计时](measurements/c550_requests.csv)、[功能回归 61 项](measurements/functional_v2.csv)。 |

## 长输入推理实测

单卡 BF16，批量 16，每条输入 2,048 个 token、生成 16 个。两版交替运行 3 轮，每轮各预热 2 次、测量 3 次。整批耗时从输入 token 就绪到最后一批输出返回 CPU 并同步，含新建缓存，排除模型加载、分词和排队。生成结果均与原参考一致。

| 指标 | 基线 | 组合优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 首 token 时延 | 6,115.75 ms | 2,884.74 ms | 缩短 52.83% |
| 后续每 token 用时 | 48.62 ms | 43.57 ms | 缩短 10.38% |
| 整批耗时 | 6,838.21 ms | 3,538.27 ms | 缩短 48.26% |
| 输出吞吐 | 38.20 token/s | 72.33 token/s | 提高 89.34% |

**单独改 Softmax 时**，我发现直接把线程块从 1,024 缩到 128，算子抽测能过，16 道生成题却少答对 1 道。后来让 128 个线程分 8 轮处理原来的 1,024 路部分和，保留浮点归约顺序。整批耗时从 3,961.56 降到 3,540.20 ms，缩短 10.64%。另测 16 道 C-Eval，两版词表分数全部一致。

**双卡对照时**，把预填充阶段 28 层 MLP 的 token 行分给两张 C550，解码沿用单卡。相对已优化的单卡，整批耗时从 3,520.83 降到 2,926.82 ms，缩短 16.87%。辅助卡额外保存约 10.62 GiB 权重。各组对照使用自己的基线，降幅不能相加。

## 本地复核

在仓库根目录执行以下命令。前两行使用 Python 标准库，第三行在有 C++17 编译器时还会运行 5 个 C++ 测试。

```sh
python -B measurements/replay.py
python -B -m unittest discover -s dual_gpu -p "test_*.py" -v
python -B single_gpu/check_host.py
```

[测量说明](measurements/README.md) 给出各列含义和统计方法。上述命令复算已有记录并检查实现约束。重新跑 GPU 测试需要匹配版本的 InfiniLM、InfiniCore、MACA 工具链和模型。设备端实验完成于 2026 年 10 至 11 月，公开时仅整理代码与可分享的测量字段。
