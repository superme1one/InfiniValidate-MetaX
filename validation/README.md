# 沐曦 C550 算子适配与数值验证

这组代码来自 2026 年 11 月的跨平台迁移实验。实验在麒麟 V10 ARM64 上运行，使用沐曦 C550、MACA 3.8.0.23、InfiniCore 和 InfiniLM v0.2.9 的项目适配版。以下结果来自当时的设备测试。

## 后端实现

| 代码 | 解决的问题 |
| --- | --- |
| [Div](infinicore/src/infiniop/ops/div/metax/div_metax.maca) 和 [除法运算](infinicore/src/infiniop/ops/div/cuda/kernel.cuh) | 接入 MetaX 的逐元素算子接口，检查形状、数据类型和工作区。FP16、BF16 输入先转成 FP32 做除法，再转回原类型。 |
| [Reduce](infinicore/src/infiniop/ops/reduce/metax/reduce_metax.maca) | 根据归约轴、形状和步长定位元素，支持多轴求和与均值。每个线程块使用 256 个线程，在共享内存中以 FP32 累加 FP16 或 FP32 输入。 |
| [算子注册](infinicore/metax-dispatch.patch) | 为创建描述符、查询工作区、执行和销毁描述符四个入口增加 MetaX 分支。 |
| [事件查询与 GEMM](infinicore/runtime-gemm.patch) | 将事件完成和未就绪两种状态写回调用方。FP32 GEMM 默认走严格精度路径，可设 `INFINICORE_METAX_GEMM_PRECISION=tf32` 做同输入对照。在输出形状为 17 × 19 的测试中，最大绝对误差从约 2.78 × 10⁻⁴ 降至 0。 |
| [InfiniTensor 卷积与矩阵乘](infinitensor/metax-fp32.patch) | 经 MACA 的 CUDA 兼容层调用 mcDNN 和 mcBLAS，按可用工作区筛选卷积算法，指定 FMA 卷积和严格 FP32 矩阵乘。ResNet50 在 1 万张 ImageNetV2 图片上的输出均满足数值容差，Top-1 和 Top-5 集合与 CPU 参考一致。 |

InfiniCore 的实现沿用原源码树相对路径。算子注册补丁从实验版的两个 `operator.cc` 中单独提取了 `ENABLE_METAX_API` 代码块，依赖同期的 Div、Reduce 公共接口和描述符定义。事件与 GEMM 补丁对应迁移前的 MetaX 后端。InfiniTensor 补丁对应实验分支的 CUDA 源码，依赖 cu-bridge、mcBLAS、mcDNN 和 `INFINI_METAX` 编译宏。集成前在各自源码根目录执行 `git apply --check <补丁文件>` 核对版本。这里省略了公共框架和机器相关的构建配置。

## 验证代码

- [独立 MACA 内核探针](probes/tensor_kernels.maca) 用 mxcc 和 C++17 编译，链接 MACA 运行时。运行时传入 `--div`、`--reduce` 或 `--all`。当时 5 个除法、6 个归约用例全部通过，覆盖非连续输入、特殊值和非对齐长度。这些用例直接启动探针内核，框架分派需要另测。
- [张量视图测试](probes/tensor_view.cc) 依赖 InfiniCore C++ 接口，运行时传入 `--metax`。测试对照切片后的主机和设备数据，并检查多轴切片及越界拒绝。
- [原生训练数值对照](probes/check_native_training.py) 依赖 NumPy 和实验版的 `infinicore.autograd`、`infinicore.optim`。使用 `python probes/check_native_training.py results.json` 运行。它用中心差分验证梯度，用 NumPy 对照 SGD 和 AdamW 的 20 步更新，再检查小型网络的 100 步训练。这里提供的是测试脚本，训练库需单独安装。
- [跨后端 token 对照](probes/portable_token_gate.py) 是实验用验证器的策略扩展。[完整的 v2 验证器](probes/model_exact_token_gate.py) 在同目录中，两个框架的默认路径改为相对路径。传入 `--identity-policy cross_backend_exact_output_v1 --compare --device metax`，再按 `--help` 指定模型、原始提示词、冻结参考和结果路径。两端的实现哈希分别记录，模型、输入与生成参数必须一致。九格 7B 在固定输入下连续生成 3 次，每次 16 个 token 均与参考一致。

运行 Python 校验时请保留断言。模型、参考数据和编译产物由实验环境提供。
