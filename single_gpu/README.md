# 沐曦 C550 单卡推理优化

这里收录九格 7B（9G7B_MHA）在沐曦 C550 上使用的 InfiniLM 和 InfiniCore 增量代码。主测负载为 BF16、静态 KV 缓存、单卡 TP1/PP1，每批 16 条输入，每条 2,048 个词元，固定生成 16 个词元。

## 从哪里看起

建议先读 [Causal Softmax 内核](include/softmax_virtual.cuh)。直接改线程数会改变浮点数相加的顺序。这里把原来的 1,024 个逻辑分项分给 128 个物理线程，每个线程处理 8 组。线程先在寄存器里保存指数值，再按原来的顺序合并每个 warp 的部分和。这样既能调整启动规模，又能保留原先的归约顺序。

| 入口 | 改动和适用范围 |
| --- | --- |
| [InfiniCore.patch](InfiniCore.patch) 中的 Causal Softmax | 仅对连续的 BF16 张量 `[448, 2048, 2048]` 启动 128 线程版本。保留 [1,024 线程寄存器版](include/softmax_register.cuh) 和原框架分派。448 来自 16 条输入乘以 28 个头。 |
| [RoPE 分派](include/launch_policy.hpp) | 对满足条件的 BF16、64 位位置索引、28 头、表宽 64 的 NeoX 预填充改用 64 个线程。 |
| [SwiGLU 内核](include/swiglu_rows.cuh) | 处理来自同一打包投影的两段输入，每行跨度为 37,888，每次读写 8 个 BF16 元素。检查地址对齐、步幅和输出重叠后才进入这个分支。 |
| [InfiniLM.patch](InfiniLM.patch) 中的 [长度复用](include/host_lengths.hpp) | 等长批次满足条件时复用主机端已有的长度信息，保留原来的设备张量和同步。 |
| [KV 缓存初始化](include/zero_api.hpp) | 新分配的连续缓存通过当前流上的 `setDeviceMemoryAsync` 直接清零。图录制期间走原实现。 |
| [GateUp 权重布局](include/mlp_policy.hpp) | 模型加载后保存一份转置并连续化的权重，选中 32,768 行、3,584 输入维、37,888 输出维的 GateUp 投影。实验组合使用配置 1。 |
| [末位置投影](include/last_policy.hpp) | 静态缓存且只需要最后一个位置时，按序列取末行再做词表投影。请求全部位置或偏移量不符时回到原实现。 |

## 主机验证

在当前目录执行 `python -B check_host.py`。Python 标准库即可检查补丁引用、归约顺序、因果掩码边界、向量访存覆盖和末位置索引。发现 g++ 或 clang++ 时，还会编译并运行 [5 个原始 C++17 测试](tests/)，也可以用 `CXX` 指定编译器路径。缺少编译器时这 5 项显示为跳过。主机测试不测 GPU 数值或时延。

## 对照原框架

实验使用 InfiniLM v0.2.9 目录中的源码和当时的 InfiniCore 快照。两份补丁均相对于各自的仓库根目录。整理时把绝对包含路径改回相对路径，将内嵌内核单独放在 [include](include/) 中，保留原始分派条件。可用 [base_sha256.json](base_sha256.json) 核对修改前的 7 个源文件，哈希按 LF 换行计算。

准备好匹配的源码后，在本目录运行以下只读检查。环境变量 `LM_SRC` 和 `CORE_SRC` 分别指向两份源码根目录。

```sh
git -C "$LM_SRC" apply --check "$PWD/InfiniLM.patch"
git -C "$CORE_SRC" apply --check "$PWD/InfiniCore.patch"
```

要在对应源码上构建，先在工作副本应用两份补丁，将本目录的 `include` 加入 C++ 和 MXMACA 编译器的头文件搜索路径。编译 InfiniLM 时使用 `-DIV_HOST_LENGTHS=1 -DIV_MLP_PROFILE=1`。原测量使用 `pre_transpose=True`，模型配置中启用 `iv_static_last_logits`。包内只包含增量代码和主机测试，GPU 复测还需要匹配的框架、工具链和权重。重新整理后的补丁已在对应的七个原文件上逐一应用并核对内容，尚未重新编译 GPU 版本。
