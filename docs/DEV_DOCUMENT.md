# ZWZ Kernel Lab 开发总纲

> 文档版本：v0.1  
> 最后更新：2026-08-23  
> 当前阶段：文档评审门  
> GPU 证据状态：`GPU Pending`

## 1. 项目定位

**项目名称**：ZWZ Kernel Lab：面向 RTX 4060 的 LLM Decode 算子融合与性能分析

**一句话目标**：围绕 Qwen3 Decode 路径中的高频算子，用 PyTorch Reference、Triton Kernel、数值测试、稳定微基准与 Nsight Compute 建立一条可复现的算子优化证据链。

本项目首先实现 **Fused Add + RMSNorm**，但不预设它一定更快，也不预设它会成为最终简历主角。第一条 Kernel 的任务是证明以下最小闭环可以成立：

```text
明确语义
  → 建立正确性基线
  → 独立实现 Triton Kernel
  → 检查边界与数值
  → 稳定测量
  → GPU Profiling
  → 解释收益或失败原因
```

### 1.1 当前证据状态

| 项目 | 状态 | 说明 |
|---|---|---|
| 开发方案 | 已定义 | 本文档套件 |
| PyTorch Reference | 未实现 | 等文档评审通过后开始 |
| Triton Kernel | 未实现 | 等 Reference 与测试契约固定后开始 |
| RTX 4060 正确性 | `GPU Pending` | 尚无目标机原始结果 |
| RTX 4060 Benchmark | `GPU Pending` | 不存在可发布的延迟或加速比 |
| Nsight Compute | `GPU Pending` | 尚未生成 `.ncu-rep` |
| Qwen3 端到端集成 | 不在 v0.1 范围 | 首条 Kernel 闭环后另行立项 |

## 2. 范围与边界

### 2.1 v0.1 必须完成

- 独立的 FP16 PyTorch Eager Reference。
- 与 Reference 语义一致的 FP16 Triton Add + RMSNorm。
- 非二次幂 Hidden Size 的 Mask。
- Eager、`torch.compile`、Triton 三方正确性与微基准。
- 完整环境清单、原始计时样本、统计结果和稳定性判定。
- `compute-sanitizer` 越界检查。
- 一份 RTX 4060 上的 Nsight Compute 报告及导出数据。

### 2.2 v0.1 明确不做

- BF16、FP32 或混合 dtype 公共接口。
- 反向传播和训练场景。
- 原地修改输入。
- CUDA C++、FlashAttention、INT4、KV Cache 卸载。
- 多 GPU、容器编排、Web 看板。
- Qwen3/nano-vLLM 端到端接入。
- 在没有原始 GPU 数据时发布加速百分比。

## 3. 系统架构与数据流

本项目是本地 GPU 实验仓库，不包含数据库、Web API 或在线服务，因此 Web 模板中的 ER 图、鉴权和接口时序不适用。这里的“系统架构”指实验代码、GPU 执行和证据产物之间的关系。

```text
┌──────────────────────────────────────────────────────────────┐
│                 WSL2 / Python 命令入口                        │
├──────────────────┬───────────────────┬───────────────────────┤
│ pytest 正确性     │ benchmark runner  │ profiling runner      │
└─────────┬────────┴─────────┬─────────┴───────────┬───────────┘
          │                  │                     │
┌─────────▼────────┐ ┌───────▼────────┐  ┌─────────▼──────────┐
│ PyTorch Reference│ │ torch.compile   │  │ Triton Kernel      │
│ FP32 累加/归约    │ │ Inductor 基线   │  │ 一行一个 program   │
└─────────┬────────┘ └───────┬────────┘  └─────────┬──────────┘
          └──────────────────┼─────────────────────┘
                             ▼
                 ┌───────────────────────┐
                 │ RTX 4060 / CUDA Stream│
                 └───────────┬───────────┘
                             ▼
       ┌──────────────────────────────────────────┐
       │ reports/: JSON / CSV / stdout / ncu-rep │
       └─────────────────────┬────────────────────┘
                             ▼
       ┌──────────────────────────────────────────┐
       │ docs/: 结论、限制、开发日志、实验报告    │
       └──────────────────────────────────────────┘
```

### 3.1 单次算子调用的数据流

输入：`x[M,H]`、`residual[M,H]`、`weight[H]`，三者均为连续 CUDA FP16 张量。

```text
x(fp16) ───────┐
               ├─ 转 FP32 后相加 ── sum_fp32 ──────┐
residual(fp16) ┘                   │                │
                                   ├─ 转回 FP16 ────┴─ residual_out
                                   │
                                   ├─ square → reduce mean → rsqrt
                                   │
                                   └─ normalize → 转 FP16 → × weight → normalized
```

输出：`(normalized, residual_out)`，均为 `[M,H]`、CUDA FP16、连续张量。

## 4. 数学与数值语义

对每一行 `m`：

```text
s[m,h] = float32(x[m,h]) + float32(residual[m,h])
residual_out[m,h] = float16(s[m,h])
mean_square[m] = (1 / H) * Σ_h s[m,h]^2
rstd[m] = rsqrt(mean_square[m] + eps)
normalized[m,h] = float16(s[m,h] * rstd[m]) * weight[m,h]
```

其中 `weight[m,h]` 表示一维 `weight[h]` 按行广播。乘权重发生在归一化结果转回 FP16 之后，以匹配当前 nano-vLLM Add + RMSNorm 路径的运算顺序。

默认 `eps=1e-6`。Qwen3-0.6B 官方配置的 `hidden_size=1024`、`rms_norm_eps=1e-6`；其模型配置默认 BF16，但 v0.1 只验收 FP16。参考：[Qwen3-0.6B config.json](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c916fa4defd319b7d4e4da17604ca7338f4d99f5/config.json)。

## 5. 公共接口契约

```python
add_rmsnorm_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]

add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]
```

### 5.1 前置条件

- `x`、`residual` 必须为二维 `[M,H]`。
- `weight` 必须为一维 `[H]`。
- 三者必须位于同一 CUDA device，dtype 均为 `torch.float16`。
- 三者必须连续；不允许 wrapper 暗中调用 `.contiguous()`，以免隐藏复制开销。
- `x.shape == residual.shape`，`weight.shape[0] == H`。
- `M >= 1`，`1 <= H <= 8192`，`eps` 必须为有限正数。

### 5.2 失败行为

| 条件 | 行为 |
|---|---|
| CPU/MPS 输入 | 抛出 `ValueError`，说明仅支持 CUDA |
| 非 FP16 | 抛出 `TypeError`，不得静默转换 |
| 非连续张量 | 抛出 `ValueError`，不得隐式复制 |
| 形状不一致 | 抛出 `ValueError`，显示实际形状 |
| `H > 8192` | 抛出 `ValueError`，说明 v0.1 上限 |
| `eps <= 0` 或非有限值 | 抛出 `ValueError` |

## 6. Triton Kernel 设计

- Grid 为 `(M,)`，一个 program 处理一整行。
- `BLOCK_SIZE = triton.next_power_of_2(H)`。
- `offsets = arange(0, BLOCK_SIZE)`，所有输入 load 与输出 store 使用 `offsets < H` Mask。
- 输入在寄存器中提升为 FP32；平方和使用 `tl.sum` 做行内 Reduction。
- 同一 Kernel 写出 normalized 与 residual，避免物化 FP32 Add 中间张量。
- v0.1 不引入 autotune；固定策略使第一次实验更容易解释。`num_warps` 作为实现常量记录到结果中，若后续调整必须形成独立实验。
- 官方 Triton LayerNorm 教程只作为 Reduction、Mask 和资源上限的学习参考，不复制为本项目实现：[Triton Layer Normalization tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)。

## 7. 目标目录结构

文档评审通过后才创建非文档文件：

```text
zwz-kernel-lab/
├── README.md
├── pyproject.toml
├── kernel_lab/
│   ├── __init__.py
│   ├── references/
│   │   └── add_rmsnorm.py
│   └── kernels/
│       └── add_rmsnorm.py
├── tests/
│   └── test_add_rmsnorm.py
├── benchmarks/
│   ├── bench_add_rmsnorm.py
│   └── profile_add_rmsnorm.py
├── scripts/
│   └── collect_env.py
├── docs/
│   └── 本文档套件
└── reports/
    ├── environments/
    ├── benchmarks/
    ├── memcheck/
    └── profiles/
```

## 8. 开发节点与验收门

| 节点 | 交付物 | 验收条件 | Git 策略 |
|---|---|---|---|
| D0 文档 | 六份 docs 文档 | 链接、术语、状态和边界一致 | 本地提交，不 push |
| D1 工程基线 | pyproject、Reference、环境采集 | Reference 测试与静态检查通过 | 本地提交，不 push |
| D2 Triton Kernel | Kernel、参数校验、24+ Shape 测试 | RTX 4060 正确性与 memcheck 通过 | 本地提交，不 push |
| D3 实验工具 | Benchmark、Profiler runner、数据输出 | 3 provider 原始样本与 ncu 报告完整 | 本地提交，不 push |
| D4 证据分析 | 实验报告与开发日志更新 | 结论可由原始数据复算 | 本地提交，不 push |

当前只执行 D0。D0 提交完成后必须暂停，等待用户评审；不得顺带初始化代码。

## 9. 个人贡献与参考边界

### 9.1 计划由郑文泽负责的内容

- 定义 Add + RMSNorm 的输入输出和数值契约。
- 独立编写 PyTorch Reference 与 Triton Kernel。
- 构建测试矩阵、GPU 计时、稳定性判定和证据归档。
- 在 RTX 4060 上执行并解释 Nsight Compute 结果。
- 根据 Profiling 决定后续主优化对象，而不是预先包装结论。

### 9.2 参考但不冒充自研的内容

- Triton 官方教程：学习 Mask、Reduction、benchmark 组织方式。
- nano-vLLM：观察真实 Qwen3 Decoder 中 Add + RMSNorm 的调用语义。
- FlashInfer、Mini-SGLang：仅在后续阶段研究生产接口、测试和集成结构。
- Qwen3-0.6B：真实模型配置与后续集成载体，不属于本项目实现。

任何直接借鉴的代码片段都必须在文件头或临近实现处注明来源、许可证和修改点。当前阶段没有复制任何第三方 Kernel。

## 10. 风险与处理

| 风险 | 影响 | 处理 |
|---|---|---|
| 当前开发主机不是 NVIDIA GPU 环境 | 无法本地确认 CUDA/Triton | 所有 GPU 项保持 `GPU Pending`，由 WSL2 执行 |
| WSL2 性能计数器未开放 | Nsight Compute 无法采集 | 按环境文档启用权限，失败则标记 `BLOCKED` |
| `torch.compile` 首次编译污染计时 | 产生虚假慢结果 | 单独记录 compile 时间，稳态计时前预热 |
| Laptop GPU 温度/功耗波动 | 重复结果漂移 | 记录遥测，执行 3 trials，应用 5% 稳定性门 |
| 微基准加速不传导端到端 | 简历结论夸大 | 将 Kernel 与模型结果分开，端到端另行验证 |
| Mask 或 Reduction 错误 | 数值错误或越界 | 非二次幂 Shape + compute-sanitizer 双门禁 |

## 11. 完成定义

“48 小时最小闭环完成”必须同时满足：

1. WSL2/RTX 4060 环境清单进入 `reports/`。
2. 正确性测试、异常测试全部通过。
3. 代表性非二次幂 Shape 的 memcheck 无错误。
4. Eager、`torch.compile`、Triton 均有原始样本。
5. 三次 trial 通过稳定性门，或被如实标为 `UNSTABLE`。
6. Nsight Compute 报告、CLI 原始输出和 CSV 可读取。
7. 文档结论能从原始数据复算，且没有无证据加速宣称。

在以上条件全部满足前，项目状态不得写成 `GPU Verified`。
