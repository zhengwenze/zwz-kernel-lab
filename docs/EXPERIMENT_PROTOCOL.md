# Fused Add + RMSNorm 实验协议

> 协议版本：v0.1  
> 目标设备：NVIDIA GeForce RTX 4060 Laptop GPU 8GB（以环境采集结果为准）  
> 当前状态：`GPU Pending`

## 1. 实验问题

在固定 FP16 输入、固定 Shape、固定软件环境和固定测量方法的条件下，单 Kernel 的 Fused Add + RMSNorm 相比 PyTorch Eager 与 `torch.compile`：

1. 是否保持约定的数值语义？
2. 是否减少中间张量和 Kernel Launch？
3. 稳态 P50/P95 GPU 延迟是否更低？
4. 性能受 Launch、访存、Occupancy 还是 Reduction 限制？

本协议允许结果为“没有加速”。没有加速不是实验失败；无法复现、数值错误或证据缺失才是失败。

## 2. 假设

- **H1（融合假设）**：Triton 将 Add、平方归约、`rsqrt`、归一化和权重乘法放进一个 Kernel，可减少 Eager 的中间张量和 Launch。
- **H2（低负载限制）**：Decode 小 `M` 下，Launch 开销和 GPU 利用率不足可能限制收益。
- **H3（编译基线）**：`torch.compile` 可能已经完成部分或全部融合，因此 Triton 不一定显著胜出。
- **H0**：在 RTX 4060 和本协议 Shape 下，Triton 相比最优基线没有稳定优势。

在运行前不得删除 H0，也不得根据单次最好结果改变指标。

## 3. 固定变量

每次正式运行必须固定并记录：

- Git commit、工作区 dirty 状态。
- Windows、WSL2、Linux Kernel 版本。
- GPU 完整名称、显存、VBIOS（若可得）、Driver。
- Python、PyTorch、PyTorch CUDA runtime、Triton、CUDA Toolkit、Nsight Compute。
- CUDA device index、随机种子、dtype、`eps`。
- provider、Shape、warmup、repetitions、trials。
- Kernel launch 配置，包括 `BLOCK_SIZE`、`num_warps`。
- 测试前后温度、功耗、时钟、P-State 和显存占用（以 `nvidia-smi` 可提供字段为准）。

若任何必填项缺失，结果状态为 `INCOMPLETE`，不得用于性能结论。

## 4. 实验对象

### 4.1 Provider

| provider | 定义 | 编译时间是否计入稳态延迟 |
|---|---|---|
| `eager` | PyTorch Reference 直接执行 | 不适用 |
| `compile` | `torch.compile(reference, fullgraph=True)` | 否，单独记录 |
| `triton` | 自研 Triton Add + RMSNorm | 首次 JIT 不计入，单独预热 |

三者必须使用同一组输入值，不允许为某个 provider 改变 dtype、Shape 或 `eps`。

### 4.2 正确性 Shape

笛卡尔积共 24 组：

```text
M = [1, 2, 4, 8, 16, 32]
H = [768, 1024, 1536, 3584]
dtype = float16
eps = 1e-6
seed = 20260823
```

`768`、`1536`、`3584` 用于强制验证非二次幂 Mask；`1024` 对应 Qwen3-0.6B hidden size。

### 4.3 Benchmark Shape

笛卡尔积共 20 组：

```text
M = [1, 8, 32, 128]
H = [768, 1024, 1536, 3584, 4096]
```

其中 `M=1,H=1024` 代表极小 Decode 工作量；`M=32,H=1024` 是首份 Nsight Compute 报告的固定 Shape。

## 5. 正确性协议

### 5.1 随机输入

- 使用单独的 `torch.Generator(device="cuda")` 和固定种子。
- `x`、`residual` 使用标准正态分布后转 FP16。
- `weight` 使用以 1 为中心的小扰动，避免全 1 掩盖乘权重错误。
- 每个 test case 重新初始化输入，Reference 与 Triton 使用 clone 后的同值张量。

### 5.2 比较标准

| 输出 | Reference | 判定 |
|---|---|---|
| `residual_out` | FP32 相加后转 FP16 | `torch.testing.assert_close`，`atol=0, rtol=0`；若硬件舍入导致差异，必须先定位，不得直接放宽 |
| `normalized` | 约定运算顺序的 PyTorch 实现 | `atol=2e-3, rtol=2e-3` |

所有输出还必须满足：Shape、dtype、device、连续性正确且全部为有限值。

### 5.3 特殊与失败用例

- `x=residual=0`，确认没有除零或 NaN。
- 非连续切片输入必须抛出异常。
- CPU 输入、FP32/BF16 输入必须抛出异常。
- `x/residual/weight` device、dtype、Shape 不一致必须抛出异常。
- `H=0`、`H=8193`、非二维输入、`eps<=0`、`eps=nan/inf` 必须抛出异常。
- 正确性未通过时，Benchmark 和 Profiling 必须停止。

### 5.4 越界检查

固定执行：

```text
compute-sanitizer --tool memcheck \
  python benchmarks/profile_add_rmsnorm.py \
  --provider triton --rows 7 --hidden-size 1536 --warmup 2 --profile-once
```

验收要求：进程退出码为 0，`ERROR SUMMARY: 0 errors`，stdout/stderr 保存至 `reports/memcheck/`。若工具不可用，状态为 `BLOCKED`，不能用普通 pytest 代替越界证据。

## 6. 计时协议

### 6.1 预热与编译

- 每个 `(provider,M,H)` 在正式计时前执行 100 次 warmup。
- `compile` 第一次调用的 wall-clock 时间单独记录为 `compile_time_ms`。
- Triton 首次 JIT 时间不进入稳态样本；JIT 是否命中缓存写入环境信息。
- Warmup 后执行 `torch.cuda.synchronize()`，再进入正式样本。

### 6.2 正式样本

- 每个组合执行 3 个 trial。
- 每个 trial 采集 200 个独立 CUDA Event elapsed-time 样本。
- start/end Event 记录在当前 stream；所有 Event 入队后统一同步，再读取毫秒值。
- provider 顺序按 trial 轮换，避免总是让同一 provider 处于更冷或更热的 GPU 状态。
- 不使用 Python `time.time()` 作为 GPU Kernel 延迟。

### 6.3 统计量

每个 trial 输出：

- 原始 `samples_ms[200]`。
- `min_ms`、`max_ms`、`mean_ms`、`std_ms`。
- `p50_ms`、`p95_ms`。
- 变异系数 `cv = std / mean`。

组合级输出三次 trial 的 P50 中位数，以及：

```text
p50_spread_ratio = (max(trial_p50) - min(trial_p50)) / median(trial_p50)
```

当 `p50_spread_ratio > 0.05` 时，该组合为 `UNSTABLE`。

## 7. 有效带宽与加速比

对 FP16 融合 Kernel，逻辑数据量定义为：

```text
x read             M × H × 2 bytes
residual read      M × H × 2 bytes
weight read        M × H × 2 bytes  # 按每行逻辑广播读取计
normalized write   M × H × 2 bytes
residual write     M × H × 2 bytes
total              5 × M × H × 2 bytes
```

```text
effective_GBps = logical_bytes / (latency_ms × 1e-3) / 1e9
speedup_vs_eager = eager_p50_ms / triton_p50_ms
speedup_vs_compile = compile_p50_ms / triton_p50_ms
```

有效带宽是统一比较口径，不代表真实 DRAM 流量；Cache 命中、实际事务和 Memory Throughput 只使用 Nsight Compute 解释。

只有两个参与比较的 provider 都为 `VALID` 时才能输出加速比。`UNSTABLE`、`INCOMPLETE`、`INVALID`、`BLOCKED` 或 `GPU Pending` 状态均不得生成 headline speedup。

## 8. Nsight Compute 协议

- 固定 Shape：`M=32,H=1024,dtype=fp16,eps=1e-6`。
- runner 在 Profiler API 开启前完成输入创建、Triton JIT 和 10 次预热。
- Profiler API 区间内只调用一次目标 Kernel。
- 固定 Section：`SpeedOfLight`、`MemoryWorkloadAnalysis`、`LaunchStats`、`Occupancy`。
- 保存 `.ncu-rep`、CLI 文本、Raw CSV、命令、退出码和文件 SHA256。
- 不用 `--set full` 替代固定 Section，避免报告巨大和无关采集。

需回答的问题：

1. Kernel duration 与微基准是否同量级？
2. DRAM/L2 吞吐是否接近设备上限？
3. Achieved Occupancy 与理论 Occupancy 差异多大？
4. Registers、warps、block/grid 是否限制并发？
5. 小 `M` 是否表现为网格不足而非单行计算慢？

## 9. 结果状态机

| 状态 | 含义 |
|---|---|
| `GPU Pending` | 尚未在目标 GPU 执行 |
| `INCOMPLETE` | 缺环境、样本或产物 |
| `INVALID` | 正确性、协议或数据校验失败 |
| `UNSTABLE` | 正确但重复测量超过 5% 稳定性门 |
| `BLOCKED` | 权限、工具或环境阻止继续 |
| `VALID` | 正确性、完整性和稳定性均通过 |

只有 `VALID` 可进入性能结论。`VALID` 不等于“更快”，它只表示实验可解释。

## 10. 固定执行顺序

1. 采集环境与 Git 状态。
2. 检查 GPU 空闲状态和温度。
3. 运行全部 pytest。
4. 运行 compute-sanitizer。
5. 运行 3-provider Benchmark。
6. 采集 Benchmark 后 GPU 状态。
7. 运行 Nsight Compute。
8. 导出 CSV、计算 SHA256、检查产物完整性。
9. 同步整个 `reports/`，再更新实验结论。

任一步失败都要保留 stdout/stderr，不得只保留截图或手工摘录。

## 11. 结果失效条件

出现任一情况即不得发布加速结论：

- 测试或 memcheck 未通过。
- warmup/repetition/trial 数量不符合协议。
- 只保留汇总，没有原始样本。
- provider 使用了不同输入、dtype、Shape 或同步方式。
- 编译时间混入某一 provider 的稳态延迟。
- 运行期间有其他明显 GPU 负载，或 GPU 遥测缺失。
- 工作区 dirty 但未记录 diff。
- 手工删除异常值，或只选择最快 trial。
- 把逻辑有效带宽写成 Nsight 的实际 DRAM Throughput。
