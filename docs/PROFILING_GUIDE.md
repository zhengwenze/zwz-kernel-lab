# Fused Add + RMSNorm Profiling 指南

> 文档版本：v0.1  
> 工具：NVIDIA Nsight Compute CLI (`ncu`)  
> 当前报告状态：`GPU Pending`

## 1. Profiling 目标

微基准回答“用了多久”，Profiler 回答“时间花在哪里、为什么”。首份报告固定分析 `M=32,H=1024,FP16,eps=1e-6` 的 Triton Kernel。

必须回答：

- 单次 Kernel duration。
- Grid/block/warp 配置和寄存器占用。
- Achieved 与 theoretical occupancy。
- Compute 与 Memory throughput 的相对利用率。
- DRAM、L2 与 memory instruction 的瓶颈迹象。
- 当前 Shape 是否因 grid 太小无法填满 RTX 4060。

## 2. 前置门禁

以下全部通过后才运行 ncu：

- 环境 manifest 已采集。
- `torch.cuda.is_available()` 为 True。
- 全部 pytest 通过且 GPU 用例没有 skip。
- `compute-sanitizer` 报告 `ERROR SUMMARY: 0 errors`。
- `ncu --version`、`ncu --list-sections` 成功。
- Windows 已允许访问 GPU Performance Counters。
- GPU 无其他明显负载。

任何门禁失败都保留输出并标记 `BLOCKED/INVALID`，不继续采集一个看似漂亮的报告。

## 3. Profile runner 契约

代码阶段的 `benchmarks/profile_add_rmsnorm.py` 必须：

1. 解析 provider、rows、hidden-size、warmup 和 `--profile-once`。
2. 创建固定种子输入并先与 Reference 比较。
3. 在 Profiler API 区间外完成 Triton JIT 和 warmup。
4. 调用 `torch.cuda.synchronize()`。
5. 使用 `torch.cuda.profiler.start()` 开启区间。
6. 只执行一次目标 Kernel。
7. 同步后调用 `torch.cuda.profiler.stop()`。
8. 失败时返回非零退出码。

这样 `ncu --profile-from-start off` 只采集明确标出的目标调用，避免把 JIT、输入创建和 warmup Kernel 混入报告。

## 4. 固定采集命令

由代码阶段的 shell wrapper 生成 run-id 和目录，核心命令固定为：

```bash
ncu \
  --profile-from-start off \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section LaunchStats \
  --section Occupancy \
  --check-exit-code yes \
  --export reports/profiles/<run-id>/add-rmsnorm-m32-h1024 \
  python benchmarks/profile_add_rmsnorm.py \
    --provider triton \
    --rows 32 \
    --hidden-size 1024 \
    --warmup 10 \
    --profile-once
```

预期二进制报告：

```text
reports/profiles/<run-id>/add-rmsnorm-m32-h1024.ncu-rep
```

若文件已存在，创建新的 run-id，不使用 `--force-overwrite` 覆盖原始证据。

## 5. 导出文本与 CSV

```bash
ncu --import reports/profiles/<run-id>/add-rmsnorm-m32-h1024.ncu-rep \
  --page details \
  > reports/profiles/<run-id>/add-rmsnorm-m32-h1024.details.txt

ncu --import reports/profiles/<run-id>/add-rmsnorm-m32-h1024.ncu-rep \
  --page raw --csv \
  > reports/profiles/<run-id>/add-rmsnorm-m32-h1024.raw.csv

sha256sum reports/profiles/<run-id>/* \
  > reports/profiles/<run-id>/checksums.sha256
```

官方 CLI 支持以 `--export` 保存报告、用 `--import` 重新读取并选择 Details/Raw 页面：[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。

## 6. Section 与解读

### 6.1 SpeedOfLight

关注 Compute Throughput 与 Memory Throughput 相对峰值：

- Memory 高、Compute 低：更像访存受限。
- Compute 高、Memory 低：Reduction/指令流水线可能更关键。
- 两者都低：先检查 grid 规模、Launch 开销、依赖链和占用率，不能直接说“GPU 很空”。

### 6.2 MemoryWorkloadAnalysis

记录：

- DRAM throughput 与峰值百分比。
- L1/L2 hit rate 与吞吐。
- Global load/store 事务。
- Mem Busy、Max Bandwidth、Mem Pipes Busy 中的限制信号。

逻辑有效带宽不能替代这里的真实硬件计数器。

### 6.3 LaunchStats

记录：

- Grid size、block size、warps/block。
- Registers/thread、shared memory/block。
- Waves per SM 或等价字段。

`M=32` 时 grid 只有 32 个 program，可能不足以长期占满 RTX 4060。必须结合 SM 数量和 Waves 判断，不能只看单个百分比。

### 6.4 Occupancy

记录 theoretical occupancy、achieved occupancy 及限制来源。较高 occupancy 不自动等于更快；较低 occupancy 需要结合寄存器、block 数和 latency hiding 分析。NVIDIA 对这些 Section 的正式定义见 [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。

## 7. 分析顺序

1. 确认报告中只有目标 Triton Kernel。
2. 对比 ncu duration 与 Benchmark P50 是否同量级。
3. 检查 LaunchStats，判断工作量是否足够。
4. 检查 Occupancy 及其资源限制。
5. 检查 SpeedOfLight 的 Compute/Memory 相对关系。
6. 深入 MemoryWorkloadAnalysis。
7. 形成“观察 → 证据 → 推断 → 下一实验”四段式结论。

示例格式：

```text
观察：M=32 时 grid 只有 32 个 program，achieved occupancy 为 <原始值>。
证据：run-id=<id>，LaunchStats/Occupancy 对应字段为 <字段和值>。
推断：小 M 可能受并行度不足影响；这是基于两个指标的推断，不是已证明因果。
下一实验：保持 H=1024，补采 M=1/8/128，仅改变 M。
```

## 8. 报告有效性检查

- `.ncu-rep` 可被 `ncu --import` 打开。
- 四个固定 Section 均存在。
- 报告中目标 launch 数为 1；若不是，标记 `INVALID` 并修 runner。
- CLI 退出码为 0，stderr 无权限或 replay 错误。
- Raw CSV 非空，checksums 可验证。
- 报告文件提交前小于 50 MiB；若超限，先缩小无关采集，不删除固定 Section。
- 报告对应的 Git commit、Shape 和环境 manifest 可追溯。

## 9. 常见误读

- **Occupancy 不是性能分数**：高 occupancy 不保证高吞吐。
- **Memory Throughput 低不等于访存不重要**：工作量太小也可能让百分比低。
- **单个 Kernel 快不等于模型快**：端到端还受调用次数、调度与其他算子影响。
- **ncu 会引入 replay 开销**：报告 duration 用于机制分析，最终延迟仍以协议化微基准为主。
- **一次报告不能证明普遍规律**：首份报告只固定 M=32,H=1024；后续对比必须一次只改变一个变量。

## 10. 后续 Profiling 决策门

首份报告完成后，只允许从下列路径选一项继续：

- 若小 grid 是主限制：固定 H=1024，比较 M=1/8/32/128。
- 若寄存器限制 occupancy：一次只调整 `num_warps`，重新验证正确性和稳定性。
- 若 Memory Throughput 接近上限：分析访存次数和输出契约，不盲目增加计算。
- 若 `torch.compile` 已同样融合：比较生成 Kernel 和 launch 数，解释 Triton 的工程价值是否足够。

不得在没有首份报告时提前展开五六个算子。
