# Benchmark 数据与证据规范

> Schema 版本：`zwz-kernel-lab.benchmark.v1`  
> 当前数据状态：`GPU Pending`

## 1. 目标

本规范保证任何性能结论都能从仓库中的原始样本重新计算，而不是只保存“快了多少”的一行输出。

## 2. 目录与命名

```text
reports/
├── environments/<run-id>/
│   ├── environment.json
│   ├── pip-freeze.txt
│   └── pip-check.txt
├── benchmarks/<run-id>/
│   ├── add-rmsnorm-fp16.json
│   ├── add-rmsnorm-fp16.csv
│   ├── stdout.txt
│   └── gpu-before-after.csv
├── memcheck/<run-id>/
│   └── add-rmsnorm-m7-h1536.txt
└── profiles/<run-id>/
    ├── add-rmsnorm-m32-h1024.ncu-rep
    ├── add-rmsnorm-m32-h1024.raw.csv
    ├── add-rmsnorm-m32-h1024.details.txt
    └── checksums.sha256
```

`run-id` 格式固定为：

```text
YYYYMMDDTHHMMSSZ_<git-short-sha>_rtx4060
```

时间使用 UTC；dirty 工作区在 metadata 中单独标记，不修改 run-id 冒充干净提交。

## 3. 顶层 JSON

示例只说明结构，不代表已有实验结果：

```json
{
  "schema_version": "zwz-kernel-lab.benchmark.v1",
  "run_id": "20260823T120000Z_abcdef0_rtx4060",
  "status": "GPU Pending",
  "created_at_utc": "2026-08-23T12:00:00Z",
  "environment": {
    "manifest_path": "reports/environments/<run-id>/environment.json",
    "manifest_sha256": "<sha256>",
    "git_commit": "<full-sha>",
    "git_dirty": false,
    "device_index": 0,
    "device_name": "<collected value>",
    "dtype": "float16",
    "seed": 20260823
  },
  "protocol": {
    "warmup": 100,
    "repetitions": 200,
    "trials": 3,
    "eps": 0.000001,
    "timing": "cuda_event",
    "stability_threshold": 0.05
  },
  "cases": [],
  "errors": []
}
```

真实文件不得包含 `<placeholder>`；缺失字段使用 `null` 并在 `errors` 中解释，状态改为 `INCOMPLETE`。

## 4. Case 结构

每个 `(provider,M,H)` 一个 case：

```json
{
  "case_id": "triton_m32_h1024_fp16",
  "provider": "triton",
  "shape": {"rows": 32, "hidden_size": 1024},
  "dtype": "float16",
  "eps": 0.000001,
  "kernel_config": {
    "block_size": 1024,
    "num_warps": 4
  },
  "compile_time_ms": null,
  "correctness": {
    "status": "VALID",
    "normalized_max_abs_error": 0.0,
    "residual_max_abs_error": 0.0
  },
  "trials": [],
  "aggregate": {},
  "status": "GPU Pending",
  "invalid_reasons": []
}
```

`kernel_config` 对 Eager 可为 `null`。`compile_time_ms` 只记录 JIT/compile 的冷启动 wall-clock，不并入任何 `samples_ms`。

## 5. Trial 结构

```json
{
  "trial_index": 0,
  "provider_order": ["eager", "compile", "triton"],
  "gpu_before": {
    "temperature_c": null,
    "power_w": null,
    "sm_clock_mhz": null,
    "memory_clock_mhz": null,
    "pstate": null,
    "utilization_percent": null
  },
  "samples_ms": [0.0],
  "sample_count": 200,
  "statistics": {
    "min_ms": 0.0,
    "max_ms": 0.0,
    "mean_ms": 0.0,
    "std_ms": 0.0,
    "p50_ms": 0.0,
    "p95_ms": 0.0,
    "cv": 0.0
  },
  "gpu_after": {},
  "status": "VALID"
}
```

真实样本必须是正有限数；`sample_count` 必须等于数组长度和协议中的 repetitions。

## 6. 聚合字段

```json
{
  "median_trial_p50_ms": 0.0,
  "median_trial_p95_ms": 0.0,
  "p50_spread_ratio": 0.0,
  "logical_bytes": 0,
  "effective_bandwidth_gbps": 0.0,
  "speedup_vs_eager": null,
  "speedup_vs_compile": null,
  "status": "VALID"
}
```

### 6.1 计算公式

```text
logical_bytes = 5 × M × H × 2
effective_bandwidth_gbps = logical_bytes / (median_trial_p50_ms × 1e-3) / 1e9
p50_spread_ratio = (max(trial_p50) - min(trial_p50)) / median(trial_p50)
```

加速比必须使用同一 run、同一 Shape、同一 dtype、同一协议中两个 `VALID` case 的 `median_trial_p50_ms`。

## 7. 状态与约束

允许的状态：

```text
GPU Pending
INCOMPLETE
INVALID
UNSTABLE
BLOCKED
VALID
```

规则：

- 正确性失败 → `INVALID`。
- 任一 trial 样本不足 200 → `INCOMPLETE`。
- trial 数不等于 3 → `INCOMPLETE`。
- `p50_spread_ratio > 0.05` → `UNSTABLE`。
- 工具或权限阻止运行 → `BLOCKED`。
- 尚未执行 → `GPU Pending`。
- 只有其余门禁全部通过 → `VALID`。

`VALID` 只代表证据有效，不代表 Triton 更快。

## 8. CSV 规范

CSV 为便于画图的扁平导出，不代替 JSON 原始数据。每行对应一个原始样本：

```text
schema_version,run_id,case_id,provider,rows,hidden_size,dtype,trial_index,sample_index,latency_ms,status
```

CSV 行数应为：

```text
20 shapes × 3 providers × 3 trials × 200 samples = 36000 rows
```

若某 provider 失败，仍保留已产生的行，并在 JSON 中记录失败；不得用空白或零值伪造缺失样本。

## 9. 环境 Manifest 最低字段

- 时间、hostname、OS、WSL version。
- Git branch、commit、remote、dirty、diff summary。
- Python executable/version。
- PyTorch、Triton、CUDA runtime。
- GPU name/UUID/memory/compute capability/driver。
- `nvcc`、`compute-sanitizer`、`ncu` 的路径与版本。
- Benchmark 命令完整 argv。
- 关键依赖 `pip freeze` 文件路径和 SHA256。

不允许记录密钥值。环境变量中名称包含 `KEY`、`TOKEN`、`SECRET`、`PASSWORD`、`CREDENTIAL` 的项目只能记录是否存在。

## 10. 完整性校验

每次运行后必须检查：

1. JSON 可解析，schema version 正确。
2. Case 数为 `20 × 3 = 60`，或明确列出缺失原因。
3. 每个完整 case 有 3 trials，每个 trial 有 200 样本。
4. 统计值能由原始样本重新计算，误差只来自浮点舍入。
5. CSV 与 JSON 原始样本逐项一致。
6. 环境 manifest 路径存在且 SHA256 匹配。
7. 所有 ncu 文件都有 SHA256。
8. stdout/stderr 和执行命令已保存。

## 11. 文档引用规则

- `docs/` 中的实验结论必须写明 run-id。
- 表格只引用 `VALID` case；异常数据放入失败分析，不得删除。
- “提升 X%”必须同时写明比较对象、Shape、P50/P95 和 run-id。
- 不把微基准结果写成 Qwen3 TTFT、TPOT 或吞吐提升。
- 没有端到端原始数据时，端到端性能统一标记 `GPU Pending`。
