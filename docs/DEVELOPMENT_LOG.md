# ZWZ Kernel Lab 开发日志

> 规则：本文件只追加，不覆盖历史事实。错误、失败实验和 `GPU Pending` 状态也必须保留。

## 1. 状态总览

| 节点 | 状态 | 证据 |
|---|---|---|
| D0 文档六件套 | 待本地提交 | `docs/` 六份文档 |
| D1 工程基线 | 未开始 | 文档评审后启动 |
| D2 Triton Kernel | 未开始 | `GPU Pending` |
| D3 Benchmark/Profiling | 未开始 | `GPU Pending` |
| D4 证据分析 | 未开始 | `GPU Pending` |

## 2. 决策记录

### 2026-08-23：项目缩小为首条 Kernel 闭环

**决定**：v0.1 只实现 Fused Add + RMSNorm，不同时开展 FlashAttention、INT4、CUDA C++、多算子库或 Web 看板。

**原因**：第一目标是证明“正确性 → Kernel → 稳定测量 → Profiling”闭环，而不是堆叠功能数量。

**影响**：后续主优化对象必须由真实 Profiling 决定，Add + RMSNorm 不自动成为最终主角。

### 2026-08-23：采用文档评审门

**决定**：先生成六份完整文档并单独提交，提交后暂停；文档评审通过前不创建 `pyproject.toml`、源码、测试、脚本或 reports 目录。

**原因**：提前固定语义、实验协议和证据边界，减少实现后反复改变口径。

### 2026-08-23：v0.1 只支持 CUDA FP16

**决定**：公共接口只接受连续二维 CUDA FP16 张量，Hidden Size 上限 8192，不支持 BF16、反向传播和隐式复制。

**原因**：优先完成可解释闭环；Qwen3 默认 BF16 将作为后续扩展，不在首轮混入第二个 dtype 变量。

### 2026-08-23：性能证据状态化

**决定**：使用 `GPU Pending/INCOMPLETE/INVALID/UNSTABLE/BLOCKED/VALID` 状态，不以测试通过替代 GPU 性能证据。

**原因**：当前编写环境不是目标 WSL2/RTX 4060，尚无原始 GPU 数据。

### 2026-08-23：Git 只本地分节点提交

**决定**：文档、工程基线、Kernel、实验工具、证据分析分别提交；未经明确授权不 push。

**原因**：保留可审查节点并保护远端 `main`。

## 3. 节点记录

### D0：文档六件套

| 字段 | 内容 |
|---|---|
| 日期 | 2026-08-23 |
| 负责人 | 主控 Agent，技术与实验复核 |
| 目标提交信息 | `docs: define fused add rmsnorm experiment` |
| 推送状态 | 不 push |
| GPU 状态 | `GPU Pending` |

**交付物**：

- `docs/DEV_DOCUMENT.md`
- `docs/EXPERIMENT_PROTOCOL.md`
- `docs/ENVIRONMENT_SETUP.md`
- `docs/BENCHMARK_DATA_SPEC.md`
- `docs/PROFILING_GUIDE.md`
- `docs/DEVELOPMENT_LOG.md`

**自检要求**：

- 六份文件存在且非空。
- 所有内部文档引用指向 `docs/`。
- 没有预填 GPU 延迟、带宽、加速比或 Nsight 指标。
- Qwen3 配置、接口语义、Shape、容差、warmup/repetitions/trials 在各文档一致。
- `git diff --check` 通过。
- 本地提交后工作区干净，远端未变化。

**提交哈希**：本节点提交完成后以 `git log -1` 为准；不在提交前伪造哈希。

## 4. 问题与处理记录

### 当前编写主机没有目标 CUDA 环境

- **状态**：已知限制。
- **影响**：不能执行 Triton GPU 测试、memcheck、Benchmark 或 ncu。
- **处理**：D0 只做文档与 Git 检查；后续由用户在 WSL2/RTX 4060 执行固定命令并同步 `reports/`。
- **证据标签**：`GPU Pending`。

### 精确 PyTorch/CUDA/Triton 版本尚未采集

- **状态**：待 D1 环境采集。
- **影响**：现在只能声明兼容范围，不能生成可信锁文件。
- **处理**：先在目标 WSL2 采集实际可用组合，再生成 `requirements-wsl2.lock.txt`。
- **禁止事项**：不得从其他机器或网络示例复制版本号冒充目标环境。

## 5. 后续追加模板

```markdown
### YYYY-MM-DD：节点/实验名称

| 字段 | 内容 |
|---|---|
| Git commit | `<sha>` |
| run-id | `<run-id 或 N/A>` |
| 状态 | `VALID/INVALID/...` |

**目标**：

**实际改动**：

**执行命令**：

**测试与原始证据**：

**发现的问题**：

**结论与限制**：

**下一步**：
```

## 6. 发布前文档门禁

- 开发总纲反映真实接口和范围。
- 实验协议与实际命令一致。
- 环境文档包含真实精确版本。
- 数据规范能覆盖所有已有结果。
- Profiling 指南中的命令已在目标机验证。
- 开发日志包含所有节点、失败和修复。
- 后续实验分析文档全部位于 `docs/`。
- README 只作入口，不承载未在 docs 中保存的唯一信息。
- 没有将上游实现、计划内容或 CPU 检查描述成郑文泽已完成的 GPU 优化成果。
