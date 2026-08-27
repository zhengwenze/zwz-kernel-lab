# WSL2 + RTX 4060 环境复现指南

> 文档版本：v0.1  
> 当前验证状态：`GPU Pending`  
> 说明：本文命令将在代码阶段创建对应脚本后可直接执行。

## 1. 环境边界

目标实验环境是 **Windows + WSL2 + NVIDIA RTX 4060 8GB**。本次文档由 macOS ARM64 主机生成，该主机没有目标 CUDA GPU，因此：

- 可以完成文档、Git 与文本静态检查。
- 不能完成 Triton CUDA 编译、GPU 正确性、CUDA Event Benchmark、compute-sanitizer 或 Nsight Compute 采集。
- 在 WSL2 原始结果回传前，所有性能状态保持 `GPU Pending`。

## 2. 版本策略

工程兼容范围：

| 组件 | 声明范围 | 精确版本来源 |
|---|---|---|
| Python | `>=3.10,<3.13` | WSL2 `python --version` |
| PyTorch | `>=2.4` | `torch.__version__` |
| Triton | `>=3.0` | `triton.__version__` |
| pytest | `>=8` | `pytest --version` |
| CUDA runtime | 不预填 | `torch.version.cuda` |
| NVIDIA Driver | 不预填 | `nvidia-smi` |
| CUDA Toolkit | 可选但 memcheck 需要 | `nvcc --version` |
| Nsight Compute | 不预填 | `ncu --version` |

不在文档中猜测“正确的”PyTorch/CUDA 组合。先确认 WSL2 现有可工作的 GPU 环境，再生成精确锁定文件。若需要重装 PyTorch，使用 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 生成与驱动兼容的命令。

## 3. Windows 与 WSL2 前置检查

在 Windows PowerShell 执行：

```powershell
wsl --status
wsl --version
wsl -l -v
nvidia-smi
```

验收：目标发行版 VERSION 为 2；Windows 侧 `nvidia-smi` 能识别 RTX 4060。

在 Windows NVIDIA Control Panel 中检查：

```text
Developer
  → Manage GPU Performance Counters
  → Allow access to the GPU performance counters to all users
```

若系统没有该入口，先更新 NVIDIA Driver。NVIDIA 说明 WSL2 目标应直接安装 Linux x86_64 版 Nsight Compute，并且性能计数器访问必须在 Windows 主机启用：[Nsight Compute WSL 支持](https://docs.nvidia.com/nsight-compute/ReleaseNotes/)。

## 4. WSL2 基础检查

在 WSL2 Bash 中执行：

```bash
set -o errexit
set -o nounset
set -o pipefail

uname -a
cat /etc/os-release
nvidia-smi
python3 --version
git --version
```

必须确认 `nvidia-smi` 在 WSL2 内也可用。不要在 WSL2 安装 Linux NVIDIA display driver；WSL 使用 Windows 主机驱动提供的 CUDA 能力。

## 5. Python 虚拟环境

代码阶段在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[test]'
```

验证导入与 CUDA：

```bash
python - <<'PY'
import torch
import triton

print("torch:", torch.__version__)
print("triton:", triton.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
PY
```

`torch.cuda.is_available()` 必须为 `True`，设备名称必须对应目标 RTX 4060。否则停止，不运行 Benchmark。

## 6. CUDA 工具与 Nsight Compute

检查命令：

```bash
command -v nvcc || true
command -v compute-sanitizer || true
command -v ncu || true
nvcc --version
compute-sanitizer --version
ncu --version
ncu --list-sections
```

完整 48 小时验收要求 `compute-sanitizer` 与 `ncu` 均可用。若 PyTorch 能运行 CUDA，但工具缺失，只能完成正确性和 Benchmark，项目仍不能标记闭环完成。

Nsight Compute 固定需要以下 Section：

```text
SpeedOfLight
MemoryWorkloadAnalysis
LaunchStats
Occupancy
```

使用 `ncu --list-sections` 核对当前安装版本中的标识。官方对各 Section 的定义见 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。

## 7. 环境采集

代码阶段将提供：

```bash
python scripts/collect_env.py \
  --output reports/environments/rtx4060-wsl2/environment.json
```

采集内容至少包括：

- UTC 与本地时间、hostname、OS、WSL 标识。
- Git HEAD、branch、remote、dirty 状态和 diff 摘要。
- Python executable 与版本。
- PyTorch、Triton、CUDA runtime、cuDNN（若可得）。
- GPU 名称、UUID、显存、Driver、compute capability。
- `nvcc`、`compute-sanitizer`、`ncu` 版本。
- 关键环境变量的名称和值；任何密钥类变量只记录“存在/不存在”，绝不记录内容。

采集脚本必须对缺失的可选命令写入 `available=false` 和错误摘要，而不是静默忽略。

## 8. 精确依赖锁定

环境正确运行后执行：

```bash
python -m pip freeze --all > reports/environments/rtx4060-wsl2/pip-freeze.txt
python -m pip check | tee reports/environments/rtx4060-wsl2/pip-check.txt
```

随后从已验证环境生成项目根目录的 `requirements-wsl2.lock.txt`。锁文件只描述真实验证过的组合；未运行前不得手写假定版本。

## 9. GPU 运行前检查

```bash
nvidia-smi \
  --query-gpu=timestamp,name,uuid,driver_version,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,memory.total,utilization.gpu \
  --format=csv
```

要求：

- 没有其他明显占用 GPU 的训练、游戏或推理进程。
- 温度和 P-State 已记录。
- 笔记本接通电源并使用固定性能模式。
- Windows 与 WSL2 中不同时启动会争用 GPU 的重负载。

本项目不要求修改显卡时钟；若用户主动锁频，命令和锁频值必须进入环境清单，所有 provider 使用同一设置。

## 10. 固定运行流程

代码阶段完成后，WSL2 中按以下顺序执行：

```bash
source .venv/bin/activate

python scripts/collect_env.py \
  --output reports/environments/rtx4060-wsl2/environment.json

pytest -q

compute-sanitizer --tool memcheck \
  python benchmarks/profile_add_rmsnorm.py \
  --provider triton --rows 7 --hidden-size 1536 --warmup 2 --profile-once \
  2>&1 | tee reports/memcheck/add-rmsnorm-m7-h1536.txt

python benchmarks/bench_add_rmsnorm.py \
  --providers eager compile triton \
  --rows 1 8 32 128 \
  --hidden-sizes 768 1024 1536 3584 4096 \
  --warmup 100 --repetitions 200 --trials 3 \
  --output reports/benchmarks/add-rmsnorm-fp16.json

bash scripts/profile_add_rmsnorm.sh
```

最后同步整个 `reports/`，不得只复制汇总表。

## 11. 常见阻塞

| 症状 | 判定 | 处理 |
|---|---|---|
| `torch.cuda.is_available() == False` | `BLOCKED` | 检查 Windows Driver、WSL2 版本与 PyTorch 安装 |
| `ERR_NVGPUCTRPERM` | `BLOCKED` | 在 Windows 开启 GPU Performance Counters |
| `ncu` 找不到 Section | `BLOCKED` | 用 `ncu --list-sections` 核对安装版本，不猜指标名 |
| Triton 首次运行很慢 | 正常 JIT | 记录并排除首次编译，不能删掉说明 |
| pytest 被 skip | `INCOMPLETE` | 目标 GPU 验收要求 GPU 用例实际执行 |
| P50 trial 漂移 >5% | `UNSTABLE` | 保留数据，检查温度、后台负载、功耗模式后重跑全组 |
| `.ncu-rep` 过大 | 产物风险 | 只采固定 Section 和一次 launch；提交前检查文件大小 |

## 12. 安全与仓库纪律

- 不采集或提交 API Key、SSH Key、访问令牌和用户目录中的凭据。
- 不用 `sudo` 运行 Python Benchmark；权限问题应在系统配置层解决。
- 不修改系统 Driver、CUDA 或全局 Python 环境，除非用户明确确认。
- 原始数据只追加，不覆盖；重跑使用新的 run id。
- 未经授权不 push，不 force-push。
