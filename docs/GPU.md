# NVIDIA GPU 使用指南

GPU 加速冻结 LeWM 的 ViT 编码、动作编码和预测特征提取。TwoRoom 刺激生成与渲染、scikit-learn 逻辑回归/PCA、互信息、Fisher 信息、bootstrap 和画图仍在 CPU 执行。GPU 配置不改变跳跃幅度、轨迹数、数据划分和评估方案。

## 安装与设备检查

使用 Python 3.10、兼容的 NVIDIA GPU 和驱动。先运行 `nvidia-smi` 查看驱动能否识别显卡。其显示的 CUDA 版本表示驱动支持能力，不等于当前 Python 环境中 PyTorch wheel 使用的 CUDA 版本。

Windows PowerShell：

```powershell
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements-cuda121.txt
.venv/Scripts/python.exe scripts/fetch_assets.py --sources-only
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.venv/Scripts/python.exe run.py doctor --runtime-config configs/runtime/cuda.json --output outputs/gpu_environment.json
```

也可用脚本代替创建环境、安装包和下载源码：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python -Accelerator cuda121
```

这里的 `python` 必须指向 Python 3.10。GPU 安装不使用 `-ReuseInstalledPackages`。原 `-TorchIndexUrl https://download.pytorch.org/whl/cu121` 参数继续兼容。

Linux：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda121.txt
python scripts/fetch_assets.py --sources-only
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python run.py doctor --runtime-config configs/runtime/cuda.json --output outputs/gpu_environment.json
```

CUDA 清单固定 `torch==2.3.0+cu121` 和 `torchvision==0.18.0+cu121`。明确的构建标签可替换当前虚拟环境中已安装的 CPU 版；仅安装公共清单中的 `torch==2.3.0` 不足以确认后端。切回 CPU 时安装 `requirements-cpu.txt`。

预编译 wheel 通常不需要单独安装 CUDA Toolkit，但需要兼容的显卡驱动与 GPU 架构。若新显卡出现 `no kernel image`／架构不支持的错误，不应仅凭 `nvidia-smi` 判断可用；应按 PyTorch 官方支持情况选择成对的 torch/torchvision 版本，重新验证并记录依赖。

`doctor` 在指定设备上实际执行小型张量运算，报告 GPU、显存、计算能力、PyTorch 与 CUDA 运行时。后续模型检查还需要官方权重和动作统计量；设备成功但模型资产缺失时，整体 `ready` 仍为 false，退出码为 1。

## 运行配置

| 配置 | device | batch_size | threads |
|---|---|---|---|
| `configs/runtime/cpu.json` | `cpu` | 8 | 2 |
| `configs/runtime/cuda.json` | `cuda:0` | 16 | 2 |

`batch_size` 是每次送入图像编码器的图像数，不是轨迹数。16 是起始设置，尚未在本机 GPU 上测定显存需求。`threads` 控制 PyTorch CPU 线程，不控制 scikit-learn/BLAS 的全部线程。

优先级为：**显式命令行参数 > runtime JSON > CPU 默认值**。

```bash
python run.py --threads 4 run --phase smoke --runtime-config configs/runtime/cuda.json --device cuda:1 --batch-size 8 --output outputs/smoke_gpu1
```

`--threads` 放在子命令前。`doctor` 支持设备和配置选择，不需要编码批量参数。`--device cuda` 选择第一个可见 GPU；`--device auto` 在 CUDA 可用时选 GPU，否则选 CPU。需要确保使用 GPU 的实验应明确指定 `cuda` 或 `cuda:N`，不可用时立即报错。

runtime JSON 不放进 `--protocol`，也不要将 `device`、`batch_size` 加入 `configs/formal.json`。项目当前是单进程、单 GPU 推理，不实现 DDP 或自动多卡分摊。

## 从预实验到正式实验

先按 [依赖说明](DEPENDENCIES.md) 准备官方模型与 `assets/action_stats.json`。GPU 不会补全缺失的动作归一化数据。以下 `python` 指已激活的虚拟环境：

```bash
python run.py doctor --runtime-config configs/runtime/cuda.json --output outputs/gpu_environment.json
python run.py run --phase smoke --runtime-config configs/runtime/cuda.json --output outputs/smoke_gpu
python run.py run --phase pilot --runtime-config configs/runtime/cuda.json --output outputs/pilot_gpu
python run.py freeze-protocol --protocol configs/formal.json --pilot-summary outputs/pilot_gpu/analysis/pilot_summary.json --output configs/frozen_gpu.json
python run.py run --phase formal --protocol configs/frozen_gpu.json --runtime-config configs/runtime/cuda.json --output outputs/formal_gpu
```

只对已经生成的刺激提取 GPU 特征：

```bash
python run.py extract --dataset outputs/pilot_gpu/stimuli --output outputs/pilot_gpu/features_gpu.npz --runtime-config configs/runtime/cuda.json
```

冻结模型使用 FP32，关闭 TF32、启用确定性算法，不启用 AMP。CPU/GPU 或不同软件版本之间不保证逐位一致，比较结果时记录设备与版本，不把微小浮点差异解释成研究结论。

新提取的 `features.json` 中有 `inference` 字段，记录实际设备、批量、CPU 线程、精度和确定性设置。`run_status.json` 同时记录当前执行设备、是否复用特征及原特征的提取设备。

**已有特征会被复用。** 对同一输出目录增加 `--device cuda` 不会重新计算 CPU 缓存。验证 GPU 提取时使用新目录或新特征文件名；旧四条件输出也不兼容当前十版本协议。

## 多卡服务器

可选择 `--device cuda:1`，也可限制本进程可见 GPU：

```bash
# Linux：只看见物理 GPU 2，进程内编号为 cuda:0
CUDA_VISIBLE_DEVICES=2 python run.py run --phase pilot --runtime-config configs/runtime/cuda.json --output outputs/pilot_gpu2
```

```powershell
# Windows PowerShell
$env:CUDA_VISIBLE_DEVICES='2'
.venv/Scripts/python.exe run.py run --phase pilot --runtime-config configs/runtime/cuda.json --output outputs/pilot_gpu2
```

改变环境变量后启动新 Python 进程。并行实验使用独立输出目录，不同时写同一缓存。CPU 分析阶段 GPU 占用低属于正常情况。

## 排错与验证边界

| 现象 | 检查与处理 |
|---|---|
| `torch.version.cuda` 为 `None` | 当前解释器加载 CPU 构建；确认虚拟环境路径，安装 `requirements-cuda121.txt` |
| CUDA 不可用或驱动错误 | 检查 `nvidia-smi`、驱动和 GPU 架构与固定 wheel 的兼容性 |
| `CUDA device N is unavailable` | 检查可见设备数量及 `CUDA_VISIBLE_DEVICES` 重编号 |
| CUDA out of memory | 将 `--batch-size` 从 16 降到 8、4 或 1，确认显存占用 |
| 缺少 `action_stats.json` | 恢复原训练动作统计，与 GPU 安装无关 |
| 改成 GPU 后立即结束 | 查看 `run_status.json` 的 `features_reused` 与 `feature_inference`，可能复用了缓存 |

本机仅有 CPU，实际 CUDA 检查会明确失败。配置路由有模拟测试；有 CUDA 时额外运行真实张量检查。真实 LeWM 集成测试还要求模型资产齐备。GitHub 托管 CI 当前是 CPU 测试，不能代表 CUDA 实验已验证。

参考：[官方历史版本安装](https://pytorch.org/get-started/previous-versions/#v230)、[PyTorch 2.3 可复现性说明](https://docs.pytorch.org/docs/2.3/notes/randomness.html)。
