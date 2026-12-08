# 依赖与可复现环境

从仓库根目录执行以下命令。推荐每位成员创建独立的 Python 3.10 虚拟环境；仓库不依赖原开发机的盘符或 Conda 环境名称。

## Python 包

`requirements.txt` 固定本项目的直接依赖版本，供 Windows/Linux 的 Python 3.10 环境安装。它不是完整的传递依赖锁文件；实验运行时请同时记录 `pip freeze`、代码 commit 和配置。macOS 安装路径已列出，但尚未加入 CI 验证矩阵。

Windows/Linux 请选择 `requirements-cpu.txt` 或 `requirements-cuda121.txt`，它们包含公共清单并固定对应 PyTorch 构建标签。这样已有 CPU 安装也不会被误认为满足 CUDA 安装请求。运行设备配置见 `configs/runtime/`；它与 `configs/formal.json` 等科学实验参数独立。

| 依赖组 | 用途 |
|---|---|
| `torch`、`torchvision`、`transformers`、`einops` | LeWM、ViT 编码、动作条件预测；官方 TwoRoom 的依赖链也会导入 torchvision |
| `numpy`、`scipy`、`scikit-learn`、`joblib` | 数值计算、信息量与 Weibull 拟合、标准化、PCA、逻辑回归与读出器保存 |
| `gymnasium` | 官方 TwoRoom 环境接口与空间定义 |
| `matplotlib`、`Pillow` | 图表、图像与导出 |
| `h5py`、`hdf5plugin`、`zstandard` | 读取官方训练 HDF5 及其压缩归档，恢复动作统计量 |

测试使用标准库 `unittest`，无需 pytest。推理直接导入固定版本的官方源码，未安装完整 `stable-worldmodel[all]` 或 `stable-pretraining` 训练框架，也无需为本项目安装 MuJoCo、Atari 等其他环境。

### CPU（Windows / Linux，默认）

创建虚拟环境后，先从 PyTorch 官方 CPU 索引安装成对版本，再安装其余依赖：

```bash
python -m pip install -r requirements-cpu.txt
python -m pip check
```

此处 `python` 指虚拟环境中的 Python：Windows 为 `.venv/Scripts/python.exe`，Linux/macOS 为 `.venv/bin/python`。CPU wheel 的 `+cpu` 版本标记满足清单中的 `==2.3.0`、`==0.18.0` 约束。

### NVIDIA GPU（Windows / Linux）

在新虚拟环境中将 CPU 安装命令替换为：

```bash
python -m pip install -r requirements-cuda121.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

该命令选择 CUDA 12.1 wheel，需要兼容的 NVIDIA 驱动；其他支持的组合以 [PyTorch 2.3.0 官方说明](https://pytorch.org/get-started/previous-versions/#v230) 为准。本项目不使用 torchaudio。推理命令增加 `--device cuda`，例如 `python run.py run --phase smoke --output outputs/smoke-gpu --device cuda`。

推荐使用 `python run.py doctor --runtime-config configs/runtime/cuda.json --output outputs/gpu_environment.json` 检查设备；报告会记录 PyTorch CUDA 运行时、可见 GPU、显存、计算能力和实际张量运算。完整流程见 [GPU.md](GPU.md)。

### macOS

在 Python 3.10 环境中使用 PyPI 默认索引安装相同版本，不加 CPU/CUDA 索引，运行时使用 `--device cpu`。目前 CI 只验证 Windows/Linux。

### Windows 安装脚本

```powershell
# Python 3.10 已在 PATH 中；默认 CPU，并获取固定版本源码
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python

# NVIDIA CUDA 12.1 wheel
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python -Accelerator cuda121
```

`-DownloadAssets` 同时获取权重；再加 `-WithTrainingData` 获取完整训练归档。后者须与 `-DownloadAssets` 一起使用。

原有官方 `-TorchIndexUrl .../cpu`／`.../cu121` 参数继续兼容，但不与 `-Accelerator` 同时使用。`-ReuseInstalledPackages` 不与 `-Accelerator cuda121` 同时使用；GPU 环境采用独立安装，避免依赖父环境中的 CPU wheel。

`-ReuseInstalledPackages` 是复用已有 Python 环境的可选模式：创建带 `--system-site-packages` 的 `.venv`，并仅补装三个归档读取包，不强制重装已有科学计算包。它要求父环境已经具备其他依赖，不能替代标准的独立安装。原开发机采用此模式，`.venv` 因此不可搬到其他电脑。复用的大环境可能包含与本项目无关的软件包冲突，推荐使用独立环境。

## 外部源码

```bash
python scripts/fetch_assets.py --sources-only
```

| 源码 | 固定 commit | 用途 |
|---|---|---|
| [hongqin/leworldmodel](https://github.com/hongqin/leworldmodel) | `bf04d3e8c3752ac24f3692fbc5f4cf50209fa765` | JEPA、预测器、动作编码器及投影层 |
| [galilai-group/stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | `21446f1ede6d5284e981bd7b47f432b994e6d812` | 官方 TwoRoom 环境与空间实现 |

源码保存在 Git 忽略的 `vendor/` 中，保留上游 MIT 许可。无需执行 `git submodule update`。升级时修改脚本中的固定 commit，并在同一 PR 中更新文档和验证结果；不要直接修改本机 `vendor/` 后仅提交主项目。

## 权重、数据与动作归一化

完整实验需要额外准备：

| 产物 | 默认位置 | 获取方式 |
|---|---|---|
| 官方 LeWM 权重和模型配置，约 72 MB | `assets/lewm-tworooms/` | `python scripts/fetch_assets.py` |
| 原训练归档，约 3.43 GB | `assets/training/tworoom.tar.zst` | 上述命令增加 `--with-training-data` |
| 归档内 HDF5，约 12 GB | `assets/training/tworoom.h5` | `python scripts/prepare_action_stats.py` 解压 |
| 原训练动作均值和标准差 | `assets/action_stats.json` | 上述脚本读取 HDF5 的动作列 |

```bash
python scripts/fetch_assets.py --with-training-data
python scripts/prepare_action_stats.py
python run.py doctor --output outputs/environment.json
```

下载支持 `.part` 续传与 LFS SHA256 校验，Hub revision 与文件哈希写入各自的 `download_manifest.json`。新成员首次下载时解析官方仓库的当前 revision，后续按本机下载清单复用；分享实验时应分享下载清单和特征元数据，确认模型、动作统计的哈希一致。

动作统计是预训练模型的输入协议，不能用实验测试集统计替代。缺失时完整推理明确失败；`doctor` 返回非零表示环境或实验资产尚未齐备，而不是必须重装全部 Python 包。只开发协议/分析代码时，可先用 `--sources-only` 并运行单元测试。

已有官方 HDF5 时无需再次下载：

```bash
python scripts/prepare_action_stats.py --hdf5 /path/to/tworoom.h5
```

网络需要镜像或当前代理不可用时：

```bash
python scripts/fetch_assets.py --with-training-data --endpoint https://hf-mirror.com --no-proxy
```

`--no-proxy` 只影响本次脚本进程，也可以用于 `--sources-only`；不会修改全局 Git、pip 或操作系统代理。

可选流式读取：

```bash
python scripts/stream_action_stats.py --endpoint https://hf-mirror.com --no-proxy --max-prefix-mib 13000
```

此方式把 HDF5 前缀临时缓存到 `assets/training/`，完成后清理。由于动作分散存放，可能仍要传输大部分归档；默认 1 GB 上限不足以读完该数据集。此路径记录固定 revision 和已读 HDF5 前缀哈希，不校验完整压缩归档的 SHA256；需要完整归档校验时使用普通下载路径。

## 记录运行环境

完成独立环境安装后执行：

```bash
python -m pip check
python -m pip freeze > outputs-environment.txt
python run.py doctor --output outputs/environment.json
```

将环境记录、代码 commit、配置、下载清单与结果一起保存。只有计划长期维护的通用依赖变更才修改 `requirements.txt`，不要用本机大环境的全部 `pip freeze` 直接覆盖它。
