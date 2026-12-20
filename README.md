# 神经科学导论小组项目

## JEPA 有多像大脑？——基于灵长类心理模拟的神经动力学比较研究

新项目位于 [project_jepa/](project_jepa/README.md)。我们用 Mental-Pong 的猕猴神经记录，比较 V-JEPA 2 与 R3M + LSTM 对遮挡期脑活动的预测能力，并检验预测器在可见运动历史之外能增加多少解释力。

进入 `project_jepa` 后按该目录的 [安装与运行说明](project_jepa/README.md) 操作。另见 [实验方案](project_jepa/refine-logs/EXPERIMENT_PLAN.md)、[算力预算](project_jepa/COMPUTE.md) 和 [实验进度](project_jepa/refine-logs/EXPERIMENT_TRACKER.md)。

## 冻结 LeWM 的运动异常检测与误差读出

[![Tests](https://github.com/yuewu05/ns_project/actions/workflows/tests.yml/badge.svg)](https://github.com/yuewu05/ns_project/actions/workflows/tests.yml)

本项目根据 [研究提案](docs/世界模型异常检测研究提案.docx)，把冻结的预训练 LeWM 的 192 维预测误差视为一群人工神经元，在官方 TwoRoom 环境中用神经编码／解码与信息论方法分析它们如何表示运动异常（位置跳跃）与颜色变化。实现跳跃强度梯度 × 颜色的配对刺激，误差总分、群体解码器、最佳单元与像素差四种读出，以及事件对齐响应、调谐与选择性、熵与互信息、线性 Fisher 信息、信号检测（ROC 与 Weibull 神经测量函数）五步分析。

仓库：<https://github.com/yuewu05/ns_project>。以下命令均从克隆后的仓库根目录执行；原电脑上的目录名 `project` 不影响使用。

## 新成员开始

需要 **Git、Python 3.10、pip**。默认使用 CPU，无需 CUDA；NVIDIA GPU 的安装方式见 [依赖说明](docs/DEPENDENCIES.md)。

```bash
git clone https://github.com/yuewu05/ns_project.git
cd ns_project
```

Windows PowerShell：

```powershell
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements-cpu.txt
.venv/Scripts/python.exe scripts/fetch_assets.py --sources-only
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Linux：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cpu.txt
python scripts/fetch_assets.py --sources-only
python -m unittest discover -s tests -v
```

`--sources-only` 只获取两个固定版本的上游源码，不下载模型和训练数据。没有权重或动作统计量时，真实模型集成测试会明确跳过；协议、配对、数据泄漏防护、统计及图表导出测试仍可执行。GitHub Actions 在 Windows 和 Linux 上执行这组开发检查，**不代表完整实验验证**。

Windows 也可使用 `powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python` 完成环境和源码安装；传入的 Python 须为 3.10。脚本默认安装 CPU 版 PyTorch。详细参数、GPU、网络及复用已有环境的说明见 [DEPENDENCIES.md](docs/DEPENDENCIES.md)。

macOS 使用 `requirements.txt` 安装原生 PyTorch wheel，并使用 CPU；不使用带 `+cpu`／`+cu121` 标签的 Windows/Linux 依赖清单。

## 使用 NVIDIA GPU

GPU 用于冻结 LeWM 的特征提取。刺激渲染、NumPy/scikit-learn 信息分析与 bootstrap 仍使用 CPU。运行设置与实验方案分别保存，`configs/runtime/cuda.json` 默认选择 `cuda:0`、每批编码 16 张图像、2 个 CPU 线程。

```powershell
# 已创建 Python 3.10 虚拟环境时，安装明确的 CUDA 12.1 构建
.venv/Scripts/python.exe -m pip install -r requirements-cuda121.txt
.venv/Scripts/python.exe scripts/fetch_assets.py --sources-only
.venv/Scripts/python.exe run.py doctor --runtime-config configs/runtime/cuda.json --output outputs/gpu_environment.json
# 完整模型资产准备好后
.venv/Scripts/python.exe run.py run --phase smoke --runtime-config configs/runtime/cuda.json --output outputs/smoke_gpu
```

Windows 一键安装可使用 `scripts/setup.ps1 -Python python -Accelerator cuda121`。Linux 使用 `.venv/bin/python` 替换上述 Python 路径。CUDA 请求不可用时会明确报错；不会自动切到 CPU。`--device cuda:1`、`--batch-size 8` 可覆盖运行配置。

完整的预实验／正式实验、多 GPU 设备选择、显存调整、已有 CPU 环境切换，以及 CPU/GPU 数值差异说明见 [GPU 使用指南](docs/GPU.md)。原开发机没有可用 CUDA GPU，尚未完成真实 CUDA 推理验证。

## 运行实验

完整推理还需要官方权重和原训练数据的动作归一化统计量，由各成员在本机获取：

```powershell
.venv/Scripts/python.exe scripts/fetch_assets.py --with-training-data
.venv/Scripts/python.exe scripts/prepare_action_stats.py
.venv/Scripts/python.exe run.py doctor --output outputs/environment.json
.venv/Scripts/python.exe run.py run --phase smoke --output outputs/smoke
.venv/Scripts/python.exe run.py run --phase pilot --output outputs/pilot
```

Linux / macOS 使用 `.venv/bin/python` 替换上述 Python 路径。训练归档约 3.43 GB，内部 HDF5 约 12 GB，下载和解压前请预留磁盘空间。

每条基础轨迹生成 10 个版本：跳跃强度 0、8、16、32、64 px × 原色／变色。预实验默认 30 条独立基础轨迹（300 个片段）。正式配置为 300 条基础轨迹、3000 个片段，按基础轨迹划分 60%／20%／20%。正式实验需先完成预实验并固定方案；命令、指标定义与解释边界见 [实验说明](docs/EXPERIMENT.md)。

**当前验证边界**：原开发机已检查官方环境、权重加载及模型前向接口。分析流程已在合成数值夹具上通过测试。完整动作统计量尚未取得，真实模型的端到端推理与分析尚未运行，不能据此报告检测或信息量结果。历史记录见 [实现与验证记录](docs/IMPLEMENTATION_STATUS.md)；其中 `outputs/` 文件只保存在原开发机，克隆仓库不会包含这些产物。

## GitHub 协作

在功能分支中修改，经 Pull Request 合入 `main`：

```bash
git switch main
git pull --ff-only
git switch -c feat/your-change
# 编辑代码或配置并运行测试
git add README.md wm_surprise configs tests
git diff --cached
git commit -m "Describe the change"
git push -u origin feat/your-change
```

随后在 GitHub 创建 Pull Request，说明变更、测试结果和实验影响。完整流程与结果共享约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。

| 内容 | Git 管理方式 |
|---|---|
| `wm_surprise/`、`scripts/`、`tests/`、`run.py` | 提交代码与检查 |
| `configs/`、`requirements.txt`、`docs/` | 提交可复现参数、依赖清单及说明 |
| `.github/` | 提交自动测试与 PR 模板 |
| `.venv/`、`vendor/` | 本机生成；上游源码由脚本按固定 commit 获取 |
| `assets/`、`data/`、`outputs/` | 本机权重、数据、特征及运行输出；默认忽略 |

分享实验时，在 PR 中记录代码 commit、配置、种子、环境版本和结果链接；需要长期保留的小型结果摘要可放入 `docs/results/`。模型和完整数据使用团队共享存储，不放入普通 Git 提交。

## 文档

- [依赖、CPU/GPU 安装与数据准备](docs/DEPENDENCIES.md)
- [GPU 配置、完整运行流程与排错](docs/GPU.md)
- [实验运行、分析方法与上游引用](docs/EXPERIMENT.md)
- [协作与提交约定](CONTRIBUTING.md)
- [原开发机的实现与验证记录](docs/IMPLEMENTATION_STATUS.md)
