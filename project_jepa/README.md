# JEPA 有多像大脑？

## 基于灵长类心理模拟的神经动力学比较研究

神经科学导论 · v2.0 · 2026 年 12 月 20 日

**当球被遮挡时，V-JEPA 2 预测的未来表征能在多大程度上预测猕猴的神经活动？预测器在可见画面已经提供的信息之上，增加了多少解释力？**

沿用 [Nayebi 等，NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/file/df438caa36714f69277daa92d608dd63-Paper-Conference.pdf) 的 Mental-Pong 评价思路。研究对象为两只猕猴的背内侧额叶皮层（DMFC），使用同一批轨迹分开评估。所有视觉网络冻结，监督拟合只发生在线性读出阶段。

| 贡献 | 证据 | 优先级 |
| --- | --- | --- |
| 一　将 V-JEPA 2 纳入已有神经科学评价范式 | 预测特征 → 留出轨迹的 DMFC 响应，同时解码球高度 | 主体 |
| 二　分离视觉编码和预测的贡献 | 可见末块、可见历史、原生预测和联合读出，与原论文的 R3M + LSTM 和运动学对照比较 | 主体 |
| 三　时序机制探索 | 错时对照、早期状态能否读出整个未来 | 主体完成后可选 |
| 独立展示 | 预期违背视频和人类 EEG | 单独汇报 |

[实验方案](refine-logs/EXPERIMENT_PLAN.md) · [计算预算与实测](COMPUTE.md) · [进度与分工](refine-logs/EXPERIMENT_TRACKER.md) · [EEG 展示设计](refine-logs/EEG_DEMO.md)

## 从这里开始

在本目录运行以下命令。建议 Python 3.10 或 3.11、独立环境、系统提供 curl。以下为 Windows PowerShell 示例。已安装配套 PyTorch 的机器可以跳过安装 torch 的一行。CUDA 用户根据驱动选择 [PyTorch 官方安装命令](https://pytorch.org/get-started/locally/)，后续脚本会自动使用可用的 CUDA。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
```

### 1　先跑不需要模型的脑数据检查

```powershell
python fetch_data.py
python prepare.py
python evaluate.py --data cache/mahler.npz --out runs/mahler_baseline
python report.py runs/mahler_baseline
```

[Zenodo 归档](https://zenodo.org/records/13952210)使用 HTTP Range 提取两个文件，保留已完成的分块，重跑时跳过已经通过校验的文件。仅试跑一只时，对前两条命令都加 `--animals mahler`。只允许从可信的作者归档读取 pickle。检查 `cache/*_visible.png`、条件编号、零点和缺失数。轨迹由公开坐标近似重绘。核对清单见[主方案](refine-logs/EXPERIMENT_PLAN.md)。

### 2　用小样本测显存和时间

```powershell
python fetch_models.py source
python extract.py jepa --smoke
python extract.py r3m --smoke
```

这两项只用随机初始化的完整网络测试接口，**不会保存可供论文评分的特征**。正式运行再下载权重。V-JEPA 2 下载约 5.13 GB，R3M + LSTM 约 271 MB。

```powershell
python fetch_models.py jepa
python fetch_models.py r3m
python extract.py jepa --limit 4
python extract.py r3m --limit 4
```

Hugging Face 直连不通时可用 `python fetch_models.py r3m --hf-mirror`，脚本会核对 SHA-256。查看 `cache/*_pilot.json` 中的整轮估计、峰值显存与耗时。抽样缓存不能进入完整评价。若显存紧张先保持默认批量 1。可用 `--device cpu` 强制使用 CPU。

### 3　按动物提取特征并运行主实验

```powershell
foreach ($animal in @("mahler","perle")) {
    python extract.py jepa --data "cache/$animal.npz" --out "cache/${animal}_jepa.npz"
    if ($LASTEXITCODE -ne 0) { throw "JEPA extraction failed" }
    python extract.py r3m --data "cache/$animal.npz" --out "cache/${animal}_r3m.npz"
    if ($LASTEXITCODE -ne 0) { throw "R3M extraction failed" }
    python evaluate.py --data "cache/$animal.npz" --features "cache/${animal}_jepa.npz" "cache/${animal}_r3m.npz" --out "runs/${animal}_main"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
    python report.py "runs/${animal}_main"
}
```

只想先完成第一层时，传给 `--features` 的文件只需包含该动物的 JEPA 缓存。两只动物的 ID、采样时刻和可见坐标哈希均完全一致时可复用一套特征。运行目录需使用新名称，避免覆盖已提交的分析。

## 怎样看输出

| 文件 | 内容 |
| --- | --- |
| `summary.png`、`mean_scores.csv` | 绝对神经预测得分、球高度误差、配对增益图和三轮平均分 |
| `scores.csv` | 各轮、各系统、各目标的 Pearson 相关、相对时间基线的 R² 与 RMSE |
| `contrasts.csv` | 两系统间配对 ΔR² 及轨迹重采样区间、位置误差差值和两种增益的秩相关 |
| `oof_*.npz`、`paired_errors.npz` | 各轮的留出预测、真值、时间均值及逐轨迹误差差值 |
| `run.json`、`splits_*.json` | 数据来源、条件顺序、各折训练及测试行号、正则参数与运行耗时 |

未提供特征时只运行 K（简单运动学）和 DMFC → y 数据检查。输出中 `jepa_pred` 对应单独的原生预测，`jepa_joint` 对应可见历史加预测。R3M 使用同样命名。只有含真实预训练特征的结果才能用于评价相应模型。

## 协作

源码、文档与测试可共享。原始数据、权重、外部代码、特征和中间运行均被忽略。完成复核后可把获准公开的汇总表与图单独放入 results/。保留作者引用、模型版本和数据使用条款。原项目的 LeWM / TwoRoom 结果只用于背景动机。
