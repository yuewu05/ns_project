# Experiment protocol

Run commands from the repository root after following [dependency setup](DEPENDENCIES.md). On Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## 设计概要

冻结 LeWM 的 192 维预测误差 `e = z_actual − z_predicted` 被视为一群“人工神经元”。每条基础轨迹生成 10 个配对版本：跳跃强度 m ∈ {0, 8, 16, 32, 64} px × 颜色 {原色, RGB 通道置换 `[1,2,0]`}。m = 0 为正常片段；其余版本在第 5 个观测帧对应的微步，把智能体从动作决定的位置沿同一方向移动 m 像素，然后继续执行原动作序列。四种读出共享同一批片段：误差总分 `mean(e²)`、误差向量的群体解码器、相邻帧像素差、训练集选出的最佳单个单元。

| 阶段 | 基础轨迹 | 片段 | 用途 |
|---|---|---|---|
| smoke | 10 | 100 | 检查流程，指标无解释意义 |
| pilot | 30 | 300 | 描述性校准跳跃强度，不进入正式数据 |
| formal | 300 | 3000 | 按基础轨迹 180/60/60 划分训练／验证／测试 |

## 运行

GPU 提取可在 `run` 或 `extract` 命令中加入 `--runtime-config configs/runtime/cuda.json`，设备与批量不放入科学实验方案。完整流程与缓存复用说明见 [GPU 使用指南](GPU.md)。

先执行单元测试和小样本端到端检查：

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe run.py run --phase smoke --output outputs/smoke
```

然后执行预实验，查看各强度下误差总分与像素差的 AUC（`pilot_summary.json`、`pilot_auc.png`）：

```powershell
.venv/Scripts/python.exe run.py run --phase pilot --output outputs/pilot
```

预实验只用于确认强度梯度覆盖“接近机会水平”到“接近饱和”。如修改强度、颜色变换或事件时刻，重新跑预实验。确认后固定正式方案并运行：

```powershell
.venv/Scripts/python.exe run.py freeze-protocol `
  --protocol configs/formal.json `
  --pilot-summary outputs/pilot/analysis/pilot_summary.json `
  --output configs/frozen.json
.venv/Scripts/python.exe run.py run --phase formal `
  --protocol configs/frozen.json --output outputs/formal
```

一次正式推理编码 27000 幅图像（3000 片段 × 9 帧），CPU 用时取决于机器。`--batch-size` 控制编码批大小；`--threads` 写在子命令前，默认 2。`run` 复用已完成且配置、数据、特征哈希一致的阶段；更换方案使用新的输出目录。也可逐阶段使用 `generate`、`extract`、`analyze`、`pilot-summary`，参数见各命令 `--help`。

## 刺激与模型约束

| 要求 | 实现 |
|---|---|
| 强度梯度 × 颜色 | `wm_surprise/stimuli.py`；每条基础轨迹 10 个版本，按颜色优先顺序保存 |
| 状态干预后重新渲染 | 调用官方 `_set_state`，在第 `event_frame × frame_skip = 25` 个微步干预，随后继续同一动作序列 |
| 跳跃方向 | 每条轨迹一个随机方向，对所有强度都合法且留在同一房间；只改变距离，不引入穿墙等第二类异常 |
| 颜色控制 | 全片段统一 RGB 通道置换，不产生片段内突然变色，不改变位置、运动和动作 |
| 原始 LeWM 输入 | 224×224 RGB、ImageNet 标准化、3 帧上下文、5 个动作组成一个动作块 |
| 冻结模型 | 官方 state_dict 严格加载；`eval()`、`requires_grad_(False)`、`inference_mode()` |
| 单步预测 | 每个目标帧用之前 3 个真实观测及动作块做独立预测（teacher forcing），保存第 3–8 帧的误差时间进程 |
| 像素差对照 | 事件帧与前一帧 RGB 均方差，按 `[0,1]` 范围计算 |

清单记录每个版本的跳跃角度、单微步与单观测间隔位移，以及是否超过正常运动可达上限。

## 分析方法

所有超参数和选择（解码器 C 与 PCA 维数、Fisher PCA 维数、最佳单元、示例单元、阈值）只用训练集和验证集决定，测试集只用于报告。

1. **事件对齐响应**：误差总分及单元响应在第 3–8 帧的热图与均值 ± SEM。
2. **调谐与选择性**：对每个单元计算与同轨迹正常片段的配对差，得到强度调谐曲线；`d′_anomaly`（最大强度 vs 正常，同颜色）与 `d′_color`（变色正常 vs 原色正常）。符号翻转置换检验，BH-FDR q = 0.05，单元分为 anomaly_selective / color_selective / mixed / unresponsive / inactive。
3. **熵与互信息**：读出在原色正常验证片段上校准 10% FPR 阈值后二值化，计算 H(R)、H(R|S)、I(S;R) = H(R) − H(R|S)；正常片段上的颜色信息 I(C;R)。连续读出与单个单元另用 8 个等频分箱，并减去标签打乱均值作偏差校正。
4. **线性 Fisher 信息**：相邻强度有限差分，标量读出 `J = f′²/σ²`；群体 `J = f′ᵀΣ⁻¹f′`（训练集拟合 PCA，维数按验证集选择），用 Kanitscheider 等 (2015) 的偏差校正；同一空间内忽略相关的 `J_independent`。读出效率 `η = J_S / J_population`。
5. **信号检测**：ROC、AUC、d′；AUC(m) 拟合 Weibull 神经测量函数 `P(m) = 1 − 0.5·exp(−(m/α)^β)`，α 为阈值强度；固定阈值下各强度命中率及变色正常片段的虚报率。

置信区间来自 2000 次按测试基础轨迹的分组 bootstrap，同一轨迹的 10 个版本一起重采样，各读出共用重采样。bootstrap 条件于已拟合的读出器和固定阈值。主要结果：`α_total − α_population`、`η`、误差总分在变色正常片段上的虚报率。

## 输出

- `stimuli/manifest.json` 与各轨迹 `.npz`：动作、微步状态、10 个版本图像、跳跃角度与位移检查、种子和划分。
- `features.npz`、`features.json`：实际／预测潜在活动、误差及时间进程、像素差、元数据与 SHA256。
- `analysis/metrics.json`：阈值、解码器与 Fisher 维数选择、主要结果、全部估计及 95% CI、单元分类汇总；`estimates.csv` 为同一估计的长表。
- `analysis/scores.csv`（逐片段读出）、`unit_selectivity.csv`、`unit_analysis.npz`、`decoder_selection.json`、`fitted_models.joblib`。
- 图（PNG + PDF）：`conditions`、`response_timecourse`、`tuning_selectivity`、`information`、`unit_information`、`fisher_information`、`unit_fisher_information`、`detection`。
- pilot 只输出 `pilot_summary.json`、`pilot_auc` 和 `conditions`；`run_status.json` 记录完成状态。

## 解释边界

群体解码优于总分，只说明误差向量含有总分未充分利用的跳跃信息；不代表无监督的物理“惊奇”、人类式理解或其他环境中的泛化。结论限于 TwoRoom、这一种跳跃和一种颜色变换。代码不重新训练 LeWM。

## 上游与许可

- [提案指定的 LeWM 仓库](https://github.com/hongqin/leworldmodel)，固定 `bf04d3e8c3752ac24f3692fbc5f4cf50209fa765`。
- [官方 stable-worldmodel / TwoRoom](https://github.com/galilai-group/stable-worldmodel)，固定 `21446f1ede6d5284e981bd7b47f432b994e6d812`。
- [官方 TwoRoom 权重](https://huggingface.co/quentinll/lewm-tworooms) 与 [训练数据](https://huggingface.co/datasets/quentinll/lewm-tworooms)。实际 revision 和文件 SHA256 见下载清单。
- ViT 的构造参数与 [stable-pretraining 的 `vit_hf`](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/backbone/utils.py) 一致，直接构造 Hugging Face ViT 以避免引入训练框架；所有权重严格检查键名和形状。

上游源码保留在 `vendor/`，各自的 MIT 许可随仓库保留。
