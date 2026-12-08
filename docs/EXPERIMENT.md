# Experiment protocol

Run commands from the repository root after following [dependency setup](DEPENDENCIES.md). On Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## 运行

先执行关键约束测试和小样本端到端检查（10 条轨迹、40 个片段；指标仅验证流程）：

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe run.py run --phase smoke --output outputs/smoke
```

然后执行 30 条独立轨迹的预实验（120 个片段），检查刺激与分布：

```powershell
.venv/Scripts/python.exe run.py run --phase pilot --output outputs/pilot
```

预实验不划入正式 train/validation/test，不报告其为独立测试结果。用预实验决定跳跃强度、颜色方式、分析时刻。如修改这些配置，应重新跑预实验。确认配置后，保存其预实验依据并固定正式方案：

```powershell
.venv/Scripts/python.exe run.py freeze-protocol `
  --protocol configs/formal.json `
  --pilot-summary outputs/pilot/analysis/pilot_summary.json `
  --output configs/frozen.json
.venv/Scripts/python.exe run.py run --phase formal `
  --protocol configs/frozen.json --output outputs/formal
```

正式默认 300 条基础轨迹、1200 个片段，180/60/60 条轨迹分别进入训练／验证／测试集。世界模型始终冻结，逻辑回归是唯一训练的预测模型。一次正式推理需要处理 7200 幅图像，CPU 用时取决于机器。参数 `--batch-size` 控制编码批大小；`--threads` 写在子命令前，默认 2，避免小型渲染操作的线程开销。

`run` 支持完成阶段的复用，并校验数据、特征和配置是否一致；中断的未完成阶段重新执行。更换方案使用新的输出目录，不覆盖已有结果。也可以逐阶段使用 `generate`、`extract`、`analyze` 和 `pilot-summary`，具体参数见各命令 `--help`。正式数据须经 `run --phase formal` 的固定方案入口生成。

## 实现与实验约束

| 提案要求 | 实现 |
|---|---|
| 正常／跳跃 × 原色／变色 | `wm_surprise/stimuli.py`；每条基础轨迹保存 A/B/C/D 四个版本 |
| 状态干预后重新渲染 | 调用官方 `_set_state`，在第 15 个微步干预，随后继续执行同一动作序列 |
| 异常超过正常可达范围 | 干预后同时检查一个微步、5 步观测间隔的位移；采样合法位置，保持在同一房间 |
| 颜色变化不改运动 | 全片段使用同一个 RGB 通道置换 `[1,2,0]`，保持像素位置、运动、几何、动作一致 |
| 正常时刻匹配 | 默认第 3 个观测帧作为事件／参考时刻，所有方法共享此时刻 |
| 原始 LeWM 输入 | 224×224 RGB、ImageNet 标准化、3 帧上下文、连续 5 个动作组成一个动作块 |
| 冻结模型 | 官方 state_dict 严格加载；`eval()`、`requires_grad_(False)`、`inference_mode()` |
| 误差总分／向量读出 | `e = actual - predicted`；`mean(e²)`；标准化 + 可选 PCA + L2 逻辑回归 |
| 避免数据泄漏 | 按基础轨迹划分，PCA/标准化/分类器只拟合训练集；C 和 PCA 维数用验证 AUC 选择 |
| 相同目标虚报率 | 正常验证片段两种颜色混合，各方法分别校准 10% FPR；严格 `score > threshold`，平分不增加虚报 |
| 像素差对照 | 相同观测时刻相邻两帧的 RGB 均方差，按 `[0,1]` 范围计算 |
| 置信区间 | 2000 次基础轨迹分组 bootstrap；所有方法共用重采样，保留四版本及重复抽样次数 |
| 单元分析 | 训练集选出 8 个投影潜在层单元，显示测试集响应均值与 SEM，保存选择依据 |

单个观测间隔为 5 个环境微步。`actions[k]` 是从 `pixels[k]` 到 `pixels[k+1]` 的 5 个动作，预测目标帧时仅使用之前的 3 个实际观测及其离开动作块。缓存完整实际活动、预测活动、各时刻误差和事件误差。事件后曲线使用逐时刻真实上下文的单步预测，而非开环滚动预测。

默认变色为全片段统一的通道置换：白色背景、黑色墙保持不变，红色物体变为蓝色。此变换不增加片段内突然变色事件，且像素差平方和在通道置换下不变，是一个可检验的配对控制。结论限于这一种外观变化。

bootstrap 条件于已拟合的分类器和固定的验证阈值，置信区间反映测试基础轨迹的不确定性，不包含重训与阈值估计的不确定性。分数方向固定为“大于阈值判为异常”；不根据测试 AUC 反转分数方向。

## 输出

每个运行目录包含：

- `stimuli/manifest.json`、各轨迹 `.npz`：原始／分块动作、微步状态、四条件图像、种子和划分。
- `features.npz`、`features.json`：潜在活动和误差、元数据、模型／动作统计／数据 SHA256。
- `analysis/metrics.json`、`summary.csv`：整体及原色／变色 AUC、TPR、FPR、95% CI 和相对原始分数的配对 AUC 差。
- `analysis/scores.csv`、`decoder.joblib`、`decoder_selection.json`、`selected_units.json`：逐片段分数、读出器、超参数与单元选择。
- 四组 PNG/PDF 图：`conditions`、`unit_responses`、`score_distributions` 和 `roc_curves`、`color_detection_rates`。
- `run_status.json`：实际完成状态。pilot 只有刺激与描述性分布及 `pilot_summary.json`。

监督解码的改善只支持“误差向量含有总分未充分利用的信息”，不代表无监督物理惊奇、人类式理解或其他环境中的泛化表现。代码不重新训练 LeWM，不添加提案范围外的模型或异常类型。

## 上游与许可

- [提案指定的 LeWM 仓库](https://github.com/hongqin/leworldmodel)，固定 `bf04d3e8c3752ac24f3692fbc5f4cf50209fa765`。
- [官方 stable-worldmodel / TwoRoom](https://github.com/galilai-group/stable-worldmodel)，固定 `21446f1ede6d5284e981bd7b47f432b994e6d812`。
- [官方 TwoRoom 权重](https://huggingface.co/quentinll/lewm-tworooms) 与 [训练数据](https://huggingface.co/datasets/quentinll/lewm-tworooms)。实际 revision 和文件 SHA256 见下载清单。
- ViT 的构造参数与 [stable-pretraining 的 `vit_hf`](https://github.com/galilai-group/stable-pretraining/blob/main/stable_pretraining/backbone/utils.py) 一致，直接构造 Hugging Face ViT 以避免引入训练框架；所有权重严格检查键名和形状。

上游源码保留在 `vendor/`，各自的 MIT 许可随仓库保留。
