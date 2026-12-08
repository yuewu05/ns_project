# 实现与验证记录

这是 2026-12-07 原开发机的历史验证记录，不表示新克隆环境自动具备本机数据或已完成检查。文中 `outputs/`、`.venv/`、`assets/` 和 `vendor/` 默认不提交到 Git；新成员请按 [README](../README.md) 和 [依赖说明](DEPENDENCIES.md) 重建。实际可用状态以各自的 `doctor` 和测试输出为准。

来源：`世界模型异常检测研究提案.docx`（强度梯度 × 颜色、五步分析版本）。

| 要求 | 当前状态 |
|---|---|
| 项目内 Python 环境和依赖 | 已创建 `.venv`，复用 DLenv 的科学计算包；归档读取依赖单独安装到 `.venv` |
| 官方模型与环境源码 | 已下载并固定版本，保留上游许可 |
| 官方 TwoRoom 权重 | 已下载；SHA256、全部 state_dict 键和形状检查通过 |
| 模型冻结与前向接口 | 已检查 eval、禁用梯度；使用明确标记的合成零值归一化动作检查真实权重前向，不报告检测指标 |
| 10 版本配对刺激（5 个跳跃强度 × 2 种颜色） | 已实现；单元测试检查配对、位移、同房间与颜色约束。2026-12-07 生成的四条件 smoke/pilot 刺激属于旧方案，需在新目录重新生成 |
| 四种读出与五步分析（响应、选择性、互信息、Fisher 信息、信号检测） | 已实现；用合成数值夹具验证统计、数据泄漏防护与图表导出，夹具不作为研究结果保留 |
| 官方动作归一化统计 | 未完成：原始训练归档约 3.43 GB，内部 HDF5 约 12 GB，网络读取过慢；未采用近似统计量替代 |
| 真实模型完整 smoke / pilot 推理 | 等待动作统计；没有生成真实检测结果 |
| 正式 300 条轨迹实验 | 代码及配置已实现；待预实验完成、固定方案后执行 |

实际检查结果保存在 `outputs/environment.json`、`outputs/model_interface_check.json`、`outputs/implementation_status.json`。`outputs/smoke`、`outputs/pilot` 中的旧四条件结果与当前协议不兼容，`run` 会因配置不一致拒绝复用，请改用新目录。

恢复执行（在 `project` 目录中）：

```powershell
.venv/Scripts/python.exe scripts/fetch_assets.py --with-training-data --no-proxy --endpoint https://hf-mirror.com
.venv/Scripts/python.exe scripts/prepare_action_stats.py
.venv/Scripts/python.exe run.py doctor --output outputs/environment.json
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe run.py run --phase smoke --output outputs/smoke_v2
.venv/Scripts/python.exe run.py run --phase pilot --output outputs/pilot_v2
```

完整命令及正式实验入口见项目 README。
