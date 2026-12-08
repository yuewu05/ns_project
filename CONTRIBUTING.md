# 协作说明

提交信息不自动添加 AI 工具的 `Co-Authored-By` 署名；使用实际贡献者的 Git 作者身份。

本仓库已清理历史中的工具共同作者标签，部分提交哈希因此改变。此前已克隆的协作者建议保留本地未推送改动，再克隆到新目录；有个人提交需要迁移时，基于新的 `main` 迁移这些提交，避免合并旧历史而重新引入已移除的标签。

仓库地址：<https://github.com/yuewu05/ns_project>。`main` 保存团队共享的代码和实验配置，功能开发通过分支和 Pull Request 完成。

## 开始工作

1. 按 [README](README.md) 克隆并配置独立 Python 3.10 环境。
2. 更新主分支：`git switch main`，然后 `git pull --ff-only`。
3. 创建分支，例如 `git switch -c feat/color-analysis` 或 `git switch -c fix/action-alignment`。
4. 修改代码，运行 `python -m unittest discover -s tests -v`，检查暂存内容后提交。
5. `git push -u origin 分支名`，在 GitHub 创建指向 `main` 的 PR。

提交前用 `git diff --check` 检查空白问题，用 `git diff --cached` 确认提交仅含预期文件。GitHub Actions 在 Windows/Linux 的 Python 3.10 CPU 环境安装依赖、获取固定版本源码并运行单元测试。

CI 不下载训练归档和模型。缺少官方权重或动作统计时，模型集成检查会跳过；PR 应区分协议测试通过与真实模型完整推理通过。

## 依赖与上游代码

Python 直接依赖写在 `requirements.txt`，上游源码 commit 写在 `scripts/fetch_assets.py`。修改版本时同步更新 [DEPENDENCIES.md](docs/DEPENDENCIES.md)，说明验证使用的操作系统、Python 和 CPU/GPU。不要提交 `.venv/` 或对 `vendor/` 的未记录修改。

项目使用 `.gitattributes` 统一代码与配置换行，Word 提案等二进制文件按二进制管理。修改 `.docx` 提案时，在 PR 中说明内容变更，便于协作者审阅。

## 实验与结果

修改刺激、跳跃强度、动作时间对齐、轨迹划分、PCA、阈值、信息量估计或 bootstrap 时，说明是否影响与已有结果的可比性。调整刺激强度、颜色变换或分析时刻后，重新做预实验并固定正式方案，避免依据正式测试数据调参。

每次实验使用新的 `outputs/` 子目录。分享结果时记录：

- Git commit 和分支、配置文件及种子。
- Python/依赖版本、设备，以及 `doctor` 检查结果。
- 模型下载清单、动作统计量和特征元数据的哈希。
- 实际轨迹数、完成阶段、指标、置信区间与未完成检查。

`.gitignore` 排除权重、数据、运行输出和本机配置。完整结果放在团队共享存储，在 PR/Issue 中提供链接；小型 CSV/JSON 摘要和解释可放入 `docs/results/`。二进制模型和完整数据不要放入普通 Git 提交。

协作者需由仓库所有者在 GitHub 的仓库访问设置中添加；没有直接写权限时，可 fork 后提交 PR。
