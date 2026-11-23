![Agent Evals: CS329Z Assignment 2](assets/agent-evals.png)

# CS329Z 作业 2：构建一个评测任务

本仓库是作业 2 的起始仓库。

**请先阅读本目录下的讲义 [`cs329z_assignment2_evaluation.pdf`](cs329z_assignment2_evaluation.pdf)。**
讲义列出了所有题目以及评分内容。本文件介绍环境配置、你要运行的命令，以及各文件的位置。

## 目录结构

```text
cs329z_assignment2_evaluation.pdf  # 作业讲义
tasks/humaneval-0/                 # 第 3 节使用的示例 Harbor 任务
writeup/                           # 各节的回答文件与报告模板
check_submission.py                # 列出提交中缺失的内容
pinned_agent.py                    # 固定 mini-SWE-agent 的版本（不要修改）
.env.example                       # .env 的模板
pyproject.toml                     # 固定版本的依赖（Harbor、matplotlib）
uv.lock                            # 可复现的 Python 环境
```

## 环境配置

1. 安装 [uv](https://docs.astral.sh/uv/) 和 Docker。
2. 创建 `.env` 文件并填入你的 API key：

   ```bash
   cp .env.example .env
   ```

   该文件已被 gitignore，不要提交。
3. 安装依赖并检查 Harbor：

   ```bash
   uv sync
   uv run harbor --version
   ```

完整的配置说明见讲义第 2 节。

在 Apple Silicon Mac 上，3.2 节的 SWE-bench 任务需要先执行
`export DOCKER_DEFAULT_PLATFORM=linux/amd64`（见讲义）。

所有命令都在仓库根目录下用 `uv run` 运行。
需要其他包？请使用 `uv add <package>`，而不是 `pip install`。
并提交更新后的 `pyproject.toml` 和 `uv.lock`。

## 提交前

检查所有预期文件和运行产物是否就位：

```bash
uv run python check_submission.py
```

它会列出缺失的内容以及回答中未填写的占位符。

然后通过 GitHub 集成把仓库上传到 Gradescope（截止 11/23）。
请将仓库设为私有。

## 致谢

本作业由 John Yang 为 Stanford CS329Z《Engineering AI Agents》课程设计并构建，
Claude Opus 5.5 提供了大量帮助。感谢各位对本作业提出想法和反馈的人，
尤其要感谢 Michael Ryan、Diyi Yang、Shreyas Sharma 和 Anantharaman Iyer。

如果你想在自己的课程中使用本作业，欢迎在简要署名后使用。
本作业以 MIT 许可证发布（见 `LICENSE`）。
