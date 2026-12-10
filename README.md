# Engineering AI Agents（Stanford CS329Z）工程实践与评测仓库

本仓库沉淀 Stanford CS329Z《Engineering AI Agents》课程的工程实现与评测材料，涵盖 **Agentic Harness 底层框架构建** 与 **容器化 Agent 任务评测** 两大核心模块。两个子项目相互独立，分别维护各自的 `.venv`、`.env` 与依赖锁定文件。

## 项目亮点与目录总览

| 模块目录               | 核心内容                                                  | 关键工程能力                                                 |
| :--------------------- | :-------------------------------------------------------- | :----------------------------------------------------------- |
| `assignment1-harness/` | **Agentic Harness 框架**：LLM 检索流水线 + Cardinal Agent | Tool Registry 与调用协议、持久化记忆、BM25 检索、LLM 缓存与预算熔断 |
| `assignment2-evals/`   | **Agent 评测基准**：Docker 化任务定义与 Trajectory 分析   | Harbor 容器化评测编排、SWE-bench 跨平台运行、任务构建与产物校验 |

根目录 `.gitignore` 已统一排除 `.env`、`.venv/`、本地缓存、解压数据与讲义 PDF，确保密钥与本地运行产物不进入版本控制。

## 模块一：Agentic Harness（`assignment1-harness/`）

实现了一套可扩展的 Agent 运行时底座与邮件/信息处理流水线，核心包位于 `assignment1-harness/cs329z_hw1/`：

- **统一适配契约（`adapters.py`）**：作为自动化测试的唯一入口，严格锁定对外函数签名，实现底层 Agent 逻辑与评测框架的解耦。
- **检索与分类流水线（`pipelines/`）**：实现优先级分类、BM25 文本检索等模块，支撑高信噪比的上下文召回。
- **Agent 运行时（`agent/`）**：包含工具注册表（Tool Registry）、标准化工具调用协议、多轮会话循环（Session Loop）、Cardinal 工具集以及跨会话持久化记忆。
- **LLM 网关与成本治理（`cs329z_hw1.llm.LM`）**：统一收口模型调用，内置本地响应缓存（`.lm_cache/`）、精细化费用账本以及基于 `CS329Z_BUDGET_USD` 的预算上限控制。

### 本地运行与验证

> **测试状态**：确定性单元测试已全部通过；Live 实测需配置有效的 `OPENROUTER_API_KEY`。

```bash
cd assignment1-harness
cp .env.example .env          # 填写 OPENROUTER_API_KEY
uv run python data/download.py

uv run pytest                 # 运行确定性测试（默认，无模型费用）
uv run pytest -m live -s      # 运行真实模型实测（受预算上限保护）
```

关于查看流水线输出、启动 Agent 交互式对话及运行模拟评测的详细命令，请参见 `assignment1-harness/README.md`。

## 模块二：Agent Evals（`assignment2-evals/`）

围绕标准基准（如 SWE-bench）与自定义任务构建容器化 Agent 评测环境，目录结构如下：

- **`tasks/`**：评测任务定义（包含示例任务与扩展任务集）。
- **`writeup/`**：评测分析报告与实验记录，运行产物统一归档于 `writeup/3_run_example_tasks/artifacts/`。
- **`check_submission.py`**：本地目录结构与评测产物完整性校验脚本。

### 环境配置与运行

运行本模块需预先安装 Docker（Windows 需安装 Docker Desktop）。若在 Apple Silicon Mac 上运行 SWE-bench 相关任务，需先指定平台架构：

```bash
export DOCKER_DEFAULT_PLATFORM=linux/amd64
```

初始化环境并校验依赖：

```bash
cd assignment2-evals
cp .env.example .env
uv sync
uv run harbor --version
uv run python check_submission.py
```

## 工程约定与环境要求

- **包管理规范**：全仓库统一使用 `uv` 管理虚拟环境与依赖。执行脚本请使用 `uv run`，新增依赖请使用 `uv add`，避免直接使用 `pip install`。
- **系统依赖**：Windows 环境需安装 Git for Windows；`assignment2-evals` 模块依赖 Docker Desktop。
- **本地产物隔离**：`.env`、`.lm_cache/`、解压后的原始邮件数据集及 `runs/` 均属于本地运行产物，请勿提交至远程仓库。
