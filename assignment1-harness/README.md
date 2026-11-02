# CS329Z 作业 1：构建 Agentic Harness

这是作业 1 的起始仓库。
讲义说明了每一道题、评分内容，以及哪些设计决策由你来做。本文件介绍环境准备、你会运行的命令，以及各个文件的位置。
Agent工作时只进行**只读分析**，默认不进行代码编写的工作，除非用户明确要求。

## 环境准备

1. 安装 `uv`，它负责管理 Python 和依赖：
   https://docs.astral.sh/uv/getting-started/installation/

   本作业需要 Python 3.11 或更高版本。如果你没有，`uv` 会安装一个。支持 macOS、Linux 和 Windows。在 Windows 上，还需要安装 Git for Windows（https://git-scm.com/download/win，使用默认选项）：终端沙箱使用它自带的 `bash.exe` 运行命令，而且 Windows 上没有操作系统级隔离环境（参见下文“终端沙箱”）。WSL 也可以使用，并能提供 Linux 隔离环境。
2. 创建 `.env` 文件并填入你的 API 密钥：

   ```sh
   cp .env.example .env
   ```

   打开 `.env`，填写 `OPENROUTER_API_KEY`。该文件已被 gitignore。不要提交它。
3. 解压电子邮件归档。它以 `data/emails.jsonl.gz`（19 MB）随仓库提供。该命令会校验其校验和，并解压到 `data/emails/emails.jsonl`（58 MB）：

   ```sh
   uv run python data/download.py
   ```
4. 运行测试。在起始状态下，每个测试都会因 `NotImplementedError` 而失败：

   ```sh
   uv run pytest
   ```

请在仓库根目录用 `uv run` 运行所有命令。第一次 `uv run` 会在 `.venv/` 中创建环境。

## 测试

`tests/` 下的同一批文件中包含两类测试。

**确定性测试**默认运行，不调用模型。当你的代码需要模型时，它们会传入 `ScriptedLM`，这是一个按固定回复列表重放的替身。

```sh
uv run pytest                          # 所有确定性测试
uv run pytest tests/test_priority.py   # 一道题
```

**实测（live）测试**调用真实模型，并将你的结果与 `tests/thresholds.py` 中的阈值比较。它们会产生费用。

```sh
uv run pytest -m live -s                          # 所有实测测试
uv run pytest tests/test_priority.py -m live -s   # 一道题
```

一次实测测试耗时从几秒到几分钟不等（`priority` 会发起 60 次模型调用，约一分钟），pytest 在等待期间不会输出任何内容。`-s` 会让每个测试打印其得分以及你的代码做错的条目，无论测试是否通过。

迭代过程中，`CS329Z_EVAL_SLICE=N` 可让每个实测测试只在其前 N 个条目上运行。你可以在命令行或 `.env` 中设置：

```sh
CS329Z_EVAL_SLICE=5 uv run pytest tests/test_priority.py -m live -s
```

## 查看流水线的产出

测试报告的是分数。要查看输出本身，请在真实数据上运行流水线：

```sh
uv run python -m cs329z_hw1.show priority em-12167              # 一封邮件的标签和理由
uv run python -m cs329z_hw1.show digest 2001-06-22 --labels --limit 30   # 摘要，以及每个标签
uv run python -m cs329z_hw1.show bm25 "larchfield audit"                 # 查询得分最高的邮件及其分数
uv run python -m cs329z_hw1.show email_qa "Who leads the Basin Analytics move?"
uv run python -m cs329z_hw1.show search_docs "parental leave"
uv run python -m cs329z_hw1.show memory .lm_cache/chat_memory             # chat.py 的 agent 已存储的内容
uv run python -m cs329z_hw1.show memory                                   # 评估运行后每个 persona 的记忆
```

每条命令都会打印结果，以及模型调用的费用和时间。代码不变时重复运行是免费的。

## 模型调用与费用

所有模型调用都经过 `cs329z_hw1.llm.LM`：输入是 `{"role", "content"}` 消息列表，输出是一个字符串。

```python
from cs329z_hw1.llm import LM

lm = LM()            # grading model, openai/gpt-6-luna
judge = LM("judge")  # the evaluation's judge model, openai/gpt-6-sol
text = lm([{"role": "user", "content": "Say hello."}])
```

该封装完成三件事：

- **缓存。** 每条回复都存储在 `.lm_cache/` 下，以模型、采样设置和完全一致的消息为键。重复完全相同的调用会返回已存储的回复，不产生费用。
- **账本。** 每次实际到达提供方的调用都会连同 token 数量和费用追加到 `.lm_cache/ledger.jsonl`。用以下命令按模型和标签（测试套件会给每次调用打上测试名称标签）打印总计：

  ```sh
  uv run python -m cs329z_hw1.llm
  ```
- **预算。** 我们发给你的密钥在我们这边有消费上限，达到上限后调用会失败。`CS329Z_BUDGET_USD`（在 `.env` 或环境中设置）是你给自己设的第二道上限：一旦账本总额达到该值，封装会抛出 `BudgetExceeded` 而不是发起调用，因此失控的循环会在密钥额度耗尽前停止。缓存中的回复仍会正常返回。

删除 `.lm_cache/` 会同时删除缓存和账本。

## 如何完成一道题

你的代码可以放在 `cs329z_hw1` 包内的任何位置，而测试只能通过 `cs329z_hw1/adapters.py` 中的函数访问它；这些函数以 stub 形式提供，会抛出 `NotImplementedError`。

对每道题：

1. 在讲义中阅读题目。
2. 打开 `cs329z_hw1/adapters.py` 中它指定的 adapter。该 adapter 的类型提示和 docstring 就是测试使用的确切签名。
3. 在你的包中实现相应功能，例如放在 `cs329z_hw1/pipelines/priority.py`。
4. 将 stub 的函数体替换为对你代码的调用：

   ```python
   def run_priority(email, lm):
       from cs329z_hw1.pipelines.priority import classify_priority
       return classify_priority(email, lm)
   ```
5. 运行该题的测试，先确定性测试，再实测测试。

确定性测试就是我们要求的全部错误处理清单（空回复、格式错误的回复、被截断的工具调用、抛出异常的工具）。测试中没有的、设计备忘录中也没有要求的内容都不会被评分。

跨越 adapter 边界的类型（`Email`、`ToolSpec`、`ToolCall`、`ToolResult`、`ParsedResponse`、`AgentConfig`、`AgentResult` 等）定义在 `cs329z_hw1/types.py` 中。请按原样使用它们。

## 仓库结构

标记为 *provided* 的文件是课程代码，评分时会替换为它自己的副本，因此可以阅读但不要修改。标记为 *read* 的文件定义了你所依赖的接口，或测试所检查的规则，每个都值得在首次使用它的题目之前阅读。

```
README.md  pyproject.toml  .env.example
cs329z_hw1/                               你的包：你写的每个文件都放在这里
  adapters.py           yours     read  测试唯一调用的文件；初始为 stub
  pipelines/            yours           第 1 部分（初始为空）
  agent/                yours           第 2 部分（初始为空）
  llm.py                provided  read  LM、ScriptedLM、缓存、账本、预算
  types.py              provided  read  你的代码与测试共享的数据类型
  tokens.py             provided  read  count_tokens、count_message_tokens（每个 token 4 个字符）
  tokenizer.py          provided        tokenize()，BM25 必须使用的分词器
  data.py               provided  read  load_emails()、emails_on()、email_text()、load_docs()
  sandbox.py            provided  read  run_terminal()、make_workspace()
  cardinal.py           provided  read  agent 工具的名称和参数 schema
  user.py               provided  read  UserIO、ScriptedUser、ConsoleUser
  chat.py               provided        与你的 agent 进行终端对话
  show.py               provided        在真实数据上运行一个第 1 部分流水线并打印结果
  simulation/           provided        模拟用户、评审器、评估运行器（见其 README.md）
tests/                                    提供：可读，不可修改；评分时丢弃
  conftest.py           provided
  helpers.py            provided
  thresholds.py         provided        实测测试的通过阈值
  test_*.py             provided  read  每道题一个文件；阅读你当前正在做的那个
  fixtures/             provided        金标准标签、脚本化会话、personas
data/
  docs/                 provided        Cardinal Energy 文档
  emails.jsonl.gz       provided        电子邮件归档，已压缩
  download.py           provided        校验并解压归档
  source.json           provided        归档的校验和
  priority_rubric.md    provided  read  金标准优先级标签的分配方式
  emails/                         由 download.py 解压，已 gitignore
```

你可以在 `cs329z_hw1/` 内添加文件和子包。评分时会把你的整个 `cs329z_hw1/` 包复制到一个干净的起始仓库中，并丢弃其他所有内容，因此放在 `tests/` 下或包外任何位置的辅助文件在评分时都不存在。不要向 `pyproject.toml` 添加依赖；NumPy 已经是其中之一，你可以在任何地方使用它。

## 终端沙箱

`cs329z_hw1.sandbox.run_terminal(cmd)` 为你的 agent 运行一条 shell 命令。使用之前请阅读 `cs329z_hw1/sandbox.py`。其模块 docstring 列出了每一层拦截什么、不拦截什么。其中一层是操作系统级隔离环境，并非每台机器上都可用。要查看你的机器使用哪一种：

```sh
uv run python -c "from cs329z_hw1 import sandbox; print(sandbox.jail())"
```

它会打印 `sandbox-exec`（macOS）、`bwrap`（Linux，已安装并允许使用 bubblewrap）或 `none`。当结果为 `none` 时，运行 `python3` 的命令可以访问网络以及你的账户能访问的任何文件。在 Linux 上，你可以用包管理器安装 bubblewrap（例如 `sudo apt install bubblewrap`）。

在 Windows 上它始终打印 `none`：那里没有操作系统隔离环境，因此白名单、清理过的环境和超时是仅有的限制。shell 和允许的程序（`grep`、`sort`、`awk` 等）来自 Git for Windows，因此必须安装它；否则每条命令都会被拒绝，并给出相应提示。命令按 Linux 写法书写（`grep`、`wc -l`、管道、`python3 -c '...'`）；`python3` 是 `uv` 安装的 Python，不包含本项目的包。命令输出中的换行符会被统一为 `\n`。

每条命令都在一个包含 `emails.jsonl` 和 `docs/` 的工作区目录中运行。不接受 here-document（`<<EOF`）；多行 Python 请写成 `python3 -c '...'`。

## 模拟用户评估

```sh
uv run python -m cs329z_hw1.simulation --slice 3   # 前 3 个 persona
uv run python -m cs329z_hw1.simulation             # 所有公开 persona
```

它会将 `tests/fixtures/personas/` 中的每个 persona 与 `run_agent_session` 背后的 agent 进行对局，并将对话保存在 `runs/` 下。将其他目录作为第一个参数传入即可使用其他 persona。选项见 `uv run python -m cs329z_hw1.simulation --help`。

## 与你的 agent 对话

一旦 `run_agent_session` 可以工作，你就可以在终端中与你的 agent 对话。

```sh
uv run python -m cs329z_hw1.chat [--mode confirm|auto] [--memory-dir DIR]
```

## 致谢

本作业由 Michael Ryan 为斯坦福 CS329Z《Engineering AI Agents》课程设计并构建，Claude Fable 5.1 提供了大量帮助。我们感谢许多为本作业提供想法和反馈的人。特别感谢 Houjun (Jack) Liu、Owen Queen、Shreyas Sharma 和 Anantharaman Iyer 完成了本作业的初版并提供了宝贵反馈。

如果你想在自己的课程中使用本作业，只需注明出处即可。它依据 MIT 许可证发布（见 `LICENSE`）。
