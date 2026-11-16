"""Cardinal 工具集的注册（题目 8）。

这道题只关心工具集本身：十个工具都以普通 Python 函数的形式存在，并通过
``cardinal_spec`` 变成 ``ToolSpec``，使 ``run_agent_session(lm, None, config)``
创建一个能正常对话的会话。工具的功能由后续题目实现，因此这里全部是占位。

一个硬约束：创建会话不得读取邮件归档。任何索引都应在工具内部第一次真正
需要时才构建，而不是在 ``build_tools`` 或 ``Session`` 构造时。
"""

from __future__ import annotations

from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.types import AgentConfig, ToolSpec
from functools import partial
from cs329z_hw1 import sandbox

# --------------------------------------------------------------- 十个工具 ----


def search_emails(query: str, k: int = 5) -> str:
    """在邮件归档中检索。"""
    raise NotImplementedError("search_emails 尚未实现")


def read_email(email_id: str) -> str:
    """按 id 读取一封邮件。"""
    raise NotImplementedError("read_email 尚未实现")


def email_qa(question: str) -> str:
    """在邮件归档上做多跳问答。"""
    raise NotImplementedError("email_qa 尚未实现")


def daily_digest(date: str) -> str:
    """汇总某一天的邮件。"""
    raise NotImplementedError("daily_digest 尚未实现")


def search_docs(query: str, k: int = 5) -> str:
    """在文档中检索。"""
    raise NotImplementedError("search_docs 尚未实现")


def read_doc(doc_id: str, start_line: int = 1) -> str:
    """读取一篇文档的片段。"""
    raise NotImplementedError("read_doc 尚未实现")


def run_terminal(cmd: str, config: AgentConfig) -> str:
    """在沙箱工作区里执行一条命令。"""
    result = sandbox.run_terminal(
        cmd,
        workspace=config.workspace,
        timeout=config.terminal_timeout,
    )
    shown = (
        f"exit_code: {result.exit_code}\n"
        f"stdout:\n{result.stdout[:4000]}\n"
        f"stderr:\n{result.stderr[:4000]}\n"
        f"reason: {result.reason}"
    )

    if result.rejected or result.timed_out or result.exit_code != 0:
        raise RuntimeError(shown)

    return shown


def remember(fact: str) -> str:
    """记住一条关于用户的事实。"""
    raise NotImplementedError("remember 尚未实现")


def recall(query: str) -> str:
    """检索此前记住的事实。"""
    raise NotImplementedError("recall 尚未实现")


def ask_user(question: str) -> str:
    """向用户提出一个澄清问题。"""
    raise NotImplementedError("ask_user 尚未实现")


# --------------------------------------------------------------- 注册入口 ----

_DESCRIPTIONS = {
    "search_emails": "Search the email archive and return the best matches.",
    "read_email": "Return one email in full by id.",
    "email_qa": "Answer a question from the email archive.",
    "daily_digest": "Summarize one day of email (date is YYYY-MM-DD).",
    "search_docs": "Search the company documents.",
    "read_doc": "Read a window of one document starting at start_line.",
    "run_terminal": "Run one shell command in the sandboxed workspace.",
    "remember": "Persist one durable fact about the user.",
    "recall": "Search the facts stored with remember.",
    "ask_user": "Ask the human user a clarifying question.",
}


def build_tools(config: AgentConfig) -> list[ToolSpec]:
    """返回全部十个 Cardinal 工具。只注册函数，不读取邮件或文档。"""
    return [
        cardinal_spec("search_emails", _DESCRIPTIONS["search_emails"], search_emails),
        cardinal_spec("read_email", _DESCRIPTIONS["read_email"], read_email),
        cardinal_spec("email_qa", _DESCRIPTIONS["email_qa"], email_qa),
        cardinal_spec("daily_digest", _DESCRIPTIONS["daily_digest"], daily_digest),
        cardinal_spec("search_docs", _DESCRIPTIONS["search_docs"], search_docs),
        cardinal_spec("read_doc", _DESCRIPTIONS["read_doc"], read_doc),
        cardinal_spec("remember", _DESCRIPTIONS["remember"], remember),
        cardinal_spec("recall", _DESCRIPTIONS["recall"], recall),
        cardinal_spec("ask_user", _DESCRIPTIONS["ask_user"], ask_user),
        cardinal_spec(
            "run_terminal",
            _DESCRIPTIONS["run_terminal"],
            partial(run_terminal, config=config),
        ),
    ]


def with_extras(tools: list[ToolSpec], config: AgentConfig) -> list[ToolSpec]:
    """显式工具列表：原样保留，再按配置追加 ask_user、remember、recall。"""
    specs = list(tools)
    names = {spec.name for spec in specs}

    if config.user is not None and "ask_user" not in names:
        specs.append(cardinal_spec("ask_user", _DESCRIPTIONS["ask_user"], ask_user))
        names.add("ask_user")

    if config.memory_dir is not None:
        if "remember" not in names:
            specs.append(cardinal_spec("remember", _DESCRIPTIONS["remember"], remember))
            names.add("remember")
        if "recall" not in names:
            specs.append(cardinal_spec("recall", _DESCRIPTIONS["recall"], recall))
            names.add("recall")

    return specs


"""
思路总结：
    - cardinal.py中提供了工具参数的schema，以及定义了一些工具的参数，但未实现。
      以及提供了一个将工具包装为工具注册表的方法cardinal_spec()。
    - 在用户自己实现的cardinal_tools.py中，对方法进行实现，然后使用cardinal_spec()包装为工具注册表。
      with_extras()中根据配置需要，再添加一些其他工具。
    - 最后在session的init中对工具重新进行构造。
"""
