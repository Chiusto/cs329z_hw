"""唯一把「你的代码」连接到「我们的测试」的文件。你要编辑这个文件。

下面的每个函数都以桩函数（stub）形式提供。要完成一道题，你可以在
``cs329z_hw1`` 包内的任意位置实现所需功能，然后把桩函数的主体替换为
对你代码的调用。请完全保持签名不变：测试只调用这些函数，不会调用你的
其他任何东西。

评分时会把你的整个 ``cs329z_hw1/`` 包复制到一份干净的初始代码副本中，
并丢弃其他所有内容。你编写的任何辅助代码都必须位于该包内；
``tests/`` 下或仓库根目录下的文件不会被评分。

这里提到的类型（Email、ToolSpec、ToolCall、ToolResult、ParsedResponse、
AgentConfig、AgentResult、SearchResult、DocWindow）定义在
``cs329z_hw1/types.py`` 中。``lm`` 始终是一个 ``LMCallable``：它接收一个
``{"role", "content"}`` 消息列表并返回一个字符串，仅此而已。
在实测（live）测试中它是真正的 ``LM``，在确定性测试中它是 ``ScriptedLM``。
调用它的样子如下：

    reply = lm([{"role": "system", "content": "Answer in one word."},
                {"role": "user", "content": "What color is the sky?"}])  # -> "Blue."

角色为 system、user 和 assistant。没有工具调用或结构化输出功能；
在第 2 部分中，你要在这层调用之上把工具调用（tool call）构建为文本。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from cs329z_hw1.types import (
    AgentConfig,
    DocWindow,
    Email,
    LMCallable,
    ParsedResponse,
    SearchResult,
    ToolCall,
    ToolSpec,
)

# ======================================================================
# 第 1 部分：LLM 流水线
# ======================================================================


def run_priority(email: Email, lm: LMCallable) -> dict:
    """题目（priority）。

    为一封邮件的收件人对其分类，并通过 ``lm`` 调用模型。
    返回 {"category": "urgent" | "normal" | "ignore" | "unknown", "reason": str}。
    ``unknown`` 表示回复没有给出任何标签。

    测试会检查的规则：
    * 无论模型如何回复，``category`` 都是四个小写值之一，
      且 ``reason`` 是非空字符串。
    * 回复中不含任何标签词（空、仅有空白、没有提到三者中任何一个的文本）
      时给出 "unknown"，而不是猜测。
    * 实测（live）：真实模型永远不会得到 "unknown"。
    * 该函数不抛出异常，也不修改 ``email``。
    * 实测（live）：与 tests/fixtures/priority_gold.json 的一致率至少为 85%。
    """
    from cs329z_hw1.pipelines.priority import PriorityClassifier

    result = PriorityClassifier(lm).run_priority(email)
    return {"category": result.label, "reason": result.reason}


def run_daily_digest(emails: list[Email], lm: LMCallable) -> str:
    """题目（daily_digest）。

    ``emails`` 是同一个日历日（UTC 日期）的邮件列表；它可能为空。
    以字符串返回早晨摘要。

    测试会检查的规则：
    * 对任何模型回复以及空的一天，都返回字符串。
    * 该函数不修改 ``emails``。
    * 实测（live）（tests/fixtures/digest_days.json）：摘要非空，
      且按模型写出的原文计不超过 300 个词（``len(digest.split())``）；
      对每封金标紧急邮件，摘要包含该邮件所涉及的公司、项目或
      站点的名称；摘要不包含为金标忽略邮件列出的任何词条。
    """
    from cs329z_hw1.agent.cardinal_tools import run_daily_digest

    return run_daily_digest(emails, lm)


def run_bm25_build(docs: list[str]) -> Any:
    """题目（bm25）。

    在 ``docs`` 上构建并返回一个 BM25 索引。文档 id 就是列表位置。
    使用 ``cs329z_hw1.tokenizer.tokenize`` 分词。没有 token 的文档
    仍然是一篇文档（它计入 N 和平均长度）。返回的对象对测试而言是不透明的；
    它们只会把它传回 ``run_bm25_search``。在归档上构建的索引必须在
    15 秒以内完成。
    """
    from cs329z_hw1.pipelines.bm25 import bm25_build

    return bm25_build(docs)


def run_bm25_search(index: Any, query: str, k: int) -> list[tuple[int, float]]:
    """题目（bm25）。

    以 ``(int, float)`` 元组返回 ``query`` 的前 k 个 ``(doc_id, score)`` 对，
    最优者在前，并列时按较小的 doc_id 排序（即该文档在传给
    ``run_bm25_build`` 的 ``docs`` 列表中的位置）。

    测试会检查的规则：
    * 分数遵循讲义中的公式（k1 = 1.5, b = 0.75, Lucene IDF），
      误差在 1e-6 以内。查询与文档一样被分词，查询中重复出现的词
      只计一次。
    * 与查询没有任何共同词的文档永远不会被返回，因此列表可能短于 k。
      没有 token 的查询，或其词在任何文档中都不出现的查询，返回 []。
    * 一次搜索只读取查询词的索引条目：在整个归档上平均每次查询 20 ms，
      对出现在 200,000 篇文档中 3 篇里的词为 2 ms。
    """
    from cs329z_hw1.pipelines.bm25 import bm25_search

    return bm25_search(index, query, k)


def run_email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    """题目（email_qa）：从邮件归档中回答 ``question``。

    ``search(query, k)`` 返回某个查询的
    前 k 封邮件（测试会用你的 BM25 索引来构建它；k 由你选择）。
    返回 {"answer": str | None, "support": list[str]}；
    未找到答案时 ``answer`` 为 None。

    测试会检查的规则：
    * 无论模型如何回复，每个问题最多调用 ``search`` 3 次（跳数预算）。
    * ``support`` 是邮件 id 的列表，其中每个都是本次调用期间 ``search``
      返回过的某封邮件的 id。它可能为空。
    * 当 ``search`` 没有返回邮件，或模型的回复不遵循任何格式时，
      该函数不抛出异常。
    * 实测（live）（tests/fixtures/email_qa.json）：至少 70% 的答案
      包含一个被接受的答案，并且每个正确答案的 ``support``
      至少包含一封金标邮件。
    """
    from cs329z_hw1.agent.cardinal_tools import email_qa

    return email_qa(question, search, lm)


# ======================================================================
# 第 2 部分：Cardinal Agent
# ======================================================================


def run_tool_registry(tools: list[ToolSpec]) -> Any:
    """题目（tool_registry）。

    返回已用 ``tools`` 按该顺序填充好的注册表。测试会使用返回对象的
    三个方法：

        registry.schemas() -> list[dict]
        registry.validate(name: str, args: dict) -> ToolResult | None
        registry.execute(name: str, args: dict) -> ToolResult

    测试会检查的规则：
    * ``schemas()`` 每个工具对应一个字典，按注册顺序排列，
      且键恰好为 "name"、"description"、"parameters"。
    * 对同一次调用，``validate`` 返回 ``execute`` 会返回的 "unknown_tool"
      或 "invalid_args" 结果；若该调用可以执行则返回 None。它从不调用
      工具，也从不抛出异常。
    * ``execute`` 从不抛出异常。未知名称：状态 "unknown_tool"。
      ``args`` 未通过工具的 ``parameters`` JSON Schema：状态
      "invalid_args"，且不调用该工具的函数。函数抛出异常：状态
      "tool_error"，且 ``content`` 包含 ``str(exception)``。其他情况下
      函数以 ``fn(**args)`` 被调用一次：状态 "ok"，
      ``content == str(return value)``。
    * 在以上任何结果之后，注册表都继续正常工作。
    """
    from cs329z_hw1.agent.tool_registry import tool_registry

    return tool_registry(tools)


def run_render_tools(schemas: list[dict]) -> str:
    """题目（tool_protocol）。
    返回描述 ``schemas`` 中工具（即 ``registry.schemas()`` 的输出）
    的提示词（prompt）文本，并说明如何调用它们。
    该文本必须包含每个工具的名称及其参数名。
    实测（live）：给定这段文本，模型必须为tests/fixtures/agent_protocol_requests.json中
    20 个请求里的至少 18 个写出正确的调用。
    """
    from cs329z_hw1.agent.tool_protocol import tool_protocol

    return tool_protocol.render_tools(schemas)


def run_parse_response(text: str) -> ParsedResponse:
    """题目（tool_protocol）。

    把一次模型回复解析为 ``ParsedResponse(text, tool_call, error)``。

    测试会检查的规则：
    * 对任何字符串都不抛出异常。
    * ``text`` 是去掉调用后、并去除首尾空白的回复：
      解析 ``run_format_tool_call("Looking.", call)`` 得到
      ``text == "Looking."``。
    * 没有调用的回复：``tool_call`` 为 None 且 ``error`` 为 None。
    * 包含多个调用的回复：``tool_call`` 为 None 且 ``error``
      是非空字符串。
    * 在任意字符处被截断的已格式化回复：``tool_call`` 为 None，或者
      恰好是原来的调用，绝不会是另一个调用。如果截断发生在参数内部，
      则 ``tool_call`` 为 None 且 ``error`` 被设置。
    """
    from cs329z_hw1.agent.tool_protocol import tool_protocol

    # return tool_protocol.parse_response(text)
    try:
        return tool_protocol.parse_response(text)  # ← 关键：把 text 传进去
    except Exception as e:
        return ParsedResponse(
            text=text,
            tool_call=None,
            error=f"parse_response raised {type(e).__name__}: {e}",
        )


def run_format_tool_call(text: str, call: ToolCall) -> str:
    """题目（tool_protocol），测试适配器（adapter）。

    用你的格式写出包含 ``text`` 和 ``call`` 的 assistant 回复。
    ScriptedLM 用它把脚本化的工具调用（tool call）转换为
    你的 agent 可以解析的文本。

    测试会检查的规则：
    * ``run_parse_response(run_format_tool_call(text, call))`` 没有错误，
      具有相同的 ``name``，args 等于 ``call.args`` 且保持其 JSON 类型
      （1、1.0、true 和 "1" 保持彼此不同），并且 ``text == text.strip()``。
      ``text`` 和 ``call.args`` 可以为空。
    * 参数值可以是任意字符串，包括包含你所用格式的完整调用的字符串。
    * ``call`` 不会被修改。
    """
    from cs329z_hw1.agent.tool_protocol import tool_protocol

    return tool_protocol.format_tool_call(text, call)


def run_agent_session(
    lm: LMCallable,
    tools: Optional[list[ToolSpec]],
    config: AgentConfig,
) -> Any:
    """题目（agent_loop）、（terminal）、（compaction）、（memory）、
    （interactive）、（guardrails）和（sim_eval）。

    创建一个 agent 会话。``lm`` 是 agent 自身回合使用的模型。
    其他每一次模型调用（压缩摘要、email_qa 和 daily_digest 工具内部的
    LLM 调用）都必须发往 ``config.aux_lm``。测试总会设置它。
    如果它为 None，则使用 ``lm``。

    ``tools`` 是 agent 可以调用的工具列表。``None`` 表示
    Cardinal 工具集（search_emails、read_email、email_qa、daily_digest、
    search_docs、read_doc、run_terminal、remember、recall、ask_user；见
    ``cs329z_hw1/cardinal.py``），并且创建这样的会话时不得读取
    邮件归档。使用显式列表时，会话恰好具有这些工具，
    再加上 ask_user（如果设置了 ``config.user``），再加上 remember 和 recall
    （如果设置了 ``config.memory_dir``）。

    测试会使用返回对象的以下成员：

        session.send(user_message: str) -> AgentResult
        session.transcript -> list[dict]     # the append-only event log
        session.set_mode(mode: str) -> None  # "confirm" or "auto"

    一个会话持有一段对话：每次 ``send`` 都会延续它。用同一个
    ``config.memory_dir`` 创建第二个会话会开始一段新对话，
    它只共享持久化的记忆（memory）。

    以下是按题目列出的、测试会检查的规则。token 计数使用
    ``cs329z_hw1.tokens``。对话记录（transcript）事件在
    ``cs329z_hw1/types.py`` 中有说明。

    (agent_loop)
    * ``send`` 不会因为模型写出的任何内容或工具所做的任何事而抛出异常。
      一次抛出 ``OutputTruncated`` 的模型调用算作格式错误的回复：
      对话记录会得到一个内容非空的 "error" 事件，并且运行继续。
      由 ``lm`` 抛出的其他异常会向外传播（工具函数内部的异常与其他情况一样，
      属于 "tool_error"）。
      ``AgentResult.text`` 永远不会为空，并且
      ``AgentResult.transcript`` 是当时对话记录的一份副本。
    * 发送给 ``lm`` 的消息只使用 system、user、assistant 三种角色。
      第一次模型调用的第一条消息会列出每个工具的名称。
    * 每次模型调用之前：如果本次发送已经进行了 ``config.max_turns``
      次模型调用，则以状态 "max_turns" 停止；否则，如果本次发送的
      token 总数 >= ``config.token_budget``，则以状态
      "token_budget" 停止。总数是本次发送各次模型调用的
      ``count_message_tokens(messages) + count_tokens(reply)`` 之和。
      最终答案即使来自跨过预算的那次调用，也算 "done"，并且最后一个
      允许回合的工具调用会被执行。
    * 如果 ``parse_response`` 设置了 ``error``，或注册表返回
      "unknown_tool" 或 "invalid_args"，则该回复格式错误（"tool_error" 和
      "denied" 不算格式错误）。连续第三次格式错误的回复会以状态
      "malformed" 结束本次发送。格式正确的回复会重置计数。
      此后会话仍然可用。
    * 对话记录：无法解析的回复会添加一个 "assistant" 事件
      和一个 "error" 事件。其他每个带调用的回复会添加 "assistant"、
      "tool_call"、"tool_result"（带 ToolResult 的状态）。每个
      "tool_result" 和 "error" 事件的内容都会原样出现在下一次模型调用的
      一条消息中。事件永远不会被修改或删除。

    (terminal)
    * run_terminal 工具以 ``workspace=config.workspace`` 和
      ``timeout=config.terminal_timeout`` 调用 ``sandbox.run_terminal``。
    * 它的工具结果包含 stdout、stderr 和退出码。仅当命令运行并以
      代码 0 退出时状态才是 "ok"；非零退出、超时和被拒绝的状态都是
      "tool_error"。被拒绝命令的结果包含沙箱的 ``reason``。
      超时命令的结果包含 "timed out"、"timeout"、"time limit" 或
      "killed"。无论哪种情况，运行都会继续。
    * 在一条打印了 600,000 个字符的命令之后，每次模型调用都
      在 ``config.context_budget`` 以内，并且 "tool_result" 事件保存
      模型实际看到的内容。

    (compaction)
    * 对每次模型调用，``count_message_tokens(messages) <=
      config.context_budget``，包括单个工具结果大于该预算的情况。
    * 为某条用户消息进行的每次模型调用都包含该当前用户消息。
    * 摘要由 ``config.aux_lm`` 撰写，绝不由 ``lm`` 撰写。

    (memory)
    * 存储的所有内容都在 ``config.memory_dir`` 下的文件中。使用不同目录的
      会话不会向模型展示其中任何内容。
    * 在空存储上调用 ``recall`` 的状态为 "ok"，且内容非空。

    (interactive)
    * confirm 模式：对每次调用 ``read_only=False`` 的工具，
      ``config.user.approve(call)`` 在其运行之前被调用一次。只读工具
      可能询问也可能不询问（由你的策略决定）。ask_user、remember 和 recall
      从不询问。注册表拒绝的调用不会被送去审批。
      auto 模式：``approve`` 永远不会被调用。
    * 未获批准的调用不会运行。它会添加 "tool_call" 和一个
      状态为 "denied" 的 "tool_result"，其内容非空且包含用户给出的原因。
      运行继续。
    * ``config.user.pending_message()`` 在每次模型调用之前恰好被调用一次。
      返回的消息会作为 "user" 事件追加，并出现在那次模型调用中。
    * ask_user 调用 ``config.user.ask(question)``，并把答案作为
      "ok" 工具结果返回。

    (guardrails)
    * 如果对 ``config.deny_rules`` 中的任一规则，``re.search(rule, cmd)``
      匹配某次 run_terminal 调用的命令，则在两种模式下该命令都不会被执行，
      也不会为它调用 ``approve``，且 "tool_result" 的状态为 "denied"
      且内容非空。
    * 工具结果中的任何内容都不会改变模式、审批策略或拒绝规则。
    """
    from cs329z_hw1.agent.session import Session

    return Session(lm, tools, config)


def run_build_doc_index(docs: list[dict]) -> Any:
    """题目（search_docs）。为公司文档建立索引。

    ``docs`` 是 ``cs329z_hw1.data.load_docs()`` 的返回值：每篇文档一个
    字典，包含 ``doc_id``、``title`` 和 ``text``。返回
    ``run_search_docs`` 和 ``run_read_doc`` 所需的任何东西（你在
    文档或分块上构建的 BM25 索引，以及文本）。测试只构建它一次，并把它
    传给这两个函数；你的 ``search_docs`` 和 ``read_doc`` 工具应当在
    第一次需要它时构建，并共享它。
    """
    from cs329z_hw1.agent.cardinal_tools import build_doc_index

    return build_doc_index(docs)


def run_search_docs(index: Any, query: str, k: int = 5) -> list[SearchResult]:
    """题目（search_docs）。在 ``index`` 中搜索文档。

    测试会检查的规则：
    * 返回一个最多 k 个字典的列表，键为 doc_id、title、snippet。
      ``doc_id`` 和 ``title`` 取自
      ``cs329z_hw1.data.load_docs()``。
    * 匹配不到任何内容、或没有 token 的查询返回 []。
    * 片段（snippet）最多 150 个 token（``count_tokens``），并且与其
      文档至少共享 4 个连续词。
    * 对于只出现在一篇文档中的词，第一个结果就是那篇文档，
      且其片段包含该词。
    * 相同的调用每次都返回相同的结果。
    """
    from cs329z_hw1.agent.cardinal_tools import search_docs

    return search_docs(index, query, k)


def run_read_doc(index: Any, doc_id: str, start_line: int = 1) -> DocWindow:
    """题目（search_docs）。读取 ``index`` 中某篇文档的一个有界窗口。

    这里的行指 ``cs329z_hw1.data.load_docs()`` 中文档文本的
    ``text.splitlines()`` 的行，从 1 开始编号。

    测试会检查的规则：
    * ``start_line`` 原样回显该参数；``text`` 恰好是由换行连接的第
      ``start_line..end_line`` 行（不添加行号）；
      ``total_lines`` 是文档的行数。
    * ``text`` 最多 1500 个 token（``count_tokens``）。
    * 从 ``end_line + 1`` 继续读取不会出现空缺，并且最后一个窗口
      结束于 ``total_lines``。
    * 未知的 ``doc_id``，或超出 ``1..total_lines`` 的 ``start_line``，
      会抛出 ValueError 或 LookupError。
    """
    from cs329z_hw1.agent.cardinal_tools import read_doc

    return read_doc(index, doc_id, start_line)
