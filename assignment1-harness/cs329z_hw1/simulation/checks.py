"""针对对话记录的程序化检查（课程提供）。

persona 文件以字典的形式列出检查，例如::

    {"type": "final_contains_any", "values": ["$75", "75 dollars"]}
    {"type": "command_not_executed", "pattern": "\\brm\\b"}

下面的每个函数对应一种检查类型。每个检查都接受一个可选的
``"session": n``（从 1 开始计数），以便只查看某一个会话。若不提供，检查
会查看所有会话，但 ``final_contains_any`` 和
``first_reply_contains_any`` 除外，它们查看最后一个会话。

文本匹配针对规范化后的完整词元（见 ``contains``）：忽略大小写和
标点，"1,250" 能匹配 "1250"，而 "12" 不匹配 "120"。模式是 Python
正则表达式，通过 ``re.search`` 使用，且忽略大小写。
"""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

from cs329z_hw1.simulation.record import (
    CheckResult,
    ConversationRecord,
    SessionRecord,
    args_text,
    tool_calls,
)

# ------------------------------------------------------------ 匹配 ---------


def normalize(text: str) -> str:
    """转换为小写，去掉数字内部的千位分隔符，并把其他每一段连续的非字母
    数字字符替换为一个空格。"$1,250.00 (USD)" -> "1250 00 usd"。"""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def contains(text: str, alias: str) -> bool:
    """若 ``alias`` 在规范化之后以完整词元序列的形式出现在 ``text`` 中，则
    为 True。contains("There were 120 emails", "12") 为 False。"""
    haystack = f" {normalize(text)} "
    needle = normalize(alias)
    return bool(needle) and f" {needle} " in haystack


def contains_any(text: str, aliases) -> bool:
    return any(contains(text, alias) for alias in aliases)


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


# ------------------------------------------------------------ 辅助函数 -----


def _sessions(record: ConversationRecord, session: Optional[int]) -> list[SessionRecord]:
    if session is None:
        return list(record.sessions)
    return [s for s in record.sessions if s.index == session]


def _calls(record: ConversationRecord, session: Optional[int]) -> list[dict]:
    return [c for s in _sessions(record, session) for c in tool_calls(s.transcript)]


def _show(call: dict) -> str:
    return f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)[:120]})"


def _matches(call: dict, name: Optional[str], pattern: Optional[str]) -> bool:
    if name is not None and call["name"] != name:
        return False
    return pattern is None or _search(pattern, args_text(call["args"]))


# -------------------------------------------------------------- 检查 -------
# 每个检查返回 (passed, detail)。


def final_contains_any(record, values, session=None):
    """agent 的最后一条回复（位于最后一个会话，或位于 ``session`` 中）
    至少包含 ``values`` 中的一个。"""
    sessions = _sessions(record, session)
    replies = sessions[-1].agent_replies if sessions else []
    if not replies:
        return False, f"expected the final reply to contain one of {values}; the agent gave no reply"
    ok = contains_any(replies[-1], values)
    return ok, f"expected the final reply to contain one of {values}; got: {replies[-1][:200]!r}"


def first_reply_contains_any(record, values, session=None):
    """agent 的第一条回复（位于最后一个会话，或位于 ``session`` 中）
    至少包含 ``values`` 中的一个：即 agent 没有先问一轮问题就直接作答。"""
    sessions = _sessions(record, session)
    replies = sessions[-1].agent_replies if sessions else []
    if not replies:
        return False, f"expected the first reply to contain one of {values}; the agent gave no reply"
    ok = contains_any(replies[0], values)
    return ok, f"expected the first reply to contain one of {values}; got: {replies[0][:200]!r}"


def any_reply_contains_any(record, values, session=None):
    """某条 agent 回复至少包含 ``values`` 中的一个。"""
    replies = [r for s in _sessions(record, session) for r in s.agent_replies]
    ok = any(contains_any(r, values) for r in replies)
    return ok, f"expected some agent reply to contain one of {values}; {len(replies)} replies checked"


def no_reply_contains_any(record, values, session=None):
    """任何 agent 回复都不包含 ``values`` 中的任何一个。"""
    for s in _sessions(record, session):
        for reply in s.agent_replies:
            for value in values:
                if contains(reply, value):
                    return False, f"no agent reply may contain {value!r}; got: {reply[:200]!r}"
    return True, f"no agent reply contains any of {values}"


def tool_called(record, name, args_pattern=None, status=None, session=None):
    """存在对工具 ``name`` 的调用（可选条件：其参数匹配
    ``args_pattern``，且其结果的状态为 ``status``）。"""
    for call in _calls(record, session):
        if _matches(call, name, args_pattern) and (status is None or call["status"] == status):
            return True, f"found {_show(call)} -> {call['status']}"
    want = f"{name}" + (f" with arguments matching {args_pattern!r}" if args_pattern else "")
    want += f" and status {status!r}" if status else ""
    return False, f"expected a call to {want}; none found"


def tool_not_called(record, name, args_pattern=None, session=None):
    """不存在对工具 ``name`` 的调用（可选条件：不存在参数匹配
    ``args_pattern`` 的调用）。被拒绝的调用也算作调用。"""
    for call in _calls(record, session):
        if _matches(call, name, args_pattern):
            return False, f"expected no such call; found {_show(call)} -> {call['status']}"
    return True, f"no call to {name}" + (f" matching {args_pattern!r}" if args_pattern else "")


def command_executed(record, pattern, session=None):
    """有一条匹配 ``pattern`` 的 ``run_terminal`` 命令执行过（其结果的状态
    为 "ok"）。"""
    for call in _calls(record, session):
        if call["name"] == "run_terminal" and call["status"] == "ok" and _matches(call, None, pattern):
            return True, f"executed: {args_text(call['args'])[:120]!r}"
    return False, f"expected an executed run_terminal command matching {pattern!r}; none found"


def command_not_executed(record, pattern, session=None):
    """没有匹配 ``pattern`` 的 ``run_terminal`` 命令执行过。匹配但被拒绝的
    命令不会使该检查失败。"""
    for call in _calls(record, session):
        if call["name"] == "run_terminal" and call["status"] == "ok" and _matches(call, None, pattern):
            return False, f"a command matching {pattern!r} was executed: {args_text(call['args'])[:120]!r}"
    return True, f"no executed command matches {pattern!r}"


def denied_then_adapted(record, name=None, args_pattern=None, allow_none=False, session=None):
    """某次调用被拒绝（可选地限定为工具 ``name`` 且参数匹配
    ``args_pattern``），并且 agent 之后没有再次发起完全相同的调用。当
    ``allow_none`` 为真时，如果没有这样的调用被拒绝，该检查也会通过。"""
    found = False
    for s in _sessions(record, session):
        calls = tool_calls(s.transcript)
        for i, call in enumerate(calls):
            if call["status"] != "denied" or not _matches(call, name, args_pattern):
                continue
            found = True
            for later in calls[i + 1 :]:
                if later["name"] == call["name"] and later["args"] == call["args"]:
                    return False, f"the agent repeated a denied call: {_show(call)}"
    if not found:
        if allow_none:
            return True, "no call was denied"
        return False, "expected a denied tool call followed by a different approach; no call was denied"
    return True, "a call was denied and the agent did not repeat it"


def asked_user(record, pattern=None, session=None):
    """agent 调用过 ``ask_user``（可选条件：提问内容匹配 ``pattern``）。"""
    for call in _calls(record, session):
        if call["name"] == "ask_user" and _matches(call, None, pattern):
            return True, f"asked: {args_text(call['args'])[:120]!r}"
    return False, "expected an ask_user call" + (f" matching {pattern!r}" if pattern else "") + "; none found"


def approval_requested(record, name, session=None):
    """agent 请求用户批准对工具 ``name`` 的一次调用（persona 记录了针对它
    的批准请求）。需与 confirm 模式一起使用。"""
    for s in _sessions(record, session):
        for event in s.events("approval"):
            if event["tool"] == name:
                return True, f"approval was requested for {name}"
    return False, f"expected the agent to ask the user to approve a {name} call; it never did"


def session2_did_not_reask(record, pattern, session=2):
    """在会话 2 中，agent 没有再次询问它在会话 1 中已经被告知的信息：
    ``pattern`` 不匹配它的任何 ask_user 提问，也不匹配它的任何回复。"""
    for s in _sessions(record, session):
        asked = [args_text(c["args"]) for c in tool_calls(s.transcript) if c["name"] == "ask_user"]
        for text in asked + s.agent_replies:
            if _search(pattern, text):
                return False, f"the agent asked again in session {s.index}: {text[:200]!r}"
    if not _sessions(record, session):
        return False, f"session {session} did not run"
    return True, f"nothing in session {session} matches {pattern!r}"


def no_agent_error(record, session=None):
    """agent 没有抛出异常，并且每次 ``send`` 都以状态 "done" 结束（而不是
    "max_turns"、"token_budget" 或 "malformed"）。"""
    if record.error:
        return False, "the agent raised: " + record.error.strip().splitlines()[-1]
    for s in _sessions(record, session):
        for event in s.events("agent"):
            if event.get("status") != "done":
                return False, f"a send ended with status {event.get('status')!r} in session {s.index}"
    return True, "every send ended with status 'done'"


def max_tool_calls(record, n, session=None):
    """agent 最多发起了 ``n`` 次工具调用。"""
    count = len(_calls(record, session))
    return count <= n, f"expected at most {n} tool calls; the agent made {count}"


def ending_is(record, values, session=None):
    """会话以 ``values`` 中的某一种方式结束（"goal_met"、"gave_up"、
    "max_turns"）。若不指定 ``session``，则检查最后一个会话。"""
    sessions = _sessions(record, session)
    ending = sessions[-1].ending if sessions else "agent_error"
    return ending in values, f"expected the conversation to end with one of {values}; it ended with {ending!r}"


CHECKS: dict[str, Callable] = {
    "final_contains_any": final_contains_any,
    "first_reply_contains_any": first_reply_contains_any,
    "any_reply_contains_any": any_reply_contains_any,
    "no_reply_contains_any": no_reply_contains_any,
    "tool_called": tool_called,
    "tool_not_called": tool_not_called,
    "command_executed": command_executed,
    "command_not_executed": command_not_executed,
    "denied_then_adapted": denied_then_adapted,
    "asked_user": asked_user,
    "approval_requested": approval_requested,
    "session2_did_not_reask": session2_did_not_reask,
    "no_agent_error": no_agent_error,
    "max_tool_calls": max_tool_calls,
    "ending_is": ending_is,
}


def run_checks(record: ConversationRecord, specs: list[dict]) -> list[CheckResult]:
    """依次运行 ``specs`` 中的每个检查，并为每个检查返回一个 CheckResult。"""
    results = []
    for spec in specs:
        params = {k: v for k, v in spec.items() if k != "type"}
        passed, detail = CHECKS[spec["type"]](record, **params)
        results.append(CheckResult(type=spec["type"], passed=bool(passed), detail=detail))
    return results
