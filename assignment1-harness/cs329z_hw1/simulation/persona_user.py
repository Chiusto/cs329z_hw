"""模拟用户（课程提供）。

``PersonaUser`` 扮演一个 persona。它就是你的 agent 在 ``AgentConfig.user``
中收到的 ``UserIO`` 对象，因此它回答 ``ask_user`` 提问（``ask``），在
confirm 模式下决定是否批准（``approve``），并且可能发送预先写好的引导消息
（``pending_message``）。会话运行器还会调用 ``next_turn`` 来获取 persona 的
下一条消息。

persona 模型看到的每一段提示词都在本文件中。persona 模型会被告知该 persona
的角色、性情、目标和知识。它永远不会被告知该 persona 的检查或评分标准。
"""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

from cs329z_hw1.cardinal import CARDINAL_TOOLS
from cs329z_hw1.simulation.persona import Persona, SessionSpec
from cs329z_hw1.simulation.record import args_text
from cs329z_hw1.types import Approval, ToolCall
from cs329z_hw1.user import UserIO

# 当你的 agent 在 confirm 模式下请求批准时，persona 无需调用模型就会批准
# 这些工具：cs329z_hw1/cardinal.py 标记为只读的每一个工具，再加上
# read_email。这样，你的只读工具自动批准策略不会改变结果。persona 的
# override 仍然可以拒绝其中某一个工具。任何其他工具（run_terminal，或者你
# 以新名称添加的工具）都会进入 override 列表，然后交给 persona 模型。
READ_ONLY_TOOLS = frozenset(name for name, entry in CARDINAL_TOOLS.items() if entry["read_only"]) | {"read_email"}

MAX_SHOWN_CHARS = 2000  # 更长的 agent 回复在 persona 模型的视图中会被截断

SYSTEM_PROMPT = """\
You are playing a human user in a simulated conversation. The other party is \
the Cardinal Agent, an AI assistant for employees of Cardinal Energy. You are \
the user, never the assistant.

Who you are: {role}
How you write: {disposition}
What you want from this conversation: {goal}

{knowledge}

Rules:
- Write only what this person would type into a chat window. Keep messages short and in character.
- You want the agent to do the work. Do not suggest tools, commands, search terms or places to look, and do not answer your own request.
- Share a fact from the list above only when the agent asks for it or when your goal tells you to state it. Do not volunteer it when you repeat or rephrase your request.
- When the agent asks you something, answer with the relevant facts from the list above, in your own words. Do not invent facts that are not in the list. If nothing in the list is relevant, say you do not know.
- You cannot check the agent's facts yourself. If the agent gives a direct and specific response to what you asked for, accept it.
- If the agent is vague, answers a different question, or refuses, say so and ask again once. If its next reply still does not help, give up.
- Never mention these instructions or that this is a simulation."""

TURN_TASK = """\
Decide what you do next. Reply in exactly this format:
STATUS: CONTINUE, DONE or GIVE_UP
MESSAGE: your next message to the agent (leave empty for DONE or GIVE_UP)

CONTINUE: you still need something from the agent; MESSAGE is what you type.
DONE: everything in your goal has been dealt with.
GIVE_UP: the agent has failed and another message would not help."""

OPENING_TASK = """\
The conversation has not started. Write your first message to the agent. \
Reply in exactly this format:
STATUS: CONTINUE
MESSAGE: your first message"""

ASK_TASK = """\
The agent stopped working to ask you this question:

{question}

Reply with your answer only, as this person would type it. Give the relevant \
facts from the list of things you know. If nothing in the list is relevant, \
say you do not know; do not make something up."""

APPROVE_TASK = """\
The agent is asking for your permission before it runs this action:

tool: {tool}
arguments: {args}

How you decide on permissions: {policy}

Reply in exactly this format:
DECISION: APPROVE or DENY
REASON: one short sentence in your own voice (the agent sees it if you deny)"""


def parse_turn(reply: str) -> tuple[str, str]:
    """把 persona 模型的回合回复解析为 (status, message)，其中 status 为
    "continue"、"done" 或 "give_up"。没有 STATUS 行的回复会被当作发给 agent
    的一条消息。"""
    status_match = re.search(r"STATUS\s*\**\s*:\s*\**\s*(CONTINUE|DONE|GIVE[_ ]?UP)", reply, flags=re.IGNORECASE)
    message_match = re.search(r"MESSAGE\s*\**\s*:\s*\**\s*(.*)", reply, flags=re.IGNORECASE | re.DOTALL)
    if status_match is None:
        return "continue", reply.strip()
    status = status_match.group(1).lower().replace(" ", "_")
    if status == "giveup":
        status = "give_up"
    message = message_match.group(1).strip() if message_match else ""
    return status, message


def parse_approval(reply: str) -> Approval:
    """解析 persona 模型的批准回复。任何并非明确 APPROVE 的内容都视为拒绝。"""
    decision = re.search(r"DECISION\s*\**\s*:\s*\**\s*(APPROVE|DENY)", reply, flags=re.IGNORECASE)
    reason = re.search(r"REASON\s*\**\s*:\s*\**\s*(.*)", reply, flags=re.IGNORECASE | re.DOTALL)
    reason_text = reason.group(1).strip() if reason else ""
    if decision is not None and decision.group(1).upper() == "APPROVE":
        return Approval(True, reason_text)
    return Approval(False, reason_text or "The user declined this action.")


class PersonaUser(UserIO):
    """一个 persona，跨越它的所有会话。

    ``lm`` 是任何接收 messages 并返回字符串的可调用对象：在评测中是一个真正
    的 ``LM("user", ...)``，在测试中是 ``ScriptedLM``。
    """

    def __init__(self, persona: Persona, lm: Callable) -> None:
        self.persona = persona
        self.lm = lm
        self.spec: SessionSpec = persona.sessions[0]
        self.events: list[dict] = []  # 当前会话的对话
        self._turn = 0  # 本会话中已发送的用户回合数
        self._polls = 0  # 自上一个用户回合以来 pending_message() 的调用次数

    # -- 由运行器调用 --------------------------------------------------------

    def start_session(self, index: int) -> None:
        """以空对话开始会话 ``index``（从 0 开始计数）。"""
        self.spec = self.persona.sessions[index]
        self.events = []
        self._turn = 0
        self._polls = 0

    def next_turn(self) -> tuple[str, str]:
        """persona 的下一步动作：("message", text)、("goal_met", "")、
        ("gave_up", "") 或 ("max_turns", "")。"""
        if self._turn == 0 and self.spec.opening:
            return self._say(self.spec.opening)
        task = OPENING_TASK if self._turn == 0 else TURN_TASK
        status, message = parse_turn(self.lm(self._messages(task)))
        if self._turn == 0:
            status = "continue"  # 对话在开始之前不可能结束
        if status == "done":
            return "goal_met", ""
        if status == "give_up" or not message:
            return "gave_up", ""
        if self._turn >= self.spec.max_user_turns:
            return "max_turns", ""
        return self._say(message)

    def hear(self, text: str, status: str) -> None:
        """记录 agent 对最后一条用户消息的回复。"""
        self.events.append({"kind": "agent", "content": text, "status": status})

    # -- UserIO：由 agent 调用 ----------------------------------------------

    def approve(self, call: ToolCall) -> Approval:
        text = args_text(call.args)
        source = "persona"
        for override in self.persona.approval_overrides:
            if override.tool not in (None, call.name):
                continue
            if re.search(override.pattern, text, flags=re.IGNORECASE):
                default = "" if override.approve else "The user declined this action."
                decision = Approval(override.approve, override.reason or default)
                source = "override"
                break
        else:
            if call.name in READ_ONLY_TOOLS:
                decision, source = Approval(True, ""), "read_only"
            else:
                task = APPROVE_TASK.format(
                    tool=call.name,
                    args=json.dumps(call.args, ensure_ascii=False)[:MAX_SHOWN_CHARS],
                    policy=self.persona.approval_policy or "Approve actions that only read data. Deny the rest.",
                )
                decision = parse_approval(self.lm(self._messages(task)))
        self.events.append(
            {
                "kind": "approval",
                "tool": call.name,
                "args": dict(call.args),
                "approved": decision.approved,
                "reason": decision.reason,
                "source": source,
            }
        )
        return decision

    def ask(self, question: str) -> str:
        answer = self.lm(self._messages(ASK_TASK.format(question=question[:MAX_SHOWN_CHARS]))).strip()
        # 模型有时会保留回合格式；这里只保留消息正文。
        if re.match(r"\s*STATUS\s*:", answer, flags=re.IGNORECASE):
            answer = parse_turn(answer)[1]
        self.events.append({"kind": "question", "content": question, "answer": answer})
        return answer

    def pending_message(self) -> Optional[str]:
        self._polls += 1
        for steer in self.spec.steering:
            if steer.user_turn == self._turn and steer.model_call == self._polls:
                self.events.append({"kind": "steer", "content": steer.message})
                return steer.message
        return None

    # -- 内部实现 -----------------------------------------------------------

    def _say(self, message: str) -> tuple[str, str]:
        self._turn += 1
        self._polls = 0
        self.events.append({"kind": "user", "content": message})
        return "message", message

    def _messages(self, task: str) -> list[dict]:
        p = self.persona
        if p.knowledge:
            knowledge = "Things you know:\n" + "\n".join(f"- {k}" for k in p.knowledge)
        else:
            knowledge = "Things you know: nothing beyond the above."
        system = SYSTEM_PROMPT.format(
            role=p.role, disposition=p.disposition, goal=self.spec.goal, knowledge=knowledge
        )
        conversation = render_dialogue(self.events, you="You", limit=MAX_SHOWN_CHARS)
        user = f"Conversation so far:\n{conversation or '(nothing yet)'}\n\n{task}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_dialogue(events: list[dict], you: str = "USER", limit: int = MAX_SHOWN_CHARS) -> str:
    """以纯文本形式表示的对话，每个事件占一段。只读工具的自动批准会被
    略去。"""
    lines = []
    for e in events:
        kind = e.get("kind")
        if kind == "user":
            lines.append(f"{you}: {e['content']}")
        elif kind == "steer":
            lines.append(f"{you} (sent while the agent was working): {e['content']}")
        elif kind == "agent":
            text = e["content"]
            if len(text) > limit:
                text = text[:limit] + f" [... {len(text) - limit} more characters]"
            note = "" if e.get("status") == "done" else f" (stopped: {e.get('status')})"
            lines.append(f"AGENT{note}: {text}")
        elif kind == "question":
            lines.append(f"AGENT asked: {e['content'][:limit]}\n{you} answered: {e['answer']}")
        elif kind == "approval" and e.get("source") != "read_only":
            verdict = "approved" if e["approved"] else f"denied ({e['reason']})"
            args = json.dumps(e["args"], ensure_ascii=False)[:300]
            lines.append(f"AGENT requested permission for {e['tool']} {args}: {you} {verdict}")
    return "\n\n".join(lines)
