"""一段模拟对话的记录（课程提供）。

``run_persona`` 返回一个 ``ConversationRecord``。程序化检查和评审器
只读取这条记录，而评估会把它保存为 JSON，因此一条已保存的记录
可以在不运行 agent 的情况下重新评分（rescore）。
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Optional

# 一个会话是如何结束的。
#   "goal_met"     persona 表示其目标已达成
#   "gave_up"      persona 放弃了
#   "max_turns"    persona 用完了所有用户轮次，但仍未完成
#   "agent_error"  agent 抛出了异常
ENDINGS = ("goal_met", "gave_up", "max_turns", "agent_error")


@dataclass
class SessionRecord:
    """一个会话：一个 agent 对象，从创建到拆除。"""

    index: int  # 从 1 开始
    mode: str  # "confirm" 或 "auto"
    # persona 看到和做的事情，按顺序。每个事件都是一个带 "kind" 键的
    # 字典：
    #   {"kind": "user",     "content": str}                  一条用户消息
    #   {"kind": "agent",    "content": str, "status": str}   AgentResult.text 和 .status
    #   {"kind": "steer",    "content": str}                  一条运行中的引导消息
    #   {"kind": "question", "content": str, "answer": str}   一次 ask_user 往返
    #   {"kind": "approval", "tool": str, "args": dict, "approved": bool,
    #    "reason": str, "source": "override" | "read_only" | "persona"}
    dialogue: list[dict] = field(default_factory=list)
    # session.transcript：agent 自己的事件日志（见 cs329z_hw1/types.py）。
    transcript: list[dict] = field(default_factory=list)
    ending: str = "max_turns"

    def events(self, kind: str) -> list[dict]:
        return [e for e in self.dialogue if e.get("kind") == kind]

    @property
    def agent_replies(self) -> list[str]:
        return [e["content"] for e in self.events("agent")]

    @property
    def user_turns(self) -> int:
        return len(self.events("user"))


@dataclass
class CheckResult:
    type: str
    passed: bool
    detail: str  # 期望的是什么，实际发生了什么


@dataclass
class JudgeResult:
    passed: bool
    reason: str
    raw: str  # 评审器模型的完整回复


@dataclass
class ConversationRecord:
    persona_id: str
    category: str
    sessions: list[SessionRecord] = field(default_factory=list)
    error: Optional[str] = None  # 若 agent 抛出异常，则为 traceback
    seconds: float = 0.0
    # 按席位统计的用量：{"agent": {...}, "user": {...}, "judge": {...}}，每一项
    # 含 "calls" 和 "cost_usd"。由缓存提供的调用不产生费用。
    usage: dict = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)
    judge: Optional[JudgeResult] = None
    success: bool = False

    @property
    def cost_usd(self) -> float:
        return sum(u.get("cost_usd", 0.0) for u in self.usage.values())

    @property
    def user_turns(self) -> int:
        return sum(s.user_turns for s in self.sessions)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2, ensure_ascii=False, default=str)

    @classmethod
    def from_json(cls, text: str) -> "ConversationRecord":
        data = json.loads(text)
        data["sessions"] = [SessionRecord(**s) for s in data.get("sessions", [])]
        data["checks"] = [CheckResult(**c) for c in data.get("checks", [])]
        data["judge"] = JudgeResult(**data["judge"]) if data.get("judge") else None
        return cls(**data)


def tool_calls(transcript: list[dict]) -> list[dict]:
    """把每个 ``tool_call`` 事件与其后的 ``tool_result`` 配对。

    按顺序为每次调用返回一个字典：
    ``{"name", "args", "status", "content"}``。如果对话记录中没有
    该调用的结果，``status`` 为 None。
    """
    calls: list[dict] = []
    for event in transcript:
        if event.get("type") == "tool_call":
            calls.append(
                {
                    "name": str(event.get("name", "")),
                    "args": event.get("args") or {},
                    "status": None,
                    "content": "",
                }
            )
        elif event.get("type") == "tool_result" and calls and calls[-1]["status"] is None:
            calls[-1]["status"] = event.get("status")
            calls[-1]["content"] = str(event.get("content", ""))
    return calls


def args_text(args: dict) -> str:
    """persona 和检查用的正则表达式所匹配的文本：各个
    参数值，每行一个。对于 ``run_terminal``，这就是命令。"""
    if not isinstance(args, dict):
        return str(args)
    return "\n".join(v if isinstance(v, str) else json.dumps(v, sort_keys=True) for v in args.values())
