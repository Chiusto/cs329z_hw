"""课程提供的交互层用户界面。

你的 agent 从不读取键盘。当它需要人类时，它会调用
``AgentConfig.user`` 中 ``UserIO`` 对象的三个方法之一。测试会传入一个
``ScriptedUser``；评估会传入一个由 LLM 模拟的 persona；而
``ConsoleUser`` 让你自己与你的 agent 对话。
"""

from __future__ import annotations

from typing import Optional, Sequence

from cs329z_hw1.types import Approval, ToolCall


class UserIO:
    """你的 agent 联系人类的三条途径。"""

    def approve(self, call: ToolCall) -> Approval:
        """询问用户 ``call`` 是否可以执行。用于 confirm 模式。"""
        raise NotImplementedError

    def ask(self, question: str) -> str:
        """把模型的 ask_user 问题交给用户，并返回回答。"""
        raise NotImplementedError

    def pending_message(self) -> Optional[str]:
        """用户趁 agent 工作时发来的一条引导（steering）消息，或
        None。在每次模型调用之前调用它；返回的消息会被
        消费掉（下一次调用会返回 None，除非又来了另一条）。"""
        return None


class ScriptedUser(UserIO):
    """一个按脚本行事的用户。供确定性（deterministic）测试使用。

    approvals：每次 approve() 调用对应一个条目，每个条目为 True、False 或一个 Approval。
    answers：  每次 ask() 调用对应一个条目。
    steering：  {n: message} 在第 n 次 pending_message()
               调用时（从 0 开始计数）投递 ``message``。
    每次交互都会记录在 ``.log`` 中。
    """

    def __init__(
        self,
        approvals: Sequence[bool | Approval] = (),
        answers: Sequence[str] = (),
        steering: Optional[dict[int, str]] = None,
    ) -> None:
        self._approvals = list(approvals)
        self._answers = list(answers)
        self._steering = dict(steering or {})
        self._polls = 0
        self.log: list[tuple] = []

    def approve(self, call: ToolCall) -> Approval:
        if not self._approvals:
            raise AssertionError(
                f"approve() was called for {call.name}({call.args}) but the script "
                "has no approvals left"
            )
        decision = self._approvals.pop(0)
        if not isinstance(decision, Approval):
            decision = Approval(bool(decision), "" if decision else "The user declined this action.")
        self.log.append(("approve", call.name, dict(call.args), decision.approved))
        return decision

    def ask(self, question: str) -> str:
        if not self._answers:
            raise AssertionError(f"ask() was called with {question!r} but the script has no answers left")
        answer = self._answers.pop(0)
        self.log.append(("ask", question, answer))
        return answer

    def pending_message(self) -> Optional[str]:
        message = self._steering.pop(self._polls, None)
        self._polls += 1
        if message is not None:
            self.log.append(("steer", message))
        return message


class ConsoleUser(UserIO):
    """一个真实的人坐在终端前。"""

    def approve(self, call: ToolCall) -> Approval:
        print(f"\nThe agent wants to run {call.name} with {call.args}")
        reply = input("Allow? [y/N, or type a reason to deny] ").strip()
        if reply.lower() in ("y", "yes"):
            return Approval(True)
        return Approval(False, reply if reply.lower() not in ("", "n", "no") else "The user declined this action.")

    def ask(self, question: str) -> str:
        print(f"\nThe agent asks: {question}")
        return input("> ").strip()
