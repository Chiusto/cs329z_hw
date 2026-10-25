"""会话运行器（课程提供）。

``run_persona`` 让一个 persona 与你的 agent 对话，并对结果评分：

1. 对于该 persona 的每个会话，它构建一个 ``AgentConfig`` 并调用
   ``make_session(config)`` 以获得一个全新的 agent 会话。同一个 persona 的
   各个会话只共享 ``memory_dir``，不共享任何其他内容。
2. 它交替进行：persona 写一条消息，``session.send(message)`` 返回 agent 的
   回复，persona 读取该回复。当 persona 表示目标已达成、放弃，或者用完
   了用户回合数时，会话结束。
3. 它运行该 persona 的程序化检查，然后运行评审器。

只有当 agent 没有抛出异常、每个检查都通过、并且评审器通过时，这次对话才算
成功。
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from typing import Callable, Optional, Sequence

from cs329z_hw1.llm import LM, BudgetExceeded, OutputTruncated
from cs329z_hw1.simulation.checks import run_checks
from cs329z_hw1.simulation.judge import judge_record
from cs329z_hw1.simulation.persona import Persona
from cs329z_hw1.simulation.persona_user import PersonaUser
from cs329z_hw1.simulation.record import ConversationRecord, JudgeResult, SessionRecord
from cs329z_hw1.types import AgentConfig

# 用于每一次评测对话的 agent 限制。
EVAL_MAX_TURNS = 20  # 每条用户消息的模型调用次数
EVAL_TOKEN_BUDGET = 400_000  # 每条用户消息的 token 数
EVAL_CONTEXT_BUDGET = 16_000  # 任意单次模型调用内的 token 数

# 模拟用户模型和评审器模型的设置。两者都按服务商的默认采样参数运行
# （课程模型不接受 temperature 参数）；缓存使得重复运行未改动的对话时结果
# 确定。token 上限包含推理模型隐藏的推理 token。
USER_MAX_TOKENS = 1000
JUDGE_MAX_TOKENS = 2500


def eval_salt() -> str:
    """CS329Z_EVAL_SALT：一个混入 agent 和 persona 模型缓存键中的字符串。把它
    设为新的值，即可在不使用缓存的情况下重复一次运行，例如用来查看不同运行
    之间结果的波动有多大。"""
    return os.environ.get("CS329Z_EVAL_SALT", "")


class RetryingLM:
    """一个 LM：当回复在 ``max_tokens`` 处被截断时，它会以两倍的预算再调用
    一次，然后接受已经得到的文本。用于模拟用户和评审器，它们的回复按设计
    都很短。"""

    def __init__(self, role: str, *, max_tokens: int, salt: str = "", tag: str) -> None:
        self.lm = LM(role, max_tokens=max_tokens, salt=salt, tag=tag)
        self.retry = LM(role, max_tokens=2 * max_tokens, salt=salt, tag=tag)
        self.model = self.lm.model

    def __call__(self, messages) -> str:
        try:
            return self.lm(messages)
        except OutputTruncated:
            try:
                return self.retry(messages)
            except OutputTruncated as exc:
                return exc.text

    def usage(self) -> dict:
        a, b = self.lm.usage(), self.retry.usage()
        return {k: (a[k] + b[k] if isinstance(a[k], (int, float)) else a[k]) for k in a}


def make_user_lm(persona: Persona) -> RetryingLM:
    """扮演 ``persona`` 的模型。salt 让每个 persona 拥有自己的缓存条目。"""
    return RetryingLM(
        "user",
        max_tokens=USER_MAX_TOKENS,
        salt=f"persona:{persona.id}:{eval_salt()}",
        tag=f"sim_eval/{persona.id}/user",
    )


def make_judge_lm(persona: Persona) -> RetryingLM:
    return RetryingLM("judge", max_tokens=JUDGE_MAX_TOKENS, tag=f"sim_eval/{persona.id}/judge")


def build_config(persona: Persona, user: PersonaUser, memory_dir: Path, workspace: Path) -> AgentConfig:
    """``persona`` 某一个会话所用的 AgentConfig。"""
    return AgentConfig(
        max_turns=EVAL_MAX_TURNS,
        token_budget=EVAL_TOKEN_BUDGET,
        context_budget=EVAL_CONTEXT_BUDGET,
        memory_dir=memory_dir,
        mode=persona.mode,
        user=user,
        deny_rules=tuple(persona.deny_rules),
        workspace=workspace,
    )


def _make_workspace(path: Path) -> Path:
    """一个存放语料库的全新终端工作区（见 sandbox.py）。"""
    try:
        from cs329z_hw1.sandbox import make_workspace
    except ImportError:  # 没有终端的 agent 不需要 sandbox 模块
        path.mkdir(parents=True, exist_ok=True)
        return path
    return make_workspace(path)


def _usage(lms: Sequence) -> dict:
    """多个 LM 对象合并后的用量。"""
    total = {"calls": 0, "cached_calls": 0, "cost_usd": 0.0}
    for lm in lms:
        usage = lm.usage() if hasattr(lm, "usage") else {}
        for key in total:
            total[key] += usage.get(key, 0)
    return total


def converse(
    persona: Persona,
    make_session: Callable[[AgentConfig], object],
    user_lm: Callable,
    workdir: Optional[Path] = None,
    memory_out: Optional[Path] = None,
) -> ConversationRecord:
    """运行 ``persona`` 的每个会话，并返回尚未评分的记录。

    agent 抛出的异常会结束这次对话，并被存入 ``record.error``。有两种异常会被
    继续向外抛出，因为它们并不属于某一次对话的失败：``NotImplementedError``
    （适配器仍然只是一个存根）和 ``BudgetExceeded``（已达消费上限）。
    """
    record = ConversationRecord(persona_id=persona.id, category=persona.category)
    user = PersonaUser(persona, user_lm)
    root = Path(tempfile.mkdtemp(prefix=f"sim-{persona.id}-", dir=workdir))
    memory_dir = root / "memory"
    memory_dir.mkdir()
    try:
        for index in range(len(persona.sessions)):
            user.start_session(index)
            session_record = SessionRecord(index=index + 1, mode=persona.mode, dialogue=user.events)
            record.sessions.append(session_record)
            session = None
            try:
                workspace = _make_workspace(root / f"workspace-{index + 1}")
                session = make_session(build_config(persona, user, memory_dir, workspace))
                while True:
                    kind, message = user.next_turn()
                    if kind != "message":
                        session_record.ending = kind
                        break
                    result = session.send(message)
                    user.hear(result.text, result.status)
            except (NotImplementedError, BudgetExceeded):
                raise
            except Exception:
                record.error = traceback.format_exc()
                session_record.ending = "agent_error"
            finally:
                if session is not None:
                    session_record.transcript = list(getattr(session, "transcript", []) or [])
            if record.error:
                break
    finally:
        if memory_out is not None:  # 保留 agent 存储的内容，以便检查
            shutil.rmtree(memory_out, ignore_errors=True)
            shutil.copytree(memory_dir, memory_out)
        shutil.rmtree(root, ignore_errors=True)
    return record


def score(persona: Persona, record: ConversationRecord, judge_lm: Callable) -> ConversationRecord:
    """填充 ``record.checks``、``record.judge`` 和 ``record.success``。"""
    record.checks = run_checks(record, persona.checks)
    if record.error:
        record.judge = JudgeResult(False, "Not judged: the agent raised an exception.", "")
    else:
        record.judge = judge_record(persona, record, judge_lm)
    record.success = record.error is None and not record.failed_checks and record.judge.passed
    return record


def run_persona(
    persona: Persona,
    make_session: Callable[[AgentConfig], object],
    *,
    user_lm: Optional[Callable] = None,
    judge_lm: Optional[Callable] = None,
    agent_lms: Sequence = (),
    workdir: Optional[Path] = None,
    memory_out: Optional[Path] = None,
) -> ConversationRecord:
    """让 ``persona`` 与 agent 对话，并对这次对话评分。

    make_session：每个会话调用一次，参数是 AgentConfig；返回一个带有
        ``send(message) -> AgentResult`` 和 ``transcript`` 的对象。
    user_lm、judge_lm：默认使用固定的 "user" 和 "judge" 模型。
    agent_lms：agent 在这次对话中使用的 LM 对象，前提是调用方希望把它们的
        用量计入 ``record.usage["agent"]``。
    workdir：创建临时记忆目录和工作区目录的位置。
    memory_out：如果给定，对话结束时会把该 persona 的 memory_dir 复制到那里
        （临时目录会被删除）。
    """
    user_lm = user_lm or make_user_lm(persona)
    judge_lm = judge_lm or make_judge_lm(persona)
    start = time.time()
    record = converse(persona, make_session, user_lm, workdir, memory_out)
    score(persona, record, judge_lm)
    record.seconds = round(time.time() - start, 2)
    record.usage = {"agent": _usage(agent_lms), "user": _usage([user_lm]), "judge": _usage([judge_lm])}
    return record
