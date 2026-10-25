"""运行多个 persona 并报告结果（课程提供）。"""

from __future__ import annotations

import dataclasses
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional, Sequence

from cs329z_hw1.llm import LM
from cs329z_hw1.simulation.persona import Persona
from cs329z_hw1.simulation.record import ConversationRecord
from cs329z_hw1.simulation.runner import eval_salt, run_persona

EVAL_SIZE = 20  # 完整评估中的对话数
FULL_CREDIT = 16  # 获得满分所需的成功对话数
MAX_POINTS = 10
DEFAULT_CONCURRENCY = 4

# agent 工厂对每个 persona 调用一次，返回
# (make_session, agent_lms)：前者是依据 AgentConfig 创建会话的函数，
# 后者是该会话使用的 LM 对象（用于成本列）。
AgentFactory = Callable[[Persona], tuple[Callable, Sequence]]


def adapter_agent_factory(adapters, model: Optional[str] = None) -> AgentFactory:
    """评估使用的工厂：你的 ``run_agent_session`` 适配器
    配以完整的 Cardinal 工具集（``tools=None``）。

    ``adapters`` 是 ``cs329z_hw1.adapters`` 模块。``model`` 是 agent 的
    角色或模型名；None 表示 "grading"。
    每个 persona 都有自己的 LM 对象，因此可以按对话报告成本。
    第二个 LM 会作为 ``AgentConfig.aux_lm`` 传入。
    """

    def factory(persona: Persona):
        lm = LM(model, tag=f"sim_eval/{persona.id}/agent", salt=eval_salt())
        aux = LM(model, tag=f"sim_eval/{persona.id}/agent_aux", salt=eval_salt())

        def make_session(config):
            return adapters.run_agent_session(lm, None, dataclasses.replace(config, aux_lm=aux))

        return make_session, [lm, aux]

    return factory


def run_eval(
    personas: Sequence[Persona],
    agent_factory: AgentFactory,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    out_dir: Optional[Path] = None,
    workdir: Optional[Path] = None,
) -> list[ConversationRecord]:
    """运行每个 persona（一次运行 ``concurrency`` 段对话），并按
    ``personas`` 的顺序返回记录。如果给出了 ``out_dir``，
    每条记录会保存为其中的 ``<persona id>.json``，该 persona 的
    记忆（memory）目录保存为 ``<persona id>.memory/``，表格保存为
    ``summary.txt``。"""

    def one(persona: Persona) -> ConversationRecord:
        make_session, agent_lms = agent_factory(persona)
        memory_out = out_dir / f"{persona.id}.memory" if out_dir is not None else None
        record = run_persona(persona, make_session, agent_lms=agent_lms, workdir=workdir, memory_out=memory_out)
        if out_dir is not None:
            (out_dir / f"{persona.id}.json").write_text(record.to_json(), encoding="utf-8")
        return record

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        records = list(pool.map(one, personas))
    if out_dir is not None:
        (out_dir / "summary.txt").write_text(format_table(records) + "\n", encoding="utf-8")
    return records


def required_successes(n: int, full_credit: int = FULL_CREDIT, eval_size: int = EVAL_SIZE) -> int:
    """运行 ``n`` 段对话时获得满分所需的成功数：
    与 20 段中 16 段相同的比例，向下取整。20 -> 16，5 -> 4，3 -> 2。"""
    return (full_credit * n) // eval_size


def points(successes: int, n: int = EVAL_SIZE) -> int:
    """讲义对 (sim_eval) 的规则：在 20 段中成功 16 段或更多
    即得满分（10 分），每少一段成功就少一分，
    最低不低于零。对于 20 以外的 ``n``，满分线是
    ``required_successes(n)``。"""
    return max(0, MAX_POINTS - max(0, required_successes(n) - successes))


def format_table(records: Sequence[ConversationRecord], verbose: bool = False) -> str:
    """按 persona 的表格和总计。失败的对话后面会跟着
    失败的检查和评审器（judge）的理由；``verbose`` 还会为
    通过的对话打印评审器的理由。"""
    width = max([len(r.persona_id) for r in records] + [7])
    lines = [f"{'persona':<{width}}  {'category':<15}{'result':<7}{'turns':>5}{'tools':>6}{'new USD':>9}{'sec':>7}"]
    for r in records:
        tools = sum(1 for s in r.sessions for e in s.transcript if e.get("type") == "tool_call")
        lines.append(
            f"{r.persona_id:<{width}}  {r.category:<15}{'PASS' if r.success else 'FAIL':<7}"
            f"{r.user_turns:>5}{tools:>6}{r.cost_usd:>9.4f}{r.seconds:>7.1f}"
        )
        if r.error:
            lines.append("    agent raised: " + r.error.strip().splitlines()[-1])
        for check in r.failed_checks:
            lines.append(f"    check failed: {check.type}: {check.detail}")
        if r.judge is not None and not r.error and (verbose or not r.judge.passed):
            lines.append(f"    judge {'PASS' if r.judge.passed else 'FAIL'}: {r.judge.reason}")
    n = len(records)
    successes = sum(r.success for r in records)
    cost = sum(r.cost_usd for r in records)
    lines.append("")
    lines.append(
        f"Successful conversations: {successes} of {n} "
        f"(full credit at this size needs {required_successes(n)}). "
        f"New spending: ${cost:.4f}."
    )
    lines.append(
        "\"new USD\" is what this run added to your bill. A conversation whose model calls were all in the "
        "cache shows 0.0000: it was replayed from the cache. Any change to your agent's prompt or tool descriptions "
        "changes its model calls, so the conversation runs again and is charged."
    )
    if n == EVAL_SIZE:
        lines.append(f"Points under the handout's rule: {points(successes)} of {MAX_POINTS}.")
    return "\n".join(lines)


def new_run_dir(base: Path | str = "runs") -> Path:
    return Path(base) / time.strftime("sim-%Y%m%d-%H%M%S")
