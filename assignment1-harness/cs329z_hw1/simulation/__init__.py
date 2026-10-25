"""模拟用户评估（课程提供）。见本目录下的 README.md。

    persona.py       persona 文件格式及其加载器
    persona_user.py  模拟用户：一个由 "user" 模型驱动的 UserIO
    runner.py        run_persona：从第一条消息到打分的单段对话
    checks.py        针对对话记录的程序化检查
    judge.py         评审器（judge）提示词和判定解析器
    evaluate.py      运行多个 persona、打印表格、计算分数
    record.py        ConversationRecord，以上各部分共享的数据
"""

from cs329z_hw1.simulation.evaluate import (
    adapter_agent_factory,
    format_table,
    points,
    required_successes,
    run_eval,
)
from cs329z_hw1.simulation.persona import Persona, load_persona, load_personas, parse_persona
from cs329z_hw1.simulation.persona_user import PersonaUser
from cs329z_hw1.simulation.record import ConversationRecord, SessionRecord
from cs329z_hw1.simulation.runner import run_persona

__all__ = [
    "ConversationRecord",
    "Persona",
    "PersonaUser",
    "SessionRecord",
    "adapter_agent_factory",
    "format_table",
    "load_persona",
    "load_personas",
    "parse_persona",
    "points",
    "required_successes",
    "run_eval",
    "run_persona",
]
