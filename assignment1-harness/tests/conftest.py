"""HW1 测试套件共用的测试夹具（课程提供；请勿修改）。"""

from __future__ import annotations

import os
import re

import pytest

from cs329z_hw1.llm import LM, ScriptedLM, _load_env

_load_env()  # 这样 .env 中的 CS329Z_* 设置也会对测试生效


def _tag(request) -> str:
    # "tests/test_priority.py::test_live_accuracy" -> "test_priority/test_live_accuracy"
    node = request.node.nodeid.replace("tests/", "").replace(".py::", "/")
    return re.sub(r"\[.*\]$", "", node)


@pytest.fixture
def scripted():
    """用于创建 ScriptedLM 的工厂函数，其脚本化工具调用按你的格式编写
    （经由 run_format_tool_call 适配器（adapter））。

        lm = scripted([{"text": "Looking.", "tool_call": {"name": "echo", "args": {"x": 1}}},
                       "The answer is 1."])
    """
    from cs329z_hw1 import adapters

    def make(script, *, repeat_last: bool = False) -> ScriptedLM:
        return ScriptedLM(script, formatter=adapters.run_format_tool_call, repeat_last=repeat_last)

    return make


@pytest.fixture
def canned_aux():
    """用于确定性测试的辅助模型：每次调用都返回同一个短字符串。它被作为
    AgentConfig.aux_lm 传入，这样摘要调用和 Part 1 的工具调用永远不会
    消耗脚本化的智能体回合。"""
    return ScriptedLM(["Summary of earlier conversation: (canned summary)."], repeat_last=True)


@pytest.fixture
def live_lm(request):
    """用于实测（live）测试的真实模型：即评分模型。"""
    return LM(None, tag=_tag(request))


@pytest.fixture
def live_aux(request):
    """第二个真实模型实例，供实测（live）测试中的 AgentConfig.aux_lm 使用。"""
    return LM(None, tag=_tag(request) + "/aux")


@pytest.fixture(scope="session")
def archive():
    """完整的邮件归档（archive），以 Email 字典列表的形式给出。"""
    from cs329z_hw1 import data

    if not data.EMAILS_PATH.exists():
        pytest.fail(
            f"{data.EMAILS_PATH} is missing. Run `uv run python data/download.py` first.",
            pytrace=False,
        )
    return data.load_emails()


def eval_slice(items: list) -> list:
    """若已设置 CS329Z_EVAL_SLICE=N，则应用它（只保留前 N 项）。"""
    n = os.environ.get("CS329Z_EVAL_SLICE")
    return items[: int(n)] if n else items
