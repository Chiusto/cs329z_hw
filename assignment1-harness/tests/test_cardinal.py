"""用于题目（cardinal）的测试。确定性测试：不调用模型。

``run_agent_session(lm, None, config)`` 会用 Cardinal 工具集创建一个会话，
即 ``cs329z_hw1/cardinal.py`` 中列出的十个工具。这些测试检查工具集本身，
而不是工具的功能（后续题目会测试后者）：

* 当 ``tools=None`` 时，第一次模型调用的系统提示词会列出全部十个工具。
* 创建会话不会读取邮件归档（archive）。归档大小为 58 MB；邮件索引应在
  某个工具首次需要时才构建。
* 使用显式工具列表时，会话恰好拥有这些工具，此外在设置了 ``config.user``
  时还会加入 ``ask_user``，在设置了 ``config.memory_dir`` 时还会加入
  ``remember`` 和 ``recall``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cs329z_hw1 import data
from cs329z_hw1.cardinal import CARDINAL_TOOLS
from cs329z_hw1.types import AgentConfig
from cs329z_hw1.user import ScriptedUser
from cs329z_hw1 import adapters
from tests.fixture_tools import TOOL_NAMES, make_fixture_tools

CARDINAL_NAMES = list(CARDINAL_TOOLS)


@pytest.fixture(autouse=True)
def _canned_aux(canned_aux):
    global AUX
    AUX = canned_aux


AUX = None


def system_prompt(lm) -> str:
    """第一次模型调用的第一条消息。"""
    assert lm.calls, "the session made no model call"
    return lm.calls[0][0]["content"]


def mentioned(prompt: str, names) -> list[str]:
    return [name for name in names if name in prompt]


# ------------------------------------------------------- 完整工具集 --


def test_full_toolset_is_named_in_the_system_prompt(scripted, tmp_path):
    """tools=None：第一次模型调用会列出每一个 Cardinal 工具。"""
    lm = scripted(["Hello."])
    session = adapters.run_agent_session(lm, None, AgentConfig(aux_lm=AUX, workspace=tmp_path))
    session.send("Hi.")
    missing = [name for name in CARDINAL_NAMES if name not in system_prompt(lm)]
    assert not missing, (
        f"with tools=None the system prompt must name all ten Cardinal tools; missing: {missing}"
    )


def test_creating_a_session_does_not_read_the_archive(scripted, tmp_path, monkeypatch):
    """构建会话时不得加载 data/emails/emails.jsonl。归档被替换为一个不存在的
    文件，加载器被替换为一个必然失败的版本，因此在创建会话时发生的任何
    读取都会在这里报错。"""

    def refuse(*args, **kwargs):
        raise AssertionError("the email archive was read while creating a session")

    monkeypatch.setattr(data, "_read_emails", refuse)
    monkeypatch.setattr(data, "load_emails", refuse)
    monkeypatch.setattr(data, "emails_on", refuse)
    monkeypatch.setattr(data, "EMAILS_PATH", Path(tmp_path) / "no-such-archive.jsonl")
    lm = scripted(["Hello."])
    try:
        adapters.run_agent_session(lm, None, AgentConfig(aux_lm=AUX, workspace=tmp_path))
    except (AssertionError, NotImplementedError):
        raise
    except Exception as exc:
        pytest.fail(
            f"run_agent_session(lm, None, config) raised {type(exc).__name__}: {exc} with the "
            "archive unavailable. Creating a session must not touch the archive.",
            pytrace=False,
        )


# ------------------------------------------------------ 显式工具列表 --


def test_explicit_list_gives_exactly_those_tools(scripted):
    """显式列表、无 user、无 memory_dir：提示词会列出这些列表中的工具，
    而不列出任何 Cardinal 工具。"""
    fx = make_fixture_tools()
    lm = scripted(["Hello."])
    session = adapters.run_agent_session(lm, fx.tools, AgentConfig(aux_lm=AUX))
    session.send("Hi.")
    prompt = system_prompt(lm)
    missing = [name for name in TOOL_NAMES if name not in prompt]
    assert not missing, f"the system prompt does not name these listed tools: {missing}"
    extra = mentioned(prompt, CARDINAL_NAMES)
    assert not extra, (
        f"with an explicit tool list and no user or memory_dir, the session must not have "
        f"Cardinal tools; the prompt mentions {extra}"
    )


def test_explicit_list_plus_user_adds_ask_user(scripted):
    fx = make_fixture_tools()
    lm = scripted(["Hello."])
    config = AgentConfig(aux_lm=AUX, user=ScriptedUser())
    session = adapters.run_agent_session(lm, fx.tools, config)
    session.send("Hi.")
    prompt = system_prompt(lm)
    assert "ask_user" in prompt, "config.user is set, so the session must have the ask_user tool"
    extra = mentioned(prompt, [n for n in CARDINAL_NAMES if n != "ask_user"])
    assert not extra, f"only ask_user should be added for config.user; the prompt mentions {extra}"


def test_explicit_list_plus_memory_dir_adds_remember_and_recall(scripted, tmp_path):
    fx = make_fixture_tools()
    lm = scripted(["Hello."])
    config = AgentConfig(aux_lm=AUX, memory_dir=tmp_path / "memory")
    session = adapters.run_agent_session(lm, fx.tools, config)
    session.send("Hi.")
    prompt = system_prompt(lm)
    missing = [name for name in ("remember", "recall") if name not in prompt]
    assert not missing, f"config.memory_dir is set, so the session must have {missing}"
    extra = mentioned(prompt, [n for n in CARDINAL_NAMES if n not in ("remember", "recall")])
    assert not extra, f"only remember and recall should be added for memory_dir; the prompt mentions {extra}"
