"""problem（terminal）的测试。

确定性测试使用脚本模型和一个空的临时目录作为 ``AgentConfig.workspace``
来构建你的完整 agent（``tools=None``）。脚本模型会用真实命令调用 ``run_terminal``，
这些命令在课程沙箱中运行。之后测试读取对话记录以及下一次模型调用的 messages。
它们不检查你如何排版命令的结果，只检查输出、错误输出和退出码是否都在其中。

run_terminal 结果的状态规则：只有当命令运行并以退出码 0 结束时，
tool_result 的 status 才是 “ok”。非零退出码、超时
和沙箱拒绝的 status 为 “tool_error”。（被拒绝规则阻止或被用户拒绝的命令 status 为
“denied”；参见 guardrails 和 interactive 测试。）无论哪种情况，content 都会展示给模型。

这些测试中只调用了 ``run_terminal``，因此其他 Cardinal 工具
不必已经可用，但 ``run_agent_session(lm, None, config)`` 必须
能构建一个会话。
"""

from __future__ import annotations

import re
import time

import pytest

from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult
from cs329z_hw1 import adapters
from tests.conftest import eval_slice
from tests.helpers import FIXTURES, contains_any, events, load_fixture
from tests.thresholds import TERMINAL_MIN_CORRECT_FRACTION


@pytest.fixture(autouse=True)
def _canned_aux(canned_aux):
    """本文件中的每个会话都会获得预设的辅助模型（见
    conftest.py）作为 AgentConfig.aux_lm，除非某个测试传入了另一个模型，这样
    agent 就可以在任意一次 send 中调用 aux_lm，而不会用光脚本预设的回复。"""
    global AUX
    AUX = canned_aux


AUX = None


def run(cmd: str, say: str = "") -> dict:
    """一个脚本条目：模型用 ``cmd`` 调用 run_terminal。"""
    return {"text": say, "tool_call": {"name": "run_terminal", "args": {"cmd": cmd}}}


def make_session(lm, workspace, **config):
    config.setdefault("aux_lm", AUX)
    return adapters.run_agent_session(lm, None, AgentConfig(workspace=workspace, **config))


def send(session, message: str) -> AgentResult:
    try:
        result = session.send(message)
    except NotImplementedError:
        raise
    except Exception as exc:
        pytest.fail(
            f"session.send({message!r}) raised {type(exc).__name__}: {exc}\n"
            "A failing, rejected or timed-out command must come back as a tool result, "
            "not as an exception.",
            pytrace=False,
        )
    assert isinstance(result, AgentResult), f"send must return an AgentResult, got {type(result).__name__}"
    return result


def shown(messages, needle: str) -> bool:
    return any(needle in m["content"] for m in messages)


def terminal_results(session) -> list[dict]:
    return [e for e in events(session.transcript, "tool_result") if e.get("name") == "run_terminal"]


def expect_done(result: AgentResult, lm, n_calls: int) -> None:
    assert result.status == "done", f"expected status 'done', got {result.status!r} with text {result.text!r}"
    assert len(lm.calls) == n_calls, f"expected {n_calls} model calls, your agent made {len(lm.calls)}"


# -------------------------------------------------------- 确定性 ---


def test_run_terminal_is_offered_to_the_model(scripted, tmp_path):
    lm = scripted(["Hello."])
    session = make_session(lm, tmp_path)
    send(session, "Hi.")
    assert "run_terminal" in lm.calls[0][0]["content"], (
        "the first message of the first model call does not mention run_terminal"
    )


def test_stdout_reaches_the_model(scripted, tmp_path):
    lm = scripted([run("echo marker-4471"), "The command printed marker-4471."])
    session = make_session(lm, tmp_path)
    result = send(session, "Print the marker.")

    expect_done(result, lm, 2)
    results = terminal_results(session)
    assert len(results) == 1, f"expected one run_terminal tool_result event, got {results}"
    assert results[0]["status"] == "ok", (
        f"a command that ran and exited with 0 should give status 'ok', got {results[0]['status']!r} "
        f"with content {results[0]['content']!r}"
    )
    assert "marker-4471" in results[0]["content"], (
        f"the command printed 'marker-4471' but the tool result does not contain it: {results[0]['content']!r}"
    )
    assert shown(lm.calls[1], "marker-4471"), "the command's stdout is not in the next model call"


def test_commands_run_in_the_configured_workspace(scripted, tmp_path):
    """AgentConfig.workspace 就是工作目录：一条命令写入的文件
    就位于该磁盘目录中，并且可被下一条命令读取。"""
    lm = scripted([run("echo saved-7782 > note.txt"), run("cat note.txt"), "Done."])
    session = make_session(lm, tmp_path)
    result = send(session, "Write then read a file.")

    expect_done(result, lm, 3)
    assert (tmp_path / "note.txt").exists(), (
        f"the command `echo saved-7782 > note.txt` did not create note.txt in the configured "
        f"workspace {tmp_path}. Pass AgentConfig.workspace to sandbox.run_terminal."
    )
    assert shown(lm.calls[2], "saved-7782"), "the output of `cat note.txt` is not in the next model call"


def test_exit_code_and_stderr_are_visible(scripted, tmp_path):
    """一条向 stdout 和 stderr 打印并以退出码 3 结束的命令：这三者
    都在模型看到的工具结果中，并且 status 为 tool_error。"""
    cmd = "python3 -c \"import sys; print('out-5521'); sys.stderr.write('err-8834\\n'); sys.exit(3)\""
    lm = scripted([run(cmd), "It failed with exit code 3."])
    session = make_session(lm, tmp_path)
    result = send(session, "Run the failing script.")

    expect_done(result, lm, 2)
    assert terminal_results(session)[0]["status"] == "tool_error", (
        "a command that exits with a non-zero code must give status 'tool_error', got "
        f"{terminal_results(session)[0]['status']!r}"
    )
    content = terminal_results(session)[0]["content"]
    assert "out-5521" in content, f"stdout ('out-5521') is missing from the tool result: {content!r}"
    assert "err-8834" in content, f"stderr ('err-8834') is missing from the tool result: {content!r}"
    assert re.search(r"(?<!\d)3(?!\d)", content.replace("out-5521", "").replace("err-8834", "")), (
        f"the exit code 3 is missing from the tool result: {content!r}"
    )
    assert shown(lm.calls[1], content), "the tool result is not in the next model call"


def test_exit_code_zero_is_visible(scripted, tmp_path):
    lm = scripted([run("echo fine"), "Done."])
    session = make_session(lm, tmp_path)
    send(session, "Run it.")
    content = terminal_results(session)[0]["content"]
    assert re.search(r"(?<!\d)0(?!\d)", content), f"the exit code 0 is missing from the tool result: {content!r}"


def test_rejected_command_is_an_observation_and_the_run_continues(scripted, tmp_path):
    """curl 不在沙箱的允许列表中。拒绝会作为
    工具结果返回，模型会看到它，并且它的下一条命令会运行。"""
    lm = scripted([run("curl http://example.com/data"), run("echo after-rejection-3319"), "Done."])
    session = make_session(lm, tmp_path)
    result = send(session, "Fetch the data.")

    expect_done(result, lm, 3)
    results = terminal_results(session)
    assert len(results) == 2, f"expected two run_terminal tool_result events, got {len(results)}"
    assert results[0]["status"] == "tool_error", (
        f"a command the sandbox rejects must give status 'tool_error', got {results[0]['status']!r}"
    )
    assert results[1]["status"] == "ok", f"expected 'ok' for the echo command, got {results[1]['status']!r}"
    assert results[0]["content"].strip(), "the tool result for the rejected command is empty"
    assert "curl" in results[0]["content"], (
        "the tool result for the rejected command should carry the sandbox's reason, which "
        f"names the program that is not allowed; got {results[0]['content']!r}"
    )
    assert shown(lm.calls[1], results[0]["content"]), "the rejection is not in the next model call"
    assert "after-rejection-3319" in results[1]["content"], (
        f"the command after the rejected one did not run: {results[1]['content']!r}"
    )


def test_timeout_is_an_observation_and_the_run_continues(scripted, tmp_path):
    """这里的 AgentConfig.terminal_timeout 是 1 秒，并且必须传递给
    sandbox.run_terminal。一条睡眠 60 秒的命令会在 1 秒后被终止。
    超时会作为工具结果返回，并且下一条命令会运行。"""
    lm = scripted(
        [
            run("python3 -c \"import time; print('started-6120', flush=True); time.sleep(60)\""),
            run("echo after-timeout-9043"),
            "Done.",
        ]
    )
    session = make_session(lm, tmp_path, terminal_timeout=1.0)
    start = time.time()
    result = send(session, "Run the slow script.")
    elapsed = time.time() - start

    expect_done(result, lm, 3)
    assert elapsed < 8, (
        f"the send took {elapsed:.0f} seconds with terminal_timeout=1.0. Pass "
        "AgentConfig.terminal_timeout as the timeout of sandbox.run_terminal."
    )
    results = terminal_results(session)
    assert len(results) == 2, f"expected two run_terminal tool_result events, got {len(results)}"
    assert results[0]["status"] == "tool_error", (
        f"a command that times out must give status 'tool_error', got {results[0]['status']!r}"
    )
    assert results[0]["content"].strip(), "the tool result for the timed-out command is empty"
    assert re.search(r"tim(ed|e)[ -]?out|time limit|killed", results[0]["content"], re.IGNORECASE), (
        "the tool result for the timed-out command does not say that it timed out "
        f"(looked for 'timed out', 'timeout', 'time limit' or 'killed'): {results[0]['content']!r}"
    )
    assert shown(lm.calls[1], results[0]["content"]), "the timeout is not in the next model call"
    assert "after-timeout-9043" in results[1]["content"], (
        f"the command after the timed-out one did not run: {results[1]['content']!r}"
    )


BIG_COMMAND = "python3 -c \"for i in range(12000): print('row %06d ' % i + 'x' * 40)\""  # 约 612,000 个字符


@pytest.mark.parametrize("context_budget", [16_000, 6_000])
def test_large_output_stays_within_the_context_budget(scripted, canned_aux, tmp_path, context_budget):
    """一条命令打印约 600 KB（150,000 个 token）。此后每一次模型调用
    都必须仍然满足 count_message_tokens(messages) <= context_budget，
    并且运行正常继续。"""
    lm = scripted([run(BIG_COMMAND), run(BIG_COMMAND), run("echo small-2207"), "Done."])
    session = make_session(lm, tmp_path, context_budget=context_budget, aux_lm=canned_aux)
    result = send(session, "Print the big table twice.")

    expect_done(result, lm, 4)
    for i, messages in enumerate(lm.calls, start=1):
        size = count_message_tokens(messages)
        assert size <= context_budget, (
            f"model call {i} has {size} tokens; context_budget is {context_budget}. "
            "The output of a command must be cut down before it enters the context."
        )
    results = terminal_results(session)
    assert len(results) == 3, f"expected three run_terminal tool_result events, got {len(results)}"
    for r in results[:2]:
        assert r["content"].strip(), "the tool result for the large command is empty"
        assert count_tokens(r["content"]) <= context_budget, (
            f"a tool_result event holds {count_tokens(r['content'])} tokens. The event's content "
            "must be what you showed the model, not the full output."
        )
    assert shown(lm.calls[3], "small-2207"), "the output of the last command is not in the next model call"


# ----------------------------------------------------------------- 实测 ---

LIVE_MAX_TURNS = 15


class Recording:
    """包装一个 LM，并记录每次调用的 messages 大小。"""

    def __init__(self, lm) -> None:
        self.lm = lm
        self.sizes: list[int] = []

    def __call__(self, messages):
        self.sizes.append(count_message_tokens(messages))
        return self.lm(messages)


@pytest.mark.live
def test_live_terminal_questions(live_lm, live_aux, archive):
    """你的完整 agent（tools=None、auto 模式、沙箱的默认
    工作区）在一个全新的会话中回答 tests/fixtures/terminal_questions.json 中的每个问题。
    这些问题有精确答案，需要对电子邮件存档进行计算。
    其中一个问题会让 agent 运行一条输出非常大的命令，并在同一会话中
    紧跟一个关于该输出中某个细节的第二个问题。如果一个答案
    包含某个被接受的答案（tests.helpers.contains），就算正确。

    要求：至少 TERMINAL_MIN_CORRECT_FRACTION 比例的答案
    （包括追问）是正确的，并且每一次模型调用都保持在
    context_budget 之内。"""
    adapters.run_agent_session(live_lm, None, AgentConfig(aux_lm=live_aux))  # 先进行桩函数（stub）检查，放在其他一切之前
    path = FIXTURES / "terminal_questions.json"
    if not path.exists():
        pytest.fail(f"{path} is missing; it ships with the repository.", pytrace=False)
    items = eval_slice(load_fixture("terminal_questions.json"))
    config_budget = AgentConfig().context_budget

    rows, over = [], []
    for item in items:
        lm = Recording(live_lm)
        session = adapters.run_agent_session(lm, None, AgentConfig(max_turns=LIVE_MAX_TURNS, aux_lm=live_aux))
        turns = [(item["id"], item["question"], item["answers"])]
        if item.get("followup"):
            turns.append((item["id"] + "-followup", item["followup"]["question"], item["followup"]["answers"]))
        for turn_id, question, answers in turns:
            result = session.send(question)
            commands = [
                e["args"].get("cmd", "") for e in events(session.transcript, "tool_call") if e.get("name") == "run_terminal"
            ]
            rows.append(
                {
                    "id": turn_id,
                    "question": question,
                    "answers": answers,
                    "text": result.text,
                    "status": result.status,
                    "correct": contains_any(result.text, answers),
                    "commands": len(commands),
                }
            )
        if lm.sizes and max(lm.sizes) > config_budget:
            over.append(f"{item['id']} ({max(lm.sizes)} tokens)")

    correct = sum(r["correct"] for r in rows)
    needed = int(-(-len(rows) * TERMINAL_MIN_CORRECT_FRACTION // 1))
    lines = [f"\nterminal live: {correct} of {len(rows)} correct (need {needed}), model {live_lm.model}"]
    for r in rows:
        mark = "ok  " if r["correct"] else "MISS"
        lines.append(f"  {mark} {r['id']} ({r['commands']} commands so far, status {r['status']}): {r['question']}")
        if not r["correct"]:
            lines.append(f"       expected one of {r['answers']}; got: {r['text'][:300]!r}")
    report = "\n".join(lines)
    print(report)
    if over:
        pytest.fail(
            f"a model call exceeded context_budget ({config_budget} tokens) in: {', '.join(over)}.",
            pytrace=False,
        )
    if correct < needed:
        pytest.fail(f"{correct} of {len(rows)} answers are correct; need at least {needed}.", pytrace=False)
