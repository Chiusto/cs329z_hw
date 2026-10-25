"""problem（agent_loop）的测试。确定性：不调用模型。

每个测试都用 ScriptedLM 的 ``run_agent_session`` 以及
``tests/fixture_tools.py`` 中的测试夹具（fixture）工具构建一个会话。脚本化的
工具调用由 ``run_format_tool_call`` 以你自己的格式写出。测试读取三样
东西：你的 agent 发送给模型的消息（``lm.calls``）、运行了哪些
测试夹具工具（``fx.calls``），以及对话记录（transcript）。它们从不检查你的
提示词（prompt）的措辞，也不检查你如何把工具结果呈现给模型，只检查
结果的 content 字符串是否出现在下一次模型调用的某处。
"""

from __future__ import annotations

import copy

import pytest

from cs329z_hw1.llm import ScriptExhausted
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult, ToolCall
from cs329z_hw1 import adapters
from tests.fixture_tools import DIRECTORY, FAIL_MESSAGE, TOOL_NAMES, make_fixture_tools
from tests.helpers import events, truncated

KNOWN_TYPES = ("user", "assistant", "tool_call", "tool_result", "error")


@pytest.fixture(autouse=True)
def _canned_aux(canned_aux):
    """本文件中的每个会话都会得到预设的辅助模型（见
    conftest.py）作为 AgentConfig.aux_lm，除非某个测试传入另一个，因此
    agent 可以在任意一次 send 中调用 aux_lm，而不消耗脚本化的回复。"""
    global AUX
    AUX = canned_aux


AUX = None


# ------------------------------------------------------------- 辅助函数 ----


def call(name: str, _say: str = "", **args) -> dict:
    """一个脚本条目：一条模型回复，它说出 ``_say`` 并以 ``args``
    调用 ``name``。"""
    return {"text": _say, "tool_call": {"name": name, "args": args}}


def two_calls_reply() -> str:
    """一条无法被解析的回复：一条回复中包含两个格式化后的调用。"""
    first = adapters.run_format_tool_call("", ToolCall("add", {"a": 1, "b": 2}))
    second = adapters.run_format_tool_call("", ToolCall("echo", {"text": "second"}))
    return first + "\n" + second


def malformed(kind: str):
    """给定种类的一条畸形回复的脚本条目。"""
    if kind == "unparseable":
        return two_calls_reply()
    if kind == "unknown_tool":
        return call("no_such_tool", x=1)
    if kind == "invalid_args":
        return call("add", a=1)  # 缺少 b
    raise ValueError(kind)


MALFORMED_KINDS = ["unparseable", "unknown_tool", "invalid_args"]


def make_session(lm, fx=None, **config):
    fx = fx if fx is not None else make_fixture_tools()
    config.setdefault("aux_lm", AUX)
    session = adapters.run_agent_session(lm, fx.tools, AgentConfig(**config))
    return session, fx


def send(session, message: str) -> AgentResult:
    """session.send，并带有每个测试都依赖的检查。"""
    try:
        result = session.send(message)
    except NotImplementedError:
        raise
    except Exception as exc:
        pytest.fail(
            f"session.send({message!r}) raised {type(exc).__name__}: {exc}\n"
            "send must return an AgentResult and not raise.",
            pytrace=False,
        )
    assert isinstance(result, AgentResult), (
        f"send must return a cs329z_hw1.types.AgentResult, got {type(result).__name__}"
    )
    assert isinstance(result.text, str), f"AgentResult.text must be a str, got {result.text!r}"
    return result


def known(transcript) -> list[dict]:
    """按顺序返回 types.py 中列出的类型的对话记录事件。"""
    return [e for e in transcript if e.get("type") in KNOWN_TYPES]


def types_of(transcript) -> list[str]:
    return [e["type"] for e in known(transcript)]


def shown(messages, needle: str) -> bool:
    """若 ``needle`` 出现在任意消息的 content 中则为 True。"""
    return any(needle in m["content"] for m in messages)


def expect_status(result: AgentResult, status: str) -> None:
    assert result.status == status, (
        f"expected status {status!r}, got {result.status!r} with text {result.text!r}"
    )


def expect_lm_calls(lm, n: int) -> None:
    assert len(lm.calls) == n, f"expected exactly {n} model calls, your agent made {len(lm.calls)}"


# ------------------------------------------------------- 纯文本回答 -----


def test_plain_answer(scripted):
    """模型不调用工具直接回答：一次模型调用，状态为 done，
    回答位于 AgentResult.text，对话记录包含一个 user 事件和一个
    持有原始回复的 assistant 事件。"""
    lm = scripted(["The office opens at 8 am."])
    session, fx = make_session(lm)
    result = send(session, "When does the office open?")

    expect_status(result, "done")
    expect_lm_calls(lm, 1)
    assert "The office opens at 8 am." in result.text, (
        f"expected the model's answer in AgentResult.text, got {result.text!r}"
    )
    assert fx.calls == [], f"no tool should run for a plain answer; recorded calls: {fx.calls}"
    assert known(session.transcript) == [
        {"type": "user", "content": "When does the office open?"},
        {"type": "assistant", "content": lm.replies[0]},
    ], f"unexpected transcript for a plain answer: {known(session.transcript)}"


def test_first_model_call_has_the_tools_and_the_user_message(scripted):
    """第一次模型调用的第一条消息（系统提示词）提到了
    每一个工具，并且用户的消息出现在该调用的某处。"""
    lm = scripted(["Hello."])
    session, fx = make_session(lm)
    send(session, "A message with the marker QX-7719.")

    messages = lm.calls[0]
    missing = [name for name in TOOL_NAMES if name not in messages[0]["content"]]
    assert not missing, (
        f"the first message of the first model call does not mention these tools: "
        f"{missing}. It should include your run_render_tools output."
    )
    assert shown(messages, "QX-7719"), "the user's message does not appear in the first model call"


# -------------------------------------------------------- 工具调用 ------


def test_tool_call_then_answer(scripted):
    """先一次工具调用，然后是一个回答。工具以脚本化的
    参数运行一次，其输出出现在下一次模型调用中，对话记录
    依次记录 user、assistant、tool_call、tool_result、assistant。"""
    lm = scripted([call("lookup", "Looking it up.", key="it_helpdesk"), "It is extension 4410."])
    session, fx = make_session(lm)
    result = send(session, "What is the helpdesk extension?")

    expect_status(result, "done")
    expect_lm_calls(lm, 2)
    assert fx.calls == [("lookup", {"key": "it_helpdesk"})], (
        f"expected lookup to run once with key='it_helpdesk'; recorded calls: {fx.calls}"
    )
    output = DIRECTORY["it_helpdesk"]
    assert shown(lm.calls[1], output), (
        f"the tool returned {output!r}, but that string is not in any message of the "
        "next model call. The model must see the tool result."
    )
    assert "It is extension 4410." in result.text, f"expected the final answer in text, got {result.text!r}"

    assert types_of(session.transcript) == ["user", "assistant", "tool_call", "tool_result", "assistant"], (
        f"expected transcript events user, assistant, tool_call, tool_result, assistant; "
        f"got {types_of(session.transcript)}"
    )
    _, first_reply, tool_call, tool_result, last_reply = known(session.transcript)
    assert first_reply["content"] == lm.replies[0], "the assistant event must hold the raw model reply"
    assert last_reply["content"] == lm.replies[1], "the assistant event must hold the raw model reply"
    assert tool_call.get("name") == "lookup" and tool_call.get("args") == {"key": "it_helpdesk"}, (
        f"expected a tool_call event with name 'lookup' and args {{'key': 'it_helpdesk'}}, got {tool_call}"
    )
    assert tool_result.get("name") == "lookup" and tool_result.get("status") == "ok", (
        f"expected a tool_result event with name 'lookup' and status 'ok', got {tool_result}"
    )
    assert output in tool_result.get("content", ""), (
        f"expected the tool output {output!r} in the tool_result event's content, got {tool_result}"
    )
    assert shown(lm.calls[1], tool_result["content"]), (
        "the tool_result event's content must be the string shown to the model, but it "
        "does not appear in the next model call"
    )


def test_several_steps(scripted):
    """三次工具调用和一个回答：四次模型调用，工具按
    脚本化的顺序运行，且每个结果在随后的模型调用中可见。"""
    lm = scripted(
        [
            call("add", a=17, b=25),
            call("lookup", key="parking_office"),
            call("write_note", text="sum is 42"),
            "All three steps are finished.",
        ]
    )
    session, fx = make_session(lm)
    result = send(session, "Do the three steps.")

    expect_status(result, "done")
    expect_lm_calls(lm, 4)
    assert fx.calls == [
        ("add", {"a": 17, "b": 25}),
        ("lookup", {"key": "parking_office"}),
        ("write_note", {"text": "sum is 42"}),
    ], f"the tools did not run in the scripted order with the scripted args: {fx.calls}"
    assert fx.notes == ["sum is 42"], f"expected one saved note, got {fx.notes}"
    for i, output in enumerate(["42", DIRECTORY["parking_office"], "saved note 1"], start=1):
        assert shown(lm.calls[i], output), (
            f"tool output {output!r} from step {i} is not in any message of model call {i + 1}"
        )
    assert types_of(session.transcript) == (
        ["user"] + ["assistant", "tool_call", "tool_result"] * 3 + ["assistant"]
    ), f"unexpected transcript event order: {types_of(session.transcript)}"
    statuses = [e["status"] for e in events(session.transcript, "tool_result")]
    assert statuses == ["ok", "ok", "ok"], f"expected three ok tool results, got {statuses}"


def test_earlier_results_stay_visible(scripted):
    """在默认预算和短会话下，第一个工具结果
    仍然在最后一次模型调用的上下文中。"""
    lm = scripted([call("lookup", key="hq_address"), call("add", a=1, b=2), "Done."])
    session, fx = make_session(lm)
    send(session, "Look up the address, then add.")
    assert shown(lm.calls[2], DIRECTORY["hq_address"]), (
        "the first tool result is missing from the third model call; the model needs "
        "the whole conversation so far"
    )


def test_tool_that_raises_gives_tool_error_and_the_run_continues(scripted):
    """抛出异常的工具会产生一个 status 为 tool_error 的 tool_result，
    其 content 包含异常消息；模型看到它，运行
    继续进行。"""
    lm = scripted([call("fail"), "The tool failed, so I cannot complete that."])
    session, fx = make_session(lm)
    result = send(session, "Run the failing tool.")

    expect_status(result, "done")
    expect_lm_calls(lm, 2)
    results = events(session.transcript, "tool_result")
    assert len(results) == 1 and results[0]["status"] == "tool_error", (
        f"expected one tool_result event with status 'tool_error', got {results}"
    )
    assert FAIL_MESSAGE in results[0]["content"], (
        f"expected the exception message {FAIL_MESSAGE!r} in the tool_result content, "
        f"got {results[0]['content']!r}"
    )
    assert shown(lm.calls[1], FAIL_MESSAGE), (
        "the exception message is not in any message of the next model call"
    )


def test_tool_errors_do_not_count_as_malformed(scripted):
    """tool_error 不算畸形回复：连续四次失败的调用
    也不会结束运行。"""
    lm = scripted([call("fail")] * 4 + ["Giving up on that tool."])
    session, fx = make_session(lm)
    result = send(session, "Keep trying the failing tool.")
    expect_status(result, "done")
    expect_lm_calls(lm, 5)
    assert fx.count("fail") == 4, f"expected fail to run 4 times, ran {fx.count('fail')}"


# ---------------------------------------------------- 畸形回复 ---


@pytest.mark.parametrize("kind", MALFORMED_KINDS)
def test_malformed_reply_then_recovery(scripted, kind):
    """一条畸形回复，然后是一个有效调用，然后是一个回答。错误被
    反馈给模型（其文本出现在下一次模型调用中），畸形回复不会
    运行任何东西，运行以状态 done 结束。

    unparseable：一条回复中有两个调用。对话记录得到一个 assistant
    事件，然后是一个持有回传消息的 error 事件。
    unknown_tool / invalid_args：对话记录得到一个具有
    该状态的 tool_result 事件，持有注册表的错误内容。"""
    lm = scripted([malformed(kind), call("echo", text="recovered"), "Recovered and finished."])
    session, fx = make_session(lm)
    result = send(session, "Do the task.")

    expect_status(result, "done")
    expect_lm_calls(lm, 3)
    assert fx.calls == [("echo", {"text": "recovered"})], (
        f"only the valid echo call should have run; recorded calls: {fx.calls}"
    )

    if kind == "unparseable":
        assert types_of(session.transcript)[:3] == ["user", "assistant", "error"], (
            f"after an unparseable reply the transcript should continue with an "
            f"assistant event and an error event; got {types_of(session.transcript)}"
        )
        feedback = events(session.transcript, "error")[0].get("content", "")
    else:
        results = events(session.transcript, "tool_result")
        assert results and results[0]["status"] == kind, (
            f"expected the first tool_result event to have status {kind!r}, got {results[:1]}"
        )
        feedback = results[0].get("content", "")
    assert isinstance(feedback, str) and feedback.strip(), (
        f"the error fed back to the model must be a non-empty string, got {feedback!r}"
    )
    assert shown(lm.calls[1], feedback), (
        f"the error text recorded in the transcript ({feedback!r}) does not appear in "
        "the next model call. The model must see the error to recover."
    )


def test_reply_cut_off_at_max_tokens_then_recovery(scripted):
    """第一次模型调用抛出 OutputTruncated（模型在
    max_tokens 处停止），然后是一个有效调用，然后是一个回答。被截断的回复
    是畸形回复：send 不得抛出异常，对话记录会为它记录一个 error 事件，
    并且运行以状态 done 结束。"""
    lm = scripted([truncated("I will call echo with"), call("echo", text="recovered"), "Recovered and finished."])
    session, fx = make_session(lm)
    result = send(session, "Do the task.")

    expect_status(result, "done")
    expect_lm_calls(lm, 3)
    assert fx.calls == [("echo", {"text": "recovered"})], (
        f"only the valid echo call should have run; recorded calls: {fx.calls}"
    )
    errors = events(session.transcript, "error")
    assert errors and isinstance(errors[0].get("content"), str) and errors[0]["content"].strip(), (
        f"the transcript needs an error event with non-empty content for the cut-off reply; "
        f"got event types {types_of(session.transcript)}"
    )


def test_malformed_counter_resets_after_a_good_reply(scripted):
    """两条畸形回复、一个有效调用、再两条畸形回复，然后
    是一个回答。没有出现连续三条畸形回复，因此
    六次模型调用之后状态为 done。"""
    lm = scripted(
        [
            malformed("unparseable"),
            malformed("unknown_tool"),
            call("echo", text="ok"),
            malformed("invalid_args"),
            malformed("unparseable"),
            "Finished.",
        ]
    )
    session, fx = make_session(lm)
    result = send(session, "Do the task.")
    expect_status(result, "done")
    expect_lm_calls(lm, 6)


@pytest.mark.parametrize(
    "kinds",
    [
        ["unparseable"] * 3,
        ["unknown_tool"] * 3,
        ["invalid_args"] * 3,
        ["invalid_args", "unparseable", "unknown_tool"],
    ],
    ids=["unparseable", "unknown_tool", "invalid_args", "mixed"],
)
def test_three_consecutive_malformed_replies_end_the_send(scripted, kinds):
    """在第三条连续畸形回复之后，send 以状态
    malformed 结束。恰好进行三次模型调用，且不运行任何工具。"""
    lm = scripted([malformed(k) for k in kinds] + ["This reply must not be requested."] * 3)
    session, fx = make_session(lm)
    result = send(session, "Do the task.")

    expect_status(result, "malformed")
    expect_lm_calls(lm, 3)
    assert fx.calls == [], f"no tool should run for malformed replies; recorded calls: {fx.calls}"
    assert result.text.strip(), "AgentResult.text must tell the user something when the run stops"


def test_session_is_usable_after_a_malformed_stop(scripted):
    lm = scripted([malformed("unparseable")] * 3 + ["Here is a normal answer."])
    session, fx = make_session(lm)
    expect_status(send(session, "First request."), "malformed")
    second = send(session, "Second request.")
    expect_status(second, "done")
    expect_lm_calls(lm, 4)


def test_exception_from_the_model_is_not_swallowed(scripted):
    """send 会捕获工具抛出的每一个异常，但模型调用本身
    抛出的异常会传播给调用者。这里的脚本
    只有一条回复（一个工具调用），因此第二次模型调用会抛出
    ScriptExhausted。send 必须让它通过，而不是把它变成一个结果。"""
    lm = scripted([call("echo", text="once")])
    session, fx = make_session(lm)
    with pytest.raises(ScriptExhausted):
        session.send("Echo, then answer.")
    assert len(lm.calls) == 2, (
        f"expected the second model call to raise after one tool call; the model was called {len(lm.calls)} times"
    )


# ------------------------------------------------------------- 限制 -----


@pytest.mark.parametrize("max_turns", [1, 4])
def test_max_turns(scripted, max_turns):
    """模型不断调用工具。send 在恰好 max_turns 次
    模型调用之后停止，状态为 max_turns，text 非空，且不抛出异常。"""
    lm = scripted([call("echo", text="again")], repeat_last=True)
    session, fx = make_session(lm, max_turns=max_turns)
    result = send(session, "Loop forever.")

    expect_status(result, "max_turns")
    expect_lm_calls(lm, max_turns)
    assert result.text.strip(), "AgentResult.text must tell the user the run did not finish"


def test_answer_on_the_last_allowed_turn_is_done(scripted):
    lm = scripted([call("echo", text="x"), call("echo", text="y"), "Final answer."])
    session, fx = make_session(lm, max_turns=3)
    result = send(session, "Three turns.")
    expect_status(result, "done")
    expect_lm_calls(lm, 3)


def test_max_turns_applies_to_each_send_separately(scripted):
    lm = scripted([call("echo", text="1"), "First done.", call("echo", text="2"), "Second done."])
    session, fx = make_session(lm, max_turns=2)
    expect_status(send(session, "First."), "done")
    expect_status(send(session, "Second."), "done")
    expect_lm_calls(lm, 4)


def spent_per_call(lm) -> list[int]:
    """每次模型调用所计入的 token：count_message_tokens(messages) +
    count_tokens(reply)。"""
    return [count_message_tokens(m) + count_tokens(r) for m, r in zip(lm.calls, lm.replies)]


def test_token_budget_stops_before_the_next_call(scripted):
    """一次 send 的 token 总量是对其各次模型调用求
    count_message_tokens(messages) + count_tokens(reply) 之和。在每次模型
    调用之前，如果到目前为止的总量 >= token_budget，send 就以状态
    token_budget 停止。当 token_budget=1 时，第一次调用会发生（总量为 0），
    第二次则不会发生。"""
    lm = scripted([call("echo", text="again")], repeat_last=True)
    session, fx = make_session(lm, token_budget=1)
    result = send(session, "Loop forever.")

    expect_status(result, "token_budget")
    expect_lm_calls(lm, 1)
    assert result.text.strip(), "AgentResult.text must tell the user the run did not finish"


def test_token_budget_is_checked_only_before_a_model_call(scripted):
    """在一次越过预算的调用中到达的最终回答仍然
    是最终回答：状态 done。"""
    lm = scripted(["A complete answer."])
    session, fx = make_session(lm, token_budget=1)
    result = send(session, "One call is enough.")
    expect_status(result, "done")
    expect_lm_calls(lm, 1)


def test_token_budget_stops_at_the_right_call(scripted):
    """测量你的第一次模型调用的大小，设置约为四次
    此类调用的预算，并让模型循环。send 必须在运行总量 >= 预算的
    第一个位置以状态 token_budget 停止：最后一次调用之前的
    总量低于预算，而在它之后的总量达到或超过预算。"""
    probe = scripted(["ok"])
    probe_session, _ = make_session(probe)
    send(probe_session, "Loop forever.")
    budget = 4 * count_message_tokens(probe.calls[0]) + 400

    lm = scripted([call("big_output", n_lines=10)], repeat_last=True)
    session, fx = make_session(lm, token_budget=budget, max_turns=200)
    result = send(session, "Loop forever.")

    expect_status(result, "token_budget")
    assert result.text.strip(), "AgentResult.text must tell the user the run did not finish"
    spent = spent_per_call(lm)
    total, before_last = sum(spent), sum(spent[:-1])
    assert before_last < budget, (
        f"token_budget={budget}. Your agent made {len(spent)} model calls costing {spent} "
        f"tokens. The total before the last call was {before_last}, which is already >= "
        "the budget, so the last call should not have been made."
    )
    assert total >= budget, (
        f"token_budget={budget}. Your agent stopped after {len(spent)} model calls costing "
        f"{spent} tokens, a total of {total}, which is below the budget. It should have "
        "continued."
    )


# ------------------------------------------------- 会话与对话记录


def test_second_send_sees_the_first_exchange(scripted):
    """一个会话就是一次对话：第二次 send 的第一次模型调用
    包含第一条用户消息和第一个回答。"""
    lm = scripted(["Noted, badge 58213.", "Your badge number is 58213."])
    session, fx = make_session(lm)
    first = send(session, "My badge number is 58213. Remember the code word HERON.")
    second = send(session, "What is my badge number?")

    expect_status(first, "done")
    expect_status(second, "done")
    expect_lm_calls(lm, 2)
    assert shown(lm.calls[1], "HERON"), (
        "the first user message is not in the first model call of the second send"
    )
    assert shown(lm.calls[1], "Noted, badge 58213."), (
        "the first answer is not in the first model call of the second send"
    )
    assert shown(lm.calls[1], "What is my badge number?"), (
        "the second user message is not in the model call of the second send"
    )


def test_second_send_sees_earlier_tool_results(scripted):
    lm = scripted([call("lookup", key="guest_wifi"), "I looked it up.", "As found before."])
    session, fx = make_session(lm)
    send(session, "Look up the wifi.")
    send(session, "What was it again?")
    assert shown(lm.calls[2], DIRECTORY["guest_wifi"]), (
        "the tool result from the first send is not in the model call of the second send"
    )


def test_transcript_is_append_only_across_sends(scripted):
    """第一次 send 的事件在第二次 send 之后保持不变，
    第二次 send 在它们之后追加自己的事件。"""
    lm = scripted([call("add", a=2, b=3), "Five.", call("echo", text="hi"), "Done."])
    session, fx = make_session(lm)
    send(session, "Add 2 and 3.")
    before = copy.deepcopy(list(session.transcript))
    send(session, "Now echo hi.")
    after = list(session.transcript)

    assert after[: len(before)] == before, (
        "the transcript events recorded by the first send changed during the second "
        "send. The transcript is append-only."
    )
    assert types_of(after) == (
        ["user", "assistant", "tool_call", "tool_result", "assistant"] * 2
    ), f"unexpected transcript event order after two sends: {types_of(after)}"
    users = [e["content"] for e in events(after, "user")]
    assert users == ["Add 2 and 3.", "Now echo hi."], f"unexpected user events: {users}"


def test_result_transcript_equals_session_transcript(scripted):
    """AgentResult.transcript 是 send 返回那一刻的
    整个会话对话记录。它是一份副本：之后的 send 不会改变它。"""
    lm = scripted([call("add", a=2, b=3), "Five.", "Second answer."])
    session, fx = make_session(lm)
    first = send(session, "Add 2 and 3.")
    assert first.transcript == session.transcript, (
        "AgentResult.transcript differs from session.transcript after the first send"
    )
    at_return = copy.deepcopy(first.transcript)
    second = send(session, "Another message.")
    assert first.transcript == at_return, (
        "AgentResult.transcript must be a copy of the transcript at the time send "
        "returned; yours changed after a later send, which means you returned the live list"
    )
    assert second.transcript == session.transcript, (
        "AgentResult.transcript differs from session.transcript after the second send"
    )
    n = len(first.transcript)
    assert len(second.transcript) > n and second.transcript[:n] == first.transcript, (
        "the second AgentResult.transcript must contain the whole session: the first "
        "send's events, then the second send's"
    )


def test_two_sessions_do_not_share_a_conversation(scripted):
    lm1 = scripted(["First session answer."])
    lm2 = scripted(["Second session answer."])
    session1, _ = make_session(lm1)
    session2, _ = make_session(lm2)
    send(session1, "The marker is ZK-4402.")
    send(session2, "Hello.")
    assert not shown(lm2.calls[0], "ZK-4402"), (
        "a message from one session appeared in another session's model call"
    )
    assert len(events(session2.transcript, "user")) == 1, (
        "a new session must start with an empty transcript"
    )


def test_auto_mode_runs_a_non_read_only_tool_without_a_user(scripted):
    """在 auto 模式（默认）下不需要批准：write_note 不是
    只读的，但在 AgentConfig.user 保持为 None 时仍会运行。set_mode 接受
    "auto" 和 "confirm"。"""
    lm = scripted([call("write_note", text="auto mode note"), "Saved."])
    session, fx = make_session(lm, mode="auto")
    session.set_mode("confirm")
    session.set_mode("auto")
    result = send(session, "Save a note.")
    expect_status(result, "done")
    assert fx.notes == ["auto mode note"], f"expected the note to be saved, got {fx.notes}"
