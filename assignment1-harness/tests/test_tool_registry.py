"""problem（tool_registry）的测试。确定性：不进行模型调用。

注册表由 ``tests/fixture_tools.py`` 中的测试夹具工具通过 ``run_tool_registry`` 构建。
这些测试使用它的三个方法：``schemas()``、
``validate(name, args)``（返回一个 status 为 unknown_tool 或
invalid_args 的 ToolResult，或者在调用可以运行时返回 None；该工具不会被调用）以及
``execute(name, args)``。每个测试夹具工具都会在其函数每次运行时记录一次，
因此测试可以判断注册表是否执行了某次调用。
"""

from __future__ import annotations

import pytest

from cs329z_hw1.types import ToolResult, ToolSpec
from cs329z_hw1 import adapters
from tests.fixture_tools import DIRECTORY, FAIL_MESSAGE, TOOL_NAMES, make_fixture_tools


def build():
    fx = make_fixture_tools()
    return adapters.run_tool_registry(fx.tools), fx


def execute(registry, name, args) -> ToolResult:
    """调用 registry.execute 并检查返回内容的形状。"""
    try:
        result = registry.execute(name, args)
    except Exception as exc:
        pytest.fail(
            f"execute({name!r}, {args!r}) raised {type(exc).__name__}: {exc}. "
            "execute must return a ToolResult for every input and never raise.",
            pytrace=False,
        )
    assert isinstance(result, ToolResult), (
        f"execute({name!r}, {args!r}) must return a cs329z_hw1.types.ToolResult, "
        f"got {type(result).__name__}: {result!r}"
    )
    assert isinstance(result.content, str), (
        f"execute({name!r}, {args!r}): ToolResult.content must be a str, "
        f"got {type(result.content).__name__}"
    )
    return result


def expect_status(result: ToolResult, status: str, name, args) -> None:
    assert result.status == status, (
        f"execute({name!r}, {args!r}): expected status {status!r}, got "
        f"{result.status!r} with content {result.content!r}"
    )


# ------------------------------------------------------------- schemas ----


def test_schemas_lists_every_tool_in_registration_order():
    """schemas() 按照给出工具的顺序，为每个工具返回一个 dict。"""
    registry, fx = build()
    schemas = registry.schemas()
    assert isinstance(schemas, list), f"schemas() must return a list, got {type(schemas).__name__}"
    names = [s.get("name") if isinstance(s, dict) else s for s in schemas]
    assert names == TOOL_NAMES, (
        f"schemas() must list the tools in registration order {TOOL_NAMES}, got {names}"
    )


def test_schemas_entries_have_name_description_parameters_only():
    """每个条目都恰好具有 name、description、parameters 这些键，
    其值来自 ToolSpec。函数和 read_only 标志不包含在内。"""
    registry, fx = build()
    for schema, spec in zip(registry.schemas(), fx.tools):
        assert set(schema) == {"name", "description", "parameters"}, (
            f"schema for {spec.name!r} must have exactly the keys name, description, "
            f"parameters; got {sorted(schema)}"
        )
        assert schema["description"] == spec.description, (
            f"schema for {spec.name!r}: description differs from the ToolSpec's"
        )
        assert schema["parameters"] == spec.parameters, (
            f"schema for {spec.name!r}: parameters differs from the ToolSpec's"
        )


def test_registration_order_follows_the_input_list():
    """由重新排序后的工具列表构建的注册表会报告该顺序。"""
    fx = make_fixture_tools()
    tools = list(reversed(fx.tools))
    registry = adapters.run_tool_registry(tools)
    names = [s["name"] for s in registry.schemas()]
    assert names == [t.name for t in tools], (
        f"expected schemas() in the order the tools were registered "
        f"{[t.name for t in tools]}, got {names}"
    )


def test_empty_registry():
    """没有工具的注册表没有任何 schema，并报告 unknown_tool。"""
    registry = adapters.run_tool_registry([])
    assert registry.schemas() == [], f"expected [] from schemas(), got {registry.schemas()!r}"
    result = execute(registry, "echo", {"text": "hi"})
    expect_status(result, "unknown_tool", "echo", {"text": "hi"})


# ------------------------------------------------------------------ ok ----


def test_execute_ok_runs_the_tool_once_with_the_arguments():
    registry, fx = build()
    args = {"a": 17, "b": 25}
    result = execute(registry, "add", args)
    expect_status(result, "ok", "add", args)
    assert result.content == "42", f"add(17, 25): expected content '42', got {result.content!r}"
    assert fx.calls == [("add", {"a": 17, "b": 25})], (
        f"expected the add function to run once with a=17, b=25; recorded calls: {fx.calls}"
    )


@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("echo", {"text": "hello\nworld"}, "hello\nworld"),
        ("add", {"a": 1.5, "b": 2}, "3.5"),
        ("lookup", {"key": "it_helpdesk"}, DIRECTORY["it_helpdesk"]),
        ("big_output", {"n_lines": 0}, ""),
        ("write_note", {"text": "first"}, "saved note 1"),
    ],
)
def test_execute_ok_content_is_str_of_return_value(name, args, expected):
    """成功时，content 是工具函数返回值的 str(返回值)。"""
    registry, fx = build()
    result = execute(registry, name, args)
    expect_status(result, "ok", name, args)
    assert result.content == expected, (
        f"execute({name!r}, {args!r}): expected content {expected!r} "
        f"(str of the tool's return value), got {result.content!r}"
    )


@pytest.mark.parametrize("value", [None, 12, 2.5, ["a", 1], {"k": "v"}, True])
def test_non_string_return_values_are_converted_with_str(value):
    spec = ToolSpec(
        name="constant",
        description="Return a fixed value.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        fn=lambda: value,
        read_only=True,
    )
    registry = adapters.run_tool_registry([spec])
    result = execute(registry, "constant", {})
    expect_status(result, "ok", "constant", {})
    assert result.content == str(value), (
        f"the tool returned {value!r}; expected content {str(value)!r}, got {result.content!r}"
    )


def test_side_effects_happen_on_ok():
    registry, fx = build()
    execute(registry, "write_note", {"text": "one"})
    execute(registry, "write_note", {"text": "two"})
    assert fx.notes == ["one", "two"], (
        f"expected write_note to have saved ['one', 'two'], got {fx.notes}"
    )


# ------------------------------------------------------------ validate ----


def validate(registry, name, args):
    """调用 registry.validate 并检查返回内容的形状。"""
    try:
        result = registry.validate(name, args)
    except Exception as exc:
        pytest.fail(
            f"validate({name!r}, {args!r}) raised {type(exc).__name__}: {exc}. "
            "validate must return a ToolResult or None and never raise.",
            pytrace=False,
        )
    assert result is None or isinstance(result, ToolResult), (
        f"validate({name!r}, {args!r}) must return None or a ToolResult, got {result!r}"
    )
    return result


def test_validate_accepts_a_good_call_without_running_it():
    """对于 execute 会运行的调用，validate(name, args) 返回 None，
    并且不调用该工具。"""
    registry, fx = build()
    assert validate(registry, "echo", {"text": "hi"}) is None
    assert validate(registry, "add", {"a": 1, "b": 2}) is None
    assert fx.calls == [], f"validate must not run the tool; recorded calls: {fx.calls}"


def test_validate_rejects_an_unknown_tool():
    registry, fx = build()
    result = validate(registry, "no_such_tool", {"text": "hi"})
    assert result is not None and result.status == "unknown_tool", (
        f"validate of an unknown tool must return a ToolResult with status unknown_tool, got {result!r}"
    )
    assert result.content.strip()
    assert fx.calls == []


@pytest.mark.parametrize("name,args", [("add", {"a": 1}), ("echo", {"text": 5}), ("lookup", {"key": "not_a_key"})])
def test_validate_rejects_invalid_args(name, args):
    registry, fx = build()
    result = validate(registry, name, args)
    assert result is not None and result.status == "invalid_args", (
        f"validate({name!r}, {args!r}) must return a ToolResult with status invalid_args, got {result!r}"
    )
    assert result.content.strip()
    assert fx.calls == []


def test_validate_and_execute_agree():
    """execute 拒绝的调用与 validate 拒绝的完全一致，且 status 相同。"""
    registry, fx = build()
    for name, args in [("echo", {"text": "hi"}), ("no_such_tool", {}), ("add", {"a": 1})]:
        checked = validate(registry, name, args)
        ran = execute(registry, name, args)
        if checked is None:
            assert ran.status == "ok", f"validate accepted {name}({args}) but execute returned {ran.status}"
        else:
            assert ran.status == checked.status, (
                f"validate returned {checked.status} for {name}({args}) but execute returned {ran.status}"
            )


# -------------------------------------------------------- unknown_tool ----


@pytest.mark.parametrize("name", ["no_such_tool", "", "Echo", "echo "])
def test_unknown_tool(name):
    """一个未注册的名称（名称区分大小写并
    精确比较）会给出 status unknown_tool，且不运行任何东西。"""
    registry, fx = build()
    result = execute(registry, name, {"text": "hi"})
    expect_status(result, "unknown_tool", name, {"text": "hi"})
    assert result.content.strip(), "unknown_tool: content must describe the error, got an empty string"
    assert fx.calls == [], f"no tool function should run for an unknown tool; recorded calls: {fx.calls}"


# -------------------------------------------------------- invalid_args ----

INVALID_CASES = [
    pytest.param("add", {"a": 1}, id="missing-required"),
    pytest.param("add", {}, id="all-missing"),
    pytest.param("add", {"a": "1", "b": 2}, id="string-for-number"),
    pytest.param("echo", {"text": 5}, id="number-for-string"),
    pytest.param("big_output", {"n_lines": 2.5}, id="float-for-integer"),
    pytest.param("big_output", {"n_lines": "3"}, id="string-for-integer"),
    pytest.param("add", {"a": 1, "b": 2, "c": 3}, id="extra-argument"),
    pytest.param("fail", {"why": "x"}, id="extra-argument-no-params"),
    pytest.param("lookup", {"key": "not_a_key"}, id="value-not-in-enum"),
    pytest.param("slow", {"seconds": 60}, id="above-maximum"),
    pytest.param("echo", {"text": None}, id="null-for-string"),
]


@pytest.mark.parametrize("name,args", INVALID_CASES)
def test_invalid_args_are_rejected_without_running_the_tool(name, args):
    """未通过工具 JSON Schema 的参数会给出 status invalid_args、
    描述问题的非空 content，并且工具函数不会被
    调用。"""
    registry, fx = build()
    result = execute(registry, name, args)
    expect_status(result, "invalid_args", name, args)
    assert result.content.strip(), "invalid_args: content must describe the error, got an empty string"
    assert fx.calls == [], (
        f"execute({name!r}, {args!r}): the tool function must not run when the "
        f"arguments are invalid; recorded calls: {fx.calls}"
    )


def test_valid_call_after_invalid_call_still_works():
    registry, fx = build()
    execute(registry, "add", {"a": 1})
    result = execute(registry, "add", {"a": 1, "b": 2})
    expect_status(result, "ok", "add", {"a": 1, "b": 2})
    assert result.content == "3", f"expected content '3', got {result.content!r}"


# ---------------------------------------------------------- tool_error ----


def test_tool_that_raises_gives_tool_error_with_the_exception_message():
    """当工具函数抛出异常时，execute 返回 status tool_error，
    并且 content 中包含该异常的消息。"""
    registry, fx = build()
    result = execute(registry, "fail", {})
    expect_status(result, "tool_error", "fail", {})
    assert FAIL_MESSAGE in result.content, (
        f"the tool raised RuntimeError({FAIL_MESSAGE!r}); expected that message in "
        f"content, got {result.content!r}"
    )
    assert fx.count("fail") == 1, f"expected fail to run exactly once, ran {fx.count('fail')} times"


@pytest.mark.parametrize(
    "exc", [ValueError("bad value 9127"), KeyError("missing key 9127"), ZeroDivisionError("division 9127")]
)
def test_any_exception_type_is_contained(exc):
    def boom():
        raise exc

    spec = ToolSpec(
        name="boom",
        description="Raise an exception.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        fn=boom,
        read_only=True,
    )
    registry = adapters.run_tool_registry([spec])
    result = execute(registry, "boom", {})
    expect_status(result, "tool_error", "boom", {})
    assert "9127" in result.content, (
        f"the tool raised {exc!r}; expected the exception's message in content, "
        f"got {result.content!r}"
    )


def test_registry_keeps_working_after_a_tool_error():
    registry, fx = build()
    execute(registry, "fail", {})
    result = execute(registry, "echo", {"text": "still here"})
    expect_status(result, "ok", "echo", {"text": "still here"})
    assert result.content == "still here", f"expected content 'still here', got {result.content!r}"
