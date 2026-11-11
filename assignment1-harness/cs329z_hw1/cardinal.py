"""课程提供的 Cardinal 工具集定义。

``CARDINAL_TOOLS`` 为你的 agent 提供的十个工具中的每一个固定了它的名称、
其参数的 JSON Schema，以及它是否为只读。测试和模拟用户依赖这些名称和
参数名，因此不要改动它们。你可以注册自己额外的工具。

有两件事留给你：每个工具的实现，以及它的描述（模型用来判断何时以及
如何调用它的文本）。``cardinal_spec`` 把这两者与固定部分组合成一个
``ToolSpec``：

    spec = cardinal_spec("search_docs", "Search the ... (your text)", my_search_docs)
"""

from __future__ import annotations

import copy
from typing import Any, Callable

from cs329z_hw1.types import ToolSpec


def _schema(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_K = {"type": "integer", "minimum": 1, "default": 5}

# 名称 -> {"parameters": JSON Schema, "read_only": bool}，顺序固定。
# 非只读的工具在 confirm 模式下需要用户批准。
# ``remember`` 只写入 agent 自己的记忆（memory）存储，因此标记为
# 只读，不需要批准。
CARDINAL_TOOLS: dict[str, dict[str, Any]] = {
    "search_emails": {
        "parameters": _schema({"query": _STRING, "k": _K}, ["query"]),
        "read_only": True,
    },
    "read_email": {
        "parameters": _schema({"email_id": _STRING}, ["email_id"]),
        "read_only": True,
    },
    "email_qa": {
        "parameters": _schema({"question": _STRING}, ["question"]),
        "read_only": True,
    },
    "daily_digest": {
        "parameters": _schema(
            {"date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}}, ["date"]
        ),
        "read_only": True,
    },
    "search_docs": {
        "parameters": _schema({"query": _STRING, "k": _K}, ["query"]),
        "read_only": True,
    },
    "read_doc": {
        "parameters": _schema(
            {
                "doc_id": _STRING,
                "start_line": {"type": "integer", "minimum": 1, "default": 1},
            },
            ["doc_id"],
        ),
        "read_only": True,
    },
    "run_terminal": {
        "parameters": _schema({"cmd": _STRING}, ["cmd"]),
        "read_only": False,
    },
    "remember": {
        "parameters": _schema({"fact": _STRING}, ["fact"]),
        "read_only": True,
    },
    "recall": {
        "parameters": _schema({"query": _STRING}, ["query"]),
        "read_only": True,
    },
    "ask_user": {
        "parameters": _schema({"question": _STRING}, ["question"]),
        "read_only": True,
    },
}


def cardinal_spec(name: str, description: str, fn: Callable[..., Any]) -> ToolSpec:
    """为名为 ``name`` 的 Cardinal 工具构建 ``ToolSpec``。

    ``description`` 和 ``fn`` 由你提供。参数 schema 和只读标志来自
    ``CARDINAL_TOOLS``。``fn`` 会以关键字参数的形式接收参数被调用，例如
    ``fn(query="...", k=3)``。模型省略的可选参数不会被填充，因此请在
    ``fn`` 的签名中为它们给出默认值（k=5、start_line=1）。
    """
    if name not in CARDINAL_TOOLS:
        raise KeyError(
            f"{name!r} is not a Cardinal tool. Known tools: {', '.join(CARDINAL_TOOLS)}"
        )
    entry = CARDINAL_TOOLS[name]
    return ToolSpec(
        name=name,
        description=description,
        parameters=copy.deepcopy(entry["parameters"]),
        fn=fn,
        read_only=entry["read_only"],
    )
