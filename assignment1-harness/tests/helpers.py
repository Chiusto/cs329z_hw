"""测试共用的小型辅助函数（课程提供；请勿修改）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


def truncated(text: str = "", *, max_tokens: int = 64):
    """一条会抛出 OutputTruncated 的 ScriptedLM 脚本条目，正如真实 LM 在
    模型于 max_tokens 处停止时所做的那样。``text`` 是模型到目前为止已经
    写出的内容（``exc.text``）。"""
    from cs329z_hw1.llm import OutputTruncated

    def raise_it(messages):
        raise OutputTruncated(
            text, model="scripted", max_tokens=max_tokens, output_tokens=max_tokens, reasoning_tokens=max_tokens - len(text.split())
        )

    return raise_it


def load_fixture(name: str):
    """加载 tests/fixtures/<name>（.json，或 .jsonl 则返回列表）。"""
    path = FIXTURES / name
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    """转换为小写，去掉数字内部的千位分隔符，把其他每一段非字母数字序列
    变成一个空格。"$1,250.00 (USD)" -> "1250 00 usd"。"""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def contains(text: str, alias: str) -> bool:
    """若 ``alias`` 在归一化后以完整词元序列的形式出现在 ``text`` 中，则
    返回 True。contains("There were 120 emails", "12") 为 False。"""
    haystack = f" {normalize(text)} "
    needle = normalize(alias)
    return bool(needle) and f" {needle} " in haystack


def contains_any(text: str, aliases) -> bool:
    return any(contains(text, alias) for alias in aliases)


def events(transcript, type_: str) -> list[dict]:
    """对话记录（transcript）中某一类型的全部事件，按顺序排列。"""
    return [e for e in transcript if e.get("type") == type_]
