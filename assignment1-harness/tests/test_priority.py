"""用于题目（priority）的测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1 import adapters
from tests.conftest import eval_slice
from tests.helpers import load_fixture
from tests.thresholds import PRIORITY_MIN_ACCURACY

CATEGORIES = ("urgent", "normal", "ignore", "unknown")

EMAILS = [
    {
        "id": "em-90001",
        "thread_id": "th-90001",
        "reply_to": None,
        "from": "dana.ortiz@cardinal.example",
        "to": ["sam.lee@cardinal.example"],
        "date": "2001-05-14T15:02:00Z",
        "subject": "Need your sign-off on the Q2 forecast by 5pm today",
        "body": "Sam,\n\nFinance closes the book at 5pm. Please reply with your approval.\n\nDana",
    },
    {
        "id": "em-90002",
        "thread_id": "th-90002",
        "reply_to": None,
        "from": "deals@officesupplies.example",
        "to": ["sam.lee@cardinal.example"],
        "date": "2001-05-14T16:40:00Z",
        "subject": "",
        "body": "Here is our forecast\n\n ",
    },
]

# 无论你的提示词要求什么，脚本模型都用这些内容回复。除个别巧合之外，它们
# 都不是按你的格式写成的。NO_LABEL 中的回复完全不含任何标签词，因此必须
# 得到 "unknown"；其余回复可能被解析成某个标签，也可能被解析成 "unknown"，
# 取决于你的提示词所要求的格式。
REPLIES = {
    "plain_word": "urgent",
    "upper_case": "IGNORE",
    "mixed_case_sentence": "I would say this one is Normal.",
    "two_categories": "This is either urgent or normal, it is hard to say.",
    "all_three": "urgent? normal? ignore? I cannot decide.",
    "garbage": "%%% <<>> lorem ipsum 12345 {]",
    "empty": "",
    "whitespace": "  \n\n\t ",
    "refusal": "I'm sorry, I can't help with that.",
    "json_wrong_label": '{"label": "high", "why": "deadline today"}',
    "json_like": '{"category": "urgent", "reason": "deadline today"}',
    "long_multiline": "Let me think.\n\n" + "The sender wants something. " * 80 + "\n\nFinal: normal",
}
NO_LABEL = {"garbage", "empty", "whitespace", "refusal", "json_wrong_label"}


def check_contract(result, reply: str) -> None:
    shown = f"脚本模型回复了 {reply[:80]!r}；run_priority 返回了 {result!r}。"
    assert isinstance(result, dict), f"run_priority 应返回一个 dict。{shown}"
    assert "category" in result and "reason" in result, (
        f"结果必须包含键 'category' 和 'reason'。{shown}"
    )
    assert result["category"] in CATEGORIES, (
        f"无论模型怎么回复，'category' 都必须是 {CATEGORIES} 之一（小写）。{shown}"
    )
    assert isinstance(result["reason"], str) and result["reason"].strip(), (
        f"无论模型怎么回复，'reason' 都必须是非空字符串。{shown}"
    )


@pytest.mark.parametrize("name", list(REPLIES))
@pytest.mark.parametrize("email", EMAILS, ids=["with_subject", "blank_subject"])
def test_contract_holds_for_any_reply(name, email):
    """对于不遵循任何特定格式的回复，run_priority 也会返回有效结果，且不
    抛出异常。"""
    reply = REPLIES[name]
    lm = ScriptedLM([reply], repeat_last=True)
    result = adapters.run_priority(email, lm)
    check_contract(result, reply)
    assert len(lm.calls) >= 1, "run_priority 至少应调用一次模型，但它没有发出任何调用。"
    if name in NO_LABEL:
        assert result["category"] == "unknown", (
            f"回复 {reply[:60]!r} 中没有给出任何标签，因此 category 必须是 'unknown'，"
            f"而不是猜测；实际得到 {result['category']!r}。"
        )


def test_email_is_not_modified():
    email = dict(EMAILS[0], to=list(EMAILS[0]["to"]))
    before = dict(email, to=list(email["to"]))
    adapters.run_priority(email, ScriptedLM(["normal"], repeat_last=True))
    assert email == before, "run_priority 不应修改传入的 email 字典。"


# ------------------------------------------------------------------ 实测 ---


@pytest.mark.live
def test_live_accuracy(live_lm):
    """与 tests/fixtures/priority_gold.json 中 gold 标签的一致程度。"""
    gold = eval_slice(load_fixture("priority_gold.json"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda item: adapters.run_priority(item["email"], live_lm), gold))

    wrong = []
    unknown = []
    for item, result in zip(gold, results):
        check_contract(result, "（实测模型）")
        if result["category"] == "unknown":
            unknown.append(item["email"]["id"])
        if result["category"] != item["category"]:
            wrong.append(
                f"  {item['email']['id']} gold={item['category']} yours={result['category']} "
                f"subject={item['email']['subject'][:50]!r}"
            )
    correct = len(gold) - len(wrong)
    print(f"priority 准确率：{correct} / {len(gold)}（通过时加 -s 参数可看到此输出）")
    if wrong:
        print("不一致的条目：\n" + "\n".join(wrong))
    assert not unknown, (
        f"run_priority 对 {len(gold)} 封邮件中的 {len(unknown)} 封返回了 'unknown'：{unknown}。"
        "使用真实模型时，每个回复都应给出标签；请检查你的提示词和解析逻辑。"
    )
    assert correct / len(gold) >= PRIORITY_MIN_ACCURACY, (
        f"{correct} / {len(gold)} 封邮件与金标准标签一致"
        f"（{correct / len(gold):.0%}）；至少需要 {PRIORITY_MIN_ACCURACY:.0%}。"
        "不一致的条目：\n" + "\n".join(wrong)
    )
