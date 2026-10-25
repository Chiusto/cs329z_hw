"""用于题目（daily_digest）的测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1 import adapters
from tests.conftest import eval_slice
from tests.helpers import contains, contains_any, load_fixture

MAX_WORDS = 300  # 实测测试会检查模型所写内容的长度


def make_email(n: int, subject: str, body: str, thread: int | None = None, reply_to=None) -> dict:
    return {
        "id": f"em-9{n:04d}",
        "thread_id": f"th-9{(thread or n):04d}",
        "reply_to": reply_to,
        "from": f"person{n}@cardinal.example",
        "to": ["sam.lee@cardinal.example"],
        "date": f"2001-05-14T{8 + n:02d}:00:00Z",
        "subject": subject,
        "body": body,
    }


DAY = [
    make_email(1, "Outage at the Topock compressor", "Sam, call me before 9. We need a decision."),
    make_email(2, "", "Here is our forecast\n\n "),
    make_email(3, "RE: Outage at the Topock compressor", "Any update?", thread=1, reply_to="em-90001"),
    make_email(4, "50% off toner this week only", "Click here for deals."),
    make_email(5, "", ""),
    make_email(6, "Lunch Thursday?", "Are you free?"),
]

LONG_REPLY = " ".join(f"word{i}" for i in range(500))

REPLIES = {
    "500_words": LONG_REPLY,
    "500_words_on_many_lines": LONG_REPLY.replace(" ", "\n"),
    "one_word": "urgent",
    "empty": "",
    "garbage": "%%% <<>> {]",
}


def check_digest(digest, context: str) -> None:
    assert isinstance(digest, str), (
        f"run_daily_digest should return a string, got {type(digest).__name__}. {context}"
    )


@pytest.mark.parametrize("name", list(REPLIES))
def test_returns_a_string_for_any_reply(name):
    """脚本模型对每次调用都给出相同的回复，包括一条 500 词的回复和一条空回复。
    无论长度如何，摘要（digest）都是字符串：长度限制针对真实模型所写的内容
    （实测（live）测试），并且靠提示词来满足，而不是靠截断文本。"""
    lm = ScriptedLM([REPLIES[name]], repeat_last=True)
    digest = adapters.run_daily_digest(DAY, lm)
    check_digest(digest, f"Every model call was answered with the {name!r} scripted reply.")


def test_empty_day():
    lm = ScriptedLM([LONG_REPLY], repeat_last=True)
    digest = adapters.run_daily_digest([], lm)
    check_digest(digest, "The input was an empty list of emails.")


def test_blank_subjects_and_bodies():
    blank = [make_email(n, "", "" if n % 2 else "   \n") for n in range(1, 5)]
    lm = ScriptedLM(["normal"], repeat_last=True)
    digest = adapters.run_daily_digest(blank, lm)
    check_digest(digest, "Every email had a blank subject and a blank body.")


def test_emails_are_not_modified():
    day = [dict(email, to=list(email["to"])) for email in DAY]
    before = [dict(email, to=list(email["to"])) for email in day]
    adapters.run_daily_digest(day, ScriptedLM(["normal"], repeat_last=True))
    assert day == before, "run_daily_digest should not change the emails it is given."


# ------------------------------------------------------------------ 实测 ---

_digests: dict = {}


def live_digests(archive, lm) -> list[tuple[dict, str]]:
    """tests/fixtures/digest_days.json 中每一天对应的（gold 当天数据，你的摘要）。
    只计算一次，由三个实测（live）测试共享。"""
    if "days" not in _digests:
        days = eval_slice(load_fixture("digest_days.json"))
        by_id = {email["id"]: email for email in archive}

        def run(day):
            return adapters.run_daily_digest([by_id[i] for i in day["email_ids"]], lm)

        with ThreadPoolExecutor(max_workers=5) as pool:
            _digests["days"] = list(zip(days, pool.map(run, days)))
    return _digests["days"]


def report(what: str, problems: list[str], n: int) -> None:
    print(f"digest {what}: {n - len({p.split(':')[0] for p in problems})} of {n} days pass")
    if problems:
        print("problems:\n" + "\n".join(problems))
    assert not problems, f"Digest {what} check failed:\n" + "\n".join(problems)


@pytest.mark.live
def test_live_length(archive, live_lm):
    """每个摘要都非空，且按模型写出的原样计算，最多 MAX_WORDS 个词。"""
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        check_digest(digest, f"Day {day['date']}.")
        words = len(digest.split())
        if not digest.strip():
            problems.append(f"{day['date']}: the digest is empty")
        elif words > MAX_WORDS:
            problems.append(f"{day['date']}: {words} words; the limit is {MAX_WORDS} (len(digest.split()))")
    report("length", problems, len(days))


@pytest.mark.live
def test_live_mentions_every_urgent_item(archive, live_lm):
    """每封 gold 紧急邮件都会列出若干组别名。摘要必须包含每一组中的至少
    一个别名。"""
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        for item in day["urgent"]:
            for group in item["must_mention"]:
                if not contains_any(digest, group):
                    problems.append(
                        f"{day['date']}: urgent email {item['id']} is not covered; expected "
                        f"one of {group} in the digest.\n    digest: {digest!r}"
                    )
    report("must-mention", problems, len(days))


@pytest.mark.live
def test_live_mentions_nothing_from_ignore_pile(archive, live_lm):
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        for item in day["ignore"]:
            for term in item["must_not_mention"]:
                if contains(digest, term):
                    problems.append(
                        f"{day['date']}: the digest contains {term!r}, which comes from "
                        f"ignore email {item['id']}.\n    digest: {digest!r}"
                    )
    report("must-not-mention", problems, len(days))
