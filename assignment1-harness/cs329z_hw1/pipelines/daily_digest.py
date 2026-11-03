from cs329z_hw1.llm import LM
from .priority import PriorityClassifier
from .priority import PriorityResult
from cs329z_hw1.data import load_emails,emails_on
from cs329z_hw1.types import Email, LMCallable
import re
_PREFIX_RE = re.compile(r"^\s*(?:(?:re|fw|fwd|aw)\s*[:：]\s*)+", re.IGNORECASE)

# cd .\assignment1-harness\cs329z_hw1\
# uv run pytest tests/test_daily_digest.py -m live -s

def run_daily_digest(emails:list[Email],lm:LMCallable)->str:
    clf = PriorityClassifier(lm)

    # 1.分类
    aggregate : list[PriorityResult] = []
    for email in emails:
        result = clf.run_priority(email)
        if result.label == "ignore": continue
        if result.label == "unknown": result.label = normal
        aggregate.append((result,email))

    # 2.排序
    rank = {"urgent": 0, "normal": 1}
    aggregate.sort(key=lambda pair: rank[pair[0].label])

    # 3.每个线程保留一项
    seen,kept = set(),[]
    for result,email in aggregate:
        subj = email.get("subject") or ""
        tid = _PREFIX_RE.sub("", subj).strip().lower() or email.get("id") or ""
        if tid in seen: continue
        seen.add(tid)
        kept.append((result,email))

    # 4.组织提示词调用
    lines = []
    for result,email in kept:
        lines.append(
            f"[{result.label.upper()}]"
            f"from={email.get('from','(unknown)')}"
            f"subject={email.get('subject','(no suybject)')}"
            f"snippet={(email.get('body') or '')[:200]}"
        )
    digest_input = "\n".join(lines) if lines else "(今天没有需要处理的邮件)"
    prompt = f"""你是助理，为忙碌的员工写一份早间邮件摘要。
    要求：
    - 总词数不超过 300 词（按空格分词计）。
    - 先写 urgent 项，再写 normal 项。
    - 每个 urgent 项必须点名其公司、项目或站点名称（从 subject/snippet 中取），不能只写"有一封紧急邮件"。
    - 不要提及任何被忽略的邮件。
    - 直接输出摘要正文，不要加多余前言。
    邮件清单：
    {digest_input}
    """
    messages = [
        {"role": "system", "content": "你是邮件摘要助手。"},
        {"role": "user", "content": prompt},
    ]
    return lm(messages)[:300]

def main():
    lm = LM()
    print(run_daily_digest(load_emails()[:3],lm))

if __name__ == "__main__":
    main()

# 上次运行结果：uv run pytest tests/test_daily_digest.py -m live -s
# FAILED tests/test_daily_digest.py::test_live_length - openai.APIStatusError: Error code: 402 - {'error': {'message': '...
# FAILED tests/test_daily_digest.py::test_live_mentions_every_urgent_item - openai.APIStatusError: Error code: 402 - {'error': {'message': '...
# FAILED tests/test_daily_digest.py::test_live_mentions_nothing_from_ignore_pile - openai.APIStatusError: Error code: 402 - {'error': {'message': '...
# 3 failed, 8 deselected in 71.83s (0:01:11)