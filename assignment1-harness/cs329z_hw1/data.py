"""课程提供的两个语料库的加载器。

* 邮件归档，``data/emails/emails.jsonl``：每行一个 JSON 对象，
  按日期排序。它由 ``uv run python data/download.py`` 下载。
* Cardinal Energy 文档，``data/docs/*.md``，随仓库
  一同提供。
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from cs329z_hw1.types import Email

REPO_ROOT = Path(__file__).resolve().parent.parent
EMAILS_PATH = REPO_ROOT / "data" / "emails" / "emails.jsonl"
DOCS_DIR = REPO_ROOT / "data" / "docs"


@functools.lru_cache(maxsize=2)
def _read_emails(path: Path) -> tuple[list[Email], dict[str, list[Email]]]:
    """返回 平铺列表 和 按日期分组 两种视图"""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `uv run python data/download.py` to download the email archive."
        )
    emails: list[Email] = []
    by_date: dict[str, list[Email]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                email = json.loads(line)
                emails.append(email)
                by_date.setdefault(email["date"][:10], []).append(email)
    return emails, by_date

def load_emails() -> list[Email]:
    """归档中的每封邮件，按文件顺序（按日期排序）。
    该文件每个进程只读取一次，每次调用都返回同一个列表，因此
    不要修改这个列表或其中的邮件。
    """
    # 取[0]是因为返回的是个二元组
    return _read_emails(EMAILS_PATH)[0]


def emails_on(date: str) -> list[Email]:
    """某一个日历日发出的邮件，按归档顺序排列。

    ``date`` 是 "YYYY-MM-DD" 格式。一封邮件归属于其 ``date`` 字段
    前十个字符所给出的那一天，该字段是一个 UTC 时间戳。如果没有
    任何邮件，则返回空列表。
    """
    return list(_read_emails(EMAILS_PATH)[1].get(date, []))


def email_text(email: Email) -> str:
    """BM25 索引的邮件文本：主题、换行符、正文。"""
    return email["subject"] + "\n" + email["body"]


def load_docs() -> list[dict]:
    """Cardinal Energy 文档，按 ``doc_id`` 排序。

    每个文档是一个带三个键的字典。``doc_id`` 是不含 ``.md`` 的文件名。
    ``title`` 是以 "# " 开头的第一行的文本，如果没有这样的行，
    则为 ``doc_id``。``text`` 是整个文件。本作业中的行号是
    ``text.splitlines()`` 中从 1 开始的位置。
    """
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md"), key=lambda p: p.stem):
        text = path.read_text(encoding="utf-8")
        title = next(
            (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
            path.stem,
        )
        docs.append({"doc_id": path.stem, "title": title, "text": text})
    return docs
