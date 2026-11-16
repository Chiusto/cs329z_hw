from typing import Any

from dataclasses import dataclass

from cs329z_hw1.pipelines.bm25 import BM25Index, bm25_build, bm25_search
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens
from cs329z_hw1.types import DocWindow, SearchResult

"""
思路：
返回的index是自行设计的对象,这里的意思应该就是拿到文档,然后对Index进行构建
作业提示是BM25索引,加上read所需的任何东西
感觉更像是Index对象的init函数,后续迁移为类的方法。

其中doc的格式:(定义就在 data.load_docs() 的返回值里)
{
    "doc_id": " ",
    "title":  " ",
    "text":   " ",
}
"""

"""
Q:这里为什么Index和BM25Index区分开?
A:将检索器引擎和业务需要的索引分离，后期方便对引擎进行替换。
"""
import re
from cs329z_hw1.tokenizer import tokenize

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
SNIPPET_MAX_CHARS = 150 * CHARS_PER_TOKEN


# 使用了组合对象
@dataclass
class Index:
    docs: dict[str, dict]  # doc_id -> {"title", "text", "lines"},记录原文内容
    # 已有的 BM25 实现用的是整数编号,而文档真正的 id 是字符串文件名,需要一张"整数 → 字符串"的对照表
    doc_ids: list[str]  # BM25 的 int id -> 字符串 doc_id
    bm25: BM25Index


def build_doc_index(docs: list[dict]) -> Index:
    bm25 = bm25_build([d["text"] for d in docs])
    return Index(
        docs={
            d["doc_id"]: {
                "title": d["title"],
                "text": d["text"],
                "lines": d["text"].splitlines(),  # splitlines() 只按换行符切分
            }
            for d in docs
        },
        doc_ids=[d["doc_id"] for d in docs],
        bm25=bm25,
    )


def search_docs(index: Any, query: str, k: int = 5) -> list[SearchResult]:
    results = bm25_search(index.bm25, query, k)  # 返回list[tuple[int, float]]
    # SearchResult {doc_id、title、snippet}
    searchResult = []
    for int_id, _score in results:
        doc_id = index.doc_ids[int_id]
        doc = index.docs[doc_id]
        searchResult.append(
            {
                "doc_id": doc_id,
                "title": doc["title"],
                "snippet": make_snippet(doc["text"], query),
            }
        )
    return searchResult


def read_doc(index: Any, doc_id: str, start_line: int = 1) -> DocWindow:
    # DocWindow {doc_id,start_line,end_line,total_lines,text}
    # 首先需要按照doc_id去找到文档
    if doc_id not in index.docs:
        raise KeyError(doc_id)
    lines = index.docs[doc_id]["lines"]
    total_lines = len(lines)

    if not 1 <= start_line <= total_lines:
        raise ValueError(f"start_line out of range: {start_line}")

    start_idx = start_line - 1
    end_idx = start_idx

    while end_idx < total_lines:
        candidate = "\n".join(lines[start_idx : end_idx + 1])
        if count_tokens(candidate) > 1500 and end_idx > start_idx:
            break
        end_idx += 1

    return {
        "doc_id": doc_id,
        "start_line": start_line,
        "end_line": end_idx,
        "total_lines": total_lines,
        "text": "\n".join(lines[start_idx:end_idx]),
    }


def make_snippet(text: str, query: str) -> str:
    """
    在已经选中的文档里，围绕查询词截一小段原文作为摘要/证据。
    """
    wanted = set(tokenize(query))
    # 从左到右扫描文档里的每一个 token.
    # _TOKEN_RE 是 [a-z0-9]+，和 tokenize 的规则一致.
    for m in _TOKEN_RE.finditer(text):
        # 取出当前 token 原文并转小写，和查询词集合比较。不是查询词就跳过，继续找下一个。
        if m.group(0).lower() not in wanted:
            continue
        start = max(0, m.start() - SNIPPET_MAX_CHARS // 2)
        end = min(len(text), start + SNIPPET_MAX_CHARS)
        if end - start < SNIPPET_MAX_CHARS:
            start = max(0, end - SNIPPET_MAX_CHARS)
        return text[start:end].strip()
    return text[:SNIPPET_MAX_CHARS].strip()
