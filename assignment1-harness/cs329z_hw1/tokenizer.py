"""课程提供的 BM25 分词器（tokenizer）。

这是 BM25 测试所假定的分词器。请对文档和查询都使用它，
这样你的分数才能与期望分数一致。
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """将 ``text`` 转为小写，并按顺序返回其中由 a-z 和 0-9 这些字符
    组成的最大连续片段。其他任何字符都作为标记的分隔符。

        tokenize("Re: Q3 gas-price forecast") == ["re", "q3", "gas", "price", "forecast"]
    """
    return _TOKEN.findall(text.lower())
