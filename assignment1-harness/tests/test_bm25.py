"""问题（bm25）的测试。全部为确定性测试：该问题不使用 LLM。

第一组在一个小到可以手工打分的五文档语料上检查精确分数。
第二组在完整的电子邮件归档上运行，检查
排名质量和速度。
"""

from __future__ import annotations

import math
import time

import pytest

from cs329z_hw1 import adapters
from tests.helpers import load_fixture

# 完整归档的各项限制。时间限制约为参考实现
# 在 2024 款 MacBook 上测得的数值的四倍（构建索引 3.0 秒，
# 每次查询 4.6 毫秒）。参考实现的 recall@10 为 1.000。
BUILD_SECONDS = 15.0
QUERY_SECONDS = 0.020
MIN_RECALL_AT_10 = 0.90

# 针对 test_search_reads_only_matching_documents 所用合成语料
# 上单次稀有词查询的预算。
RARE_QUERY_SECONDS = 0.002

# ---------------------------------------------------------------- 玩具（toy） ------

TOY = [
    "apple banana apple",  # 0，长度 3
    "banana cherry",  # 1，长度 2
    "cherry cherry cherry date",  # 2，长度 4
    "Banana, CHERRY!",  # 3，长度 2（与文档 1 的 token 相同）
    "date egg fig grape",  # 4，长度 4
]
# N = 5 篇文档，共 15 个 token，因此 avgdl = 3。
# 文档频率：apple 1，banana 3，cherry 3，date 2，egg 1。
K1, B, N, AVGDL = 1.5, 0.75, 5, 3.0


def idf(n: int) -> float:
    return math.log((N - n + 0.5) / (n + 0.5) + 1)


def term_score(n: int, tf: int, length: int) -> float:
    """单个词的 BM25 贡献：n = 包含该词的文档数，
    tf = 该词在本文档中的出现次数，length = 本文档中的 token 数。"""
    return idf(n) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / AVGDL))


# 相同数值的手工计算，保留 6 位小数：
#   idf(1) = ln(4.5/1.5 + 1) = ln 4      = 1.386294
#   idf(2) = ln(3.5/2.5 + 1) = ln 2.4    = 0.875469
#   idf(3) = ln(2.5/3.5 + 1) = ln (12/7) = 0.538997
#   对于长度 2、3、4，K1 * (1 - B + B * length / 3) 分别为 1.125、1.5、1.875。
APPLE_DOC0 = term_score(1, 2, 3)  # 1.386294 * 5.0 / 3.5     = 1.980420
BANANA_DOC0 = term_score(3, 1, 3)  # 0.538997 * 2.5 / 2.5     = 0.538997
BANANA_DOC1 = term_score(3, 1, 2)  # 0.538997 * 2.5 / 2.125   = 0.634114
CHERRY_DOC1 = term_score(3, 1, 2)  # 与 BANANA_DOC1 相同      = 0.634114
CHERRY_DOC2 = term_score(3, 3, 4)  # 0.538997 * 7.5 / 4.875   = 0.829226
DATE_DOC2 = term_score(2, 1, 4)  # 0.875469 * 2.5 / 2.875   = 0.761277
DATE_DOC4 = DATE_DOC2  # tf 和长度相同


# 用断言防止本文件中的期望值出现笔误。
for _computed, _by_hand in [
    (APPLE_DOC0, 1.980420),
    (BANANA_DOC0, 0.538997),
    (BANANA_DOC1, 0.634114),
    (CHERRY_DOC2, 0.829226),
    (DATE_DOC2, 0.761277),
]:
    assert abs(_computed - _by_hand) < 1e-6, (_computed, _by_hand)


def toy_search(query: str, k: int) -> list[tuple[int, float]]:
    index = adapters.run_bm25_build(TOY)
    return [(doc_id, score) for doc_id, score in adapters.run_bm25_search(index, query, k)]


def assert_results(query: str, k: int, expected: list[tuple[int, float]]) -> None:
    got = toy_search(query, k)
    shown = f"search({query!r}, k={k})\n  expected {expected}\n  got      {got}"
    assert [d for d, _ in got] == [d for d, _ in expected], f"Wrong documents or order. {shown}"
    for (doc_id, score), (_, want) in zip(got, expected):
        assert score == pytest.approx(want, abs=1e-6), f"Wrong score for document {doc_id}. {shown}"


def test_toy_single_term():
    assert_results("apple", 10, [(0, APPLE_DOC0)])


def test_toy_length_normalization_and_tie_break():
    """文档 1 和文档 3 的 token 相同，因此分数相同；id 较小的
    排在前面。文档 0 更长，因此其中唯一的 “banana” 分数更低。"""
    assert_results("banana", 10, [(1, BANANA_DOC1), (3, BANANA_DOC1), (0, BANANA_DOC0)])


def test_toy_two_terms_sum():
    assert_results(
        "cherry date",
        10,
        [(2, CHERRY_DOC2 + DATE_DOC2), (4, DATE_DOC4), (1, CHERRY_DOC1), (3, CHERRY_DOC1)],
    )


def test_toy_query_is_tokenized_like_documents():
    assert_results("BANANA... apple?", 1, [(0, APPLE_DOC0 + BANANA_DOC0)])


def test_toy_top_k_truncates():
    assert_results("cherry date", 2, [(2, CHERRY_DOC2 + DATE_DOC2), (4, DATE_DOC4)])


def test_toy_tie_at_the_cutoff():
    """k=1 在两个并列文档之间截断；保留的是 id 较小的那个。"""
    assert_results("banana", 1, [(1, BANANA_DOC1)])


def test_toy_k_larger_than_matches():
    """无论 k 多大，只返回包含查询词的文档。"""
    got = toy_search("date", 100)
    assert [d for d, _ in got] == [2, 4], (
        f"search('date', k=100) should return only documents 2 and 4 (the ones "
        f"containing 'date'), got {got}"
    )


def test_toy_unknown_term():
    got = toy_search("zucchini", 5)
    assert got == [], f"A query whose only term is in no document should return [], got {got}"


def test_toy_unknown_term_is_ignored_next_to_known_term():
    assert_results("zucchini apple", 5, [(0, APPLE_DOC0)])


def test_toy_repeated_query_term_counts_once():
    assert_results("apple apple APPLE", 5, [(0, APPLE_DOC0)])


def test_toy_empty_query():
    for query in ("", "   ", "?!"):
        got = toy_search(query, 5)
        assert got == [], f"search({query!r}, k=5) has no terms and should return [], got {got}"


def test_toy_result_types():
    got = adapters.run_bm25_search(adapters.run_bm25_build(TOY), "cherry", 3)
    assert isinstance(got, list), f"search should return a list, got {type(got).__name__}"
    for pair in got:
        doc_id, score = pair
        assert isinstance(doc_id, int) and isinstance(score, float), (
            f"each result should be (int doc_id, float score), got {pair!r}"
        )


def test_empty_documents_are_indexed():
    """空白文档仍会计入 N，并保留其在列表中的位置。"""
    index = adapters.run_bm25_build(["", "apple", "   ", "apple apple"])
    got = [d for d, _ in adapters.run_bm25_search(index, "apple", 10)]
    assert sorted(got) == [1, 3], (
        f"In ['', 'apple', '   ', 'apple apple'] the documents containing 'apple' are "
        f"1 and 3, got {got}"
    )


def test_search_reads_only_matching_documents():
    """200,000 篇文档，其中 3 篇包含查询词。只读取
    该词倒排列表的搜索只需微秒级时间。遍历每篇文档的
    搜索则需要数十毫秒。"""
    docs = ["common filler"] * 200_000
    rare = [7, 100_000, 199_999]
    for i in rare:
        docs[i] = "common quokka"
    index = adapters.run_bm25_build(docs)
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        got = adapters.run_bm25_search(index, "quokka", 10)
        best = min(best, time.perf_counter() - start)
    assert [d for d, _ in got] == rare, f"expected documents {rare}, got {got}"
    assert best < RARE_QUERY_SECONDS, (
        f"A query for a term found in 3 of 200,000 documents took {best * 1000:.2f} ms "
        f"(best of 5); the limit is {RARE_QUERY_SECONDS * 1000:.0f} ms. search() should "
        "read only the postings of the query's terms, not loop over all documents."
    )


# ------------------------------------------------------------- 归档（archive） -----

_archive_index: dict = {}


def archive_index(archive):
    """在整个归档上构建一次索引，每次测试运行只构建一次；并记住耗时。"""
    if not _archive_index:
        from cs329z_hw1.data import email_text

        docs = [email_text(email) for email in archive]
        start = time.perf_counter()
        index = adapters.run_bm25_build(docs)
        _archive_index.update(index=index, seconds=time.perf_counter() - start)
    return _archive_index["index"]


def test_archive_build_time(archive):
    archive_index(archive)
    seconds = _archive_index["seconds"]
    print(f"index build: {seconds:.1f} s for {len(archive)} emails")
    assert seconds < BUILD_SECONDS, (
        f"Building the index over {len(archive)} emails took {seconds:.1f} s; "
        f"the limit is {BUILD_SECONDS:.0f} s."
    )


def test_archive_recall_at_10(archive):
    index = archive_index(archive)
    queries = load_fixture("bm25_queries.json")
    recalls, misses = [], []
    for item in queries:
        top = [archive[doc_id]["id"] for doc_id, _ in adapters.run_bm25_search(index, item["query"], 10)]
        found = [email_id for email_id in item["relevant"] if email_id in top]
        recalls.append(len(found) / len(item["relevant"]))
        if len(found) < len(item["relevant"]):
            misses.append(f"  {item['query']!r}: found {len(found)} of {len(item['relevant'])} relevant")
    recall = sum(recalls) / len(recalls)
    print(f"recall@10: {recall:.3f} over {len(queries)} queries")
    assert recall >= MIN_RECALL_AT_10, (
        f"Mean recall@10 is {recall:.3f} over {len(queries)} queries; at least "
        f"{MIN_RECALL_AT_10:.2f} is required. Queries with a relevant email outside "
        "the top 10:\n" + "\n".join(misses)
    )


def test_archive_results_are_sorted(archive):
    index = archive_index(archive)
    for item in load_fixture("bm25_queries.json"):
        got = [(d, s) for d, s in adapters.run_bm25_search(index, item["query"], 50)]
        assert got == sorted(got, key=lambda pair: (-pair[1], pair[0])), (
            f"Results for {item['query']!r} are not sorted by score descending, "
            "then doc id ascending."
        )
        assert len({d for d, _ in got}) == len(got), (
            f"Results for {item['query']!r} contain the same document more than once."
        )


def test_archive_query_time(archive):
    index = archive_index(archive)
    queries = [item["query"] for item in load_fixture("bm25_queries.json")]
    start = time.perf_counter()
    for query in queries:
        adapters.run_bm25_search(index, query, 10)
    mean = (time.perf_counter() - start) / len(queries)
    print(f"mean query time: {mean * 1000:.1f} ms over {len(queries)} queries")
    assert mean < QUERY_SECONDS, (
        f"Mean query time is {mean * 1000:.1f} ms over {len(queries)} queries; "
        f"the limit is {QUERY_SECONDS * 1000:.0f} ms."
    )
