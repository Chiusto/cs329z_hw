from cs329z_hw1.llm import LM
from cs329z_hw1.tokenizer import tokenize
from collections import Counter
from typing import Any
import math

class BM25Index:
    """不透明索引对象，只含统计量和倒排表"""
    __slots__ = ("N","avgdl","doc_len","postings","idf","k1","b")

    def __init__(self):
        self.N = 0
        self.avgdl = 0.0     # average document length（平均文档长度）
        self.doc_len = {}    # 每篇文档的 token 数,{doc_id: int}
        self.postings = {}   # term -> {doc_id: tf} 倒排索引的主体
        self.idf = {}        # term -> idf（建索引时一次算好）, Inverse Document Frequency（逆文档频率）
        self.k1 = 1.5
        self.b = 0.75

def bm25_build(docs):
    idx = BM25Index()
    idx.N = len(docs)
    total_len = 0
    postings = idx.postings
    doc_len = {}

    for doc_id,doc in enumerate(docs):
        tokens = tokenize(doc)
        dl = len(tokens)
        doc_len[doc_id] = dl
        total_len += dl
        # tf 是 term frequency（词频）
        # Counter(tokens) 接收一个可迭代对象，统计每个元素出现的次数，返回一个类似字典的结构。
        for term,tf in Counter(tokens).items():
            # postings 和 bucket 是同一套倒排结构的两层
            # postings：外层字典，term -> {doc_id: tf}，整个语料的倒排索引
            # bucket：postings[term] 取出来的那个内层字典，doc_id -> tf，只装包含该词项的文档。
            bucket = postings.get(term) 
            # 这里要检查内层字典是否创建，然后赋值；这里有doc_id，所以不能直接覆盖
            if bucket is None:
                postings[term] = {doc_id: tf}
            else:
                bucket[doc_id] = tf
    idx.avgdl = total_len / idx.N if idx.N else 0.0
    idx.doc_len = doc_len

    N = idx.N
    for term,bucket in postings.items():
        df = len(bucket)
        idx.idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)
    return idx

def bm25_search(index: Any, query: str, k: int) -> list[tuple[int, float]]:
    """ 
    思路：首先理解BM25得分函数:对query先tokenize，然后对每个token的得分进行计算
    1.f(t,d)如何计算？返回的是需要doc_id的元组，为什么没有传入docs？
    这里已经对doc中token的frequency整理过，放在bm25中了，因此直接去postings中直接取

    2.这里求|d|，但是已经实现的doc_len只有值，但是没有键啊。
    修正前面doc_len的类型，并且进行实现。

    3.怎么理解BM25得分公式 和 最终返回前k个文档的关系？
    对于查询q和文档d的得分，是需要进行最终求和的。最终需要的得分，是按照doc_id排序的，
    所以每次双循环，写入指定q_token、doc_id的得分，最终求和进行计算。
    
    4.以谁为外循环？
    以查询中token为外循环，内部要按token去按照doc_id去取词频。
    反之不太可能，因为无法分辨哪些token的词频需要使用。
    """
    q = tokenize(query)
    scores : dict[int,float] = {}
    # token去重：dict.fromkeys方法使用元素构造键，可以用来去重；遍历dict默认遍历键
    for token in dict.fromkeys(q):
        # 避免查询里的词不在索引中
        idf = index.idf.get(token)
        if idf is None: continue
        k1 = index.k1
        b = index.b
        tf_group = index.postings[token] # 值为{doc_id: tf}
        for doc_id,tf in tf_group.items():
            d = index.doc_len[doc_id]
            score = idf * (tf * (k1+1) ) / (tf + k1*(1-b+b*(d/index.avgdl)))
            # 键可能不存在
            scores[doc_id] = scores.get(doc_id, 0.0) + score
    
    # 对得分进行排序，tok在排序完后就是list of tuple
    top_k = sorted(scores.items(),key=lambda x:x[1],reverse=True)[:k]
    return top_k

        


