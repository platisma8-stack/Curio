"""轻量级中英文文本分词、TF-IDF 向量化与余弦相似度工具（纯标准库实现）。"""

from __future__ import annotations

import math
import re
from collections import Counter

_EN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_ZH_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]+")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "about",
        "的",
        "了",
        "和",
        "与",
        "在",
        "是",
        "为",
        "以",
        "及",
        "一个",
        "通过",
        "以及",
        "如何",
        "成为",
        "展开",
    }
)


def tokenize_text(text: str) -> list[str]:
    """提取中英文混合文本特征：英文按词，中文按 2-gram / 3-gram。"""
    lowered = text.lower()
    tokens: list[str] = []

    for word in _EN_TOKEN_RE.findall(lowered):
        if len(word) >= 2 and word not in _STOPWORDS:
            tokens.append(word)

    for chunk in _ZH_CHUNK_RE.findall(lowered):
        length = len(chunk)
        if length == 1:
            if chunk not in _STOPWORDS:
                tokens.append(chunk)
            continue
        for n in (2, 3):
            if length < n:
                continue
            for i in range(length - n + 1):
                gram = chunk[i : i + n]
                if gram not in _STOPWORDS:
                    tokens.append(gram)

    return tokens


class TfidfVectorizer:
    """简洁的纯 Python TF-IDF 向量化器，支持稀疏字典向量表示。"""

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._doc_count: int = 0

    def fit(self, documents: list[dict[str, float]]) -> TfidfVectorizer:
        """根据文档的词项权重字典拟合 IDF。"""
        self._doc_count = len(documents)
        df: Counter[str] = Counter()
        for doc in documents:
            for term in doc:
                df[term] += 1

        # 平滑 IDF：log((N + 1) / (df + 1)) + 1
        self._idf = {
            term: math.log((self._doc_count + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }
        return self

    def transform_one(self, term_weights: dict[str, float]) -> dict[str, float]:
        """将单个文档的词项权重字典转为 L2 归一化的 TF-IDF 稀疏向量。"""
        if not term_weights:
            return {}
        default_idf = math.log(self._doc_count + 1) + 1.0
        vec: dict[str, float] = {}
        for term, raw_tf in term_weights.items():
            if raw_tf <= 0:
                continue
            tf = 1.0 + math.log(raw_tf)
            idf = self._idf.get(term, default_idf)
            vec[term] = tf * idf
        return normalize_vector(vec)


def normalize_vector(vec: dict[str, float]) -> dict[str, float]:
    """L2 归一化稀疏向量。"""
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """计算两个稀疏向量的余弦相似度。"""
    if not vec_a or not vec_b:
        return 0.0
    # 遍历较小的字典以提升效率
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a

    dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
