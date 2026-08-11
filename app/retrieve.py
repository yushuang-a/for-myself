"""轻量 TF-IDF 检索（仅标准库）。

分词策略：ASCII 按单词，中文按字符二元组——无需 jieba 即可适配中文。

已知局限：
- 单字 CJK 查询无法生成二元组（返回空），即查询至少需要两个中文字符才有召回。
- CJK 正则范围 (一-鿿) 仅覆盖基本汉字块，不包含扩展区与部首补充区。
  这是故意为之的折中——在不引入 jieba 等分词库的前提下兼顾中英文检索。
"""
import math
import re
from collections import Counter

_CJK = re.compile(r"[一-鿿]")
_WORD = re.compile(r"[A-Za-z0-9_]+")


def _tokens(text: str) -> list[str]:
    text = text.lower()
    tokens = list(_WORD.findall(text))
    cjk = _CJK.findall(text)
    for i in range(len(cjk) - 1):
        tokens.append(cjk[i] + cjk[i + 1])
    return tokens


def _vectorize(tokens: list[str], vocab: set, idf: dict) -> dict:
    tf = Counter(tokens)
    return {tok: count * idf.get(tok, 1.0) for tok, count in tf.items() if tok in vocab}


def _cosine(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0.0) for k in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def build_index(chunks: list[dict]) -> dict:
    """构建 TF-IDF 索引。chunks: [{source, text}, ...]"""
    docs = [c["text"] for c in chunks]
    vocab = set()
    for text in docs:
        vocab.update(_tokens(text))
    df = Counter()
    for text in docs:
        df.update(set(_tokens(text)))
    n = len(docs)
    idf = {tok: math.log((1 + n) / (1 + count)) + 1 for tok, count in df.items()}
    vectors = [_vectorize(_tokens(text), vocab, idf) for text in docs]
    return {"chunks": chunks, "vectors": vectors, "vocab": vocab, "idf": idf}


def retrieve(index: dict, query: str, top_k: int = 5) -> list[dict]:
    """按相关度返回 Top-k 分块，每块带 score 键；无匹配返回空列表。"""
    qvec = _vectorize(_tokens(query), set(index["vocab"]), index["idf"])
    scored = []
    for chunk, vec in zip(index["chunks"], index["vectors"]):
        score = _cosine(qvec, vec)
        if score > 0:
            scored.append({**chunk, "score": score})
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]
