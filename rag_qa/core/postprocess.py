"""统一合并多通道检索结果的确定性后处理。"""
from __future__ import annotations

import hashlib
import math

from base.logger import logger
from base.config import config


def _document_key(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    # 父块上下文模式按父文档去重；缺少 ID 时以文本哈希兜底。
    stable_id = metadata.get("parent_id") or metadata.get("id")
    if stable_id:
        return str(stable_id)
    return hashlib.sha256(document.page_content.encode("utf-8")).hexdigest()


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if math.isclose(low, high):
        return [1.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def merge_and_rerank(channel_results, query: str, reranker, top_n: int):
    """通道内归一化 → 跨通道去重 → 统一 rerank → top-N。

    channel_results 是 [(channel_name, documents)]。Document metadata 可带
    search_score；缺分数的结果按通道内等分处理，最终排序仍由 reranker 决定。
    """
    by_channel = []
    for channel_name, documents in channel_results:
        raw_scores = []
        for document in documents:
            score = (getattr(document, "metadata", {}) or {}).get("search_score")
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 0.0
            if not math.isfinite(score):
                score = 0.0
            raw_scores.append(score)
        normalized = _normalize(raw_scores)
        channel_docs = []
        for document, raw_score, normalized_score in zip(documents, raw_scores, normalized):
            metadata = dict(getattr(document, "metadata", {}) or {})
            metadata.update({
                "search_channel": channel_name,
                "raw_search_score": raw_score,
                "normalized_search_score": normalized_score,
            })
            document.metadata = metadata
            channel_docs.append(document)
        logger.info(
            "检索通道=%s hits=%d raw_score_range=%s",
            channel_name,
            len(channel_docs),
            (min(raw_scores), max(raw_scores)) if raw_scores else None,
        )
        by_channel.append(channel_docs)

    candidates = [document for group in by_channel for document in group]

    def deduplicate(items):
        unique = {}
        for document in items:
            key = _document_key(document)
            current = unique.get(key)
            score = document.metadata.get("normalized_search_score", 0.0)
            if current is None or score > current.metadata.get("normalized_search_score", 0.0):
                unique[key] = document
        return list(unique.values())

    def normalize(items):
        grouped = {}
        for item in items:
            grouped.setdefault(item.metadata.get("search_channel", "global"), []).append(item)
        for group in grouped.values():
            scores = [item.metadata.get("raw_search_score", 0.0) for item in group]
            for item, value in zip(group, _normalize(scores)):
                item.metadata["normalized_search_score"] = value
        return items

    def rerank(items):
        if len(items) > 1 and reranker is not None:
            try:
                pairs = [[document.metadata.get("retrieval_query") or query,
                          document.page_content] for document in items]
                scores = reranker.predict(pairs)
                for score, document in zip(scores, items):
                    value = float(score)
                    document.metadata["rerank_score"] = value if math.isfinite(value) else None
                return [document for _, document in sorted(
                    zip(scores, items),
                    key=lambda item: float(item[0]) if math.isfinite(float(item[0])) else -float("inf"),
                    reverse=True,
                )]
            except Exception as exc:
                logger.warning("统一 rerank 失败，按归一化分数降级: %s", exc)
        return sorted(items,
                      key=lambda document: document.metadata.get("normalized_search_score", 0.0),
                      reverse=True)

    stages = {
        "deduplicate": deduplicate,
        "normalize": normalize,
        "rerank": rerank,
        "truncate": lambda items: items[:max(0, top_n)],
    }
    for stage in config.POSTPROCESS_ORDER:
        candidates = stages[stage](candidates)
    return candidates
