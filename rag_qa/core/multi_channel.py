"""置信度驱动的检索通道编排；是否启用由 RAG 配置控制。"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from base.config import config
from base.logger import logger
from rag_qa.core.postprocess import merge_and_rerank


class MultiChannelRetriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    @staticmethod
    def select_channels(category, confidence, source_filter, source="bert"):
        """返回通道及原因。定向检索只使用调用方明确传入的 source_filter。"""
        if category != "专业咨询":
            return ["global"], "general_knowledge"
        if source not in ("bert", "reviewed_override", "intent_tree"):
            return ["global"], "classifier_fallback"
        if source_filter is None or not str(source_filter).strip():
            return ["global"], "directed_filter_missing"
        if confidence >= config.ROUTING_DIRECTED_THRESHOLD:
            return ["directed"], "high_confidence"
        if confidence >= config.ROUTING_PARALLEL_THRESHOLD:
            return ["global", "directed"], "medium_confidence_fallback"
        return ["global"], "low_confidence_global"

    def _search(self, channel, query, source_filter, effective_year=None):
        started = time.perf_counter()
        params = {"k": config.MULTI_CHANNEL_TOP_K, "use_reranker": False,
                  "top_n": config.MULTI_CHANNEL_TOP_K}
        if channel == "directed" and source_filter:
            docs = self.vector_store.search_directed(
                query, source_filter, effective_year=effective_year, **params
            )
        else:
            docs = self.vector_store.search_global(query, **params)
        for document in docs:
            document.metadata = {
                **(document.metadata or {}),
                "retrieval_query": query,
            }
        return channel, docs, (time.perf_counter() - started) * 1000

    def retrieve(self, query, category, confidence, source_filter=None, source="bert",
                 effective_year=None, trace=None):
        queries = query if isinstance(query, (list, tuple)) else [query]
        queries = [item.strip() for item in queries if isinstance(item, str) and item.strip()]
        if not queries:
            return []
        channels, reason = self.select_channels(
            category, confidence, source_filter, source
        )
        started = time.perf_counter()
        results = []
        errors = []
        tasks = [(channel, item) for item in queries for channel in channels]
        if len(tasks) == 1:
            channel, item = tasks[0]
            try:
                results.append(self._search(channel, item, source_filter, effective_year))
            except Exception as exc:
                logger.exception("检索通道失败: %s", exc)
                errors.append(str(exc))
        else:
            # generate_answer 是同步迭代器；线程池让两个同步 Milvus 请求并行，
            # 避免在 FastAPI 已有事件循环内再嵌套 asyncio.run。
            with ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as executor:
                futures = [
                    executor.submit(self._search, channel, item, source_filter, effective_year)
                    for channel, item in tasks
                ]
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        logger.exception("检索通道失败: %s", exc)
                        errors.append(str(exc))

        nonempty = [(name, docs) for name, docs, _ in results if docs]
        pre_rerank_top1 = max(
            (float((doc.metadata or {}).get("search_score") or 0.0)
             for _, docs in nonempty for doc in docs),
            default=None,
        )
        if not nonempty and channels == ["directed"]:
            logger.warning("定向通道无结果，降级执行全局检索")
            try:
                results.extend(self._search("global", item, None) for item in queries)
                nonempty = [(name, docs) for name, docs, _ in results if docs]
                reason = "directed_empty_global_fallback"
            except Exception as exc:
                logger.exception("全局降级检索失败: %s", exc)

        documents = merge_and_rerank(
            nonempty,
            query=queries[0],
            reranker=self.vector_store.reranker,
            top_n=config.CANDIDATE_M,
        )
        if trace is not None:
            trace["retrieval"] = {
                "mode": "multi_channel",
                "reason": reason,
                "channels": [
                    {"name": name, "latency_ms": round(elapsed_ms, 2), "hits": len(docs)}
                    for name, docs, elapsed_ms in results
                ],
                "errors": errors,
                "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "rerank_candidates": len(nonempty) and sum(len(docs) for _, docs in nonempty) or 0,
                "final_hits": len(documents),
                "search_top1_score": pre_rerank_top1,
                "rerank_top1_score": (
                    documents[0].metadata.get("rerank_score") if documents else None
                ),
            }
        return documents

    def retrieve_explicit_queries(self, queries, source_filter=None, effective_year=None, trace=None):
        """对改写拆出的查询执行同一检索范围，再统一归一化和重排。"""
        queries = [item.strip() for item in queries if isinstance(item, str) and item.strip()]
        if not queries:
            return []
        channel = "directed" if source_filter else "global"
        started = time.perf_counter()
        tasks = [(channel, query) for query in queries]
        results = []
        errors = []
        if len(tasks) == 1:
            try:
                results.append(self._search(channel, queries[0], source_filter, effective_year))
            except Exception as exc:
                errors.append(str(exc))
                logger.exception("子问题检索失败: %s", exc)
        else:
            with ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as executor:
                futures = [
                    executor.submit(self._search, name, query, source_filter, effective_year)
                    for name, query in tasks
                ]
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        errors.append(str(exc))
                        logger.exception("子问题检索失败: %s", exc)
        nonempty = [(name, docs) for name, docs, _ in results if docs]
        pre_rerank_top1 = max(
            (float((doc.metadata or {}).get("search_score") or 0.0)
             for _, docs in nonempty for doc in docs),
            default=None,
        )
        documents = merge_and_rerank(
            nonempty,
            query=queries[0],
            reranker=self.vector_store.reranker,
            top_n=config.CANDIDATE_M,
        )
        if trace is not None:
            trace["retrieval"] = {
                "mode": "rewritten_queries",
                "channels": [
                    {"name": name, "latency_ms": round(ms, 2), "hits": len(docs)}
                    for name, docs, ms in results
                ],
                "errors": errors,
                "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "rerank_candidates": sum(len(docs) for _, docs in nonempty),
                "final_hits": len(documents),
                "search_top1_score": pre_rerank_top1,
                "rerank_top1_score": documents[0].metadata.get("rerank_score") if documents else None,
            }
        return documents
