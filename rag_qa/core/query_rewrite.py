"""可选的检索查询改写器。

原始问题始终保留给生成阶段；改写只用于检索。出现模型异常、格式错误或空结果时，
本模块回退原问题，避免改写失败造成检索输入丢失。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from langchain.chat_models import init_chat_model

from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts


SYNONYMS_PATH = Path(__file__).with_name("query_synonyms.json")


@dataclass(frozen=True)
class RewriteResult:
    original_query: str
    rewritten_query: str
    sub_queries: tuple[str, ...]
    used_fallback: bool = False
    latency_ms: float = 0.0


class QueryRewriter:
    """规则标准化 + LLM 改写。实例可注入模型，便于离线评测和故障隔离。"""

    def __init__(self, llm=None, synonyms_path: Path | str = SYNONYMS_PATH):
        self.llm = llm or init_chat_model(
            model=config.LLM_MODEL,
            model_provider="openai",
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=0,
            timeout=config.QUERY_REWRITE_TIMEOUT_SECONDS,
        )
        self.synonyms = self._load_synonyms(Path(synonyms_path))

    @staticmethod
    def _load_synonyms(path: Path) -> dict[str, str]:
        try:
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("同义词配置必须是 JSON 对象")
            return {
                str(source): str(target)
                for source, target in payload.items()
                if source and target
            }
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("查询同义词表加载失败，跳过规则标准化: %s", exc)
            return {}

    def normalize_terms(self, query: str) -> str:
        """仅替换配置表中的明确术语，优先替换较长词条。"""
        normalized = query
        for source in sorted(self.synonyms, key=len, reverse=True):
            normalized = normalized.replace(source, self.synonyms[source])
        return normalized

    @staticmethod
    def _punctuation_fallback(query: str) -> tuple[str, ...]:
        parts = [part.strip(" \t\r\n，,。.") for part in re.split(r"[？?；;\n]+", query)]
        parts = [part for part in parts if part]
        return tuple(parts[:3]) if len(parts) > 1 else (query,)

    @staticmethod
    def _parse_response(content: str, fallback_query: str) -> tuple[str, tuple[str, ...]]:
        content = (content or "").strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
        payload = json.loads(content)
        rewritten = payload.get("rewrite")
        if not isinstance(rewritten, str) or not rewritten.strip():
            raise ValueError("改写结果缺少非空 rewrite 字段")
        raw_sub_queries = payload.get("sub_questions", [rewritten])
        if not isinstance(raw_sub_queries, list):
            raise ValueError("sub_questions 必须是数组")
        sub_queries = tuple(
            item.strip() for item in raw_sub_queries
            if isinstance(item, str) and item.strip()
        )
        if not sub_queries:
            sub_queries = (rewritten.strip(),)
        return rewritten.strip(), sub_queries

    def rewrite(self, query: str, history=None, summary: str = "") -> RewriteResult:
        started = time.perf_counter()
        original = (query or "").strip()
        if not original:
            return RewriteResult(original, original, (), latency_ms=0.0)

        normalized = self.normalize_terms(original)
        history_turns = "\n".join(
            f"Q: {item.get('question', '')}\nA: {item.get('answer', '')}"
            for item in (history or [])[-5:]
        )
        history_text = "\n".join(
            part for part in (
                f"较早对话摘要：{summary}" if summary else "",
                history_turns,
            ) if part
        )
        prompt = RAGPrompts.rewrite_prompt().format(
            question=normalized,
            history=history_text or "（无）",
        )
        try:
            response = self.llm.invoke(prompt)
            rewritten, sub_queries = self._parse_response(
                response.content, normalized
            )
            latency_ms = (time.perf_counter() - started) * 1000
            return RewriteResult(original, rewritten, sub_queries, latency_ms=latency_ms)
        except Exception as exc:
            logger.warning("查询改写失败，回退原问题: %s", exc)
            latency_ms = (time.perf_counter() - started) * 1000
            return RewriteResult(
                original, original, self._punctuation_fallback(original),
                used_fallback=True, latency_ms=latency_ms
            )
