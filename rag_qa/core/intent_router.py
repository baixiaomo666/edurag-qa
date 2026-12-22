"""基于 JSON 意图树的轻量路由器；树叶映射到现有 Milvus source。"""
from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path

from langchain.chat_models import init_chat_model

from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAGPrompts


INTENT_TREE_PATH = Path(__file__).with_name("intent_tree.json")


class IntentRouter:
    def __init__(self, llm=None, tree_path: Path | str = INTENT_TREE_PATH, cache=None):
        self.llm = llm or init_chat_model(
            model=config.LLM_MODEL,
            model_provider="openai",
            api_key=config.LLM_API_KEY,
            base_url=config.LLM_BASE_URL,
            temperature=0,
            timeout=config.QUERY_REWRITE_TIMEOUT_SECONDS,
        )
        self.leaves = self._load_leaves(Path(tree_path))
        self.by_id = {leaf["id"]: leaf for leaf in self.leaves}
        self.cache = cache
        with Path(tree_path).open(encoding="utf-8") as handle:
            self.tree_version = str(json.load(handle).get("version", "1"))

    @staticmethod
    def _load_leaves(path: Path):
        with path.open(encoding="utf-8") as handle:
            tree = json.load(handle)
        leaves = []
        for domain in tree["domains"]:
            for category in domain["categories"]:
                for topic in category["topics"]:
                    leaves.append({
                        **topic,
                        "domain_id": domain["id"],
                        "domain": domain["name"],
                        "category_id": category["id"],
                        "category": category["name"],
                        "source": domain["source"],
                        "path": f"{domain['name']} / {category['name']} / {topic['name']}",
                    })
        if not leaves:
            raise ValueError("intent_tree.json 至少需要一个主题叶子")
        return leaves

    def classify(self, query: str):
        cache_key = "edurag:intent:" + self.tree_version + ":" + hashlib.sha256(
            query.strip().encode("utf-8")
        ).hexdigest()
        if self.cache is not None:
            cached = self.cache.get_data(cache_key)
            if isinstance(cached, dict) and isinstance(cached.get("scores"), list):
                return cached
        result = self._classify_uncached(query)
        if self.cache is not None:
            self.cache.set_data(cache_key, result, ex=config.INTENT_CACHE_TTL_SECONDS)
        return result

    def _classify_uncached(self, query: str):
        intent_view = [
            {"id": item["id"], "path": item["path"], "examples": item.get("examples", [])}
            for item in self.leaves
        ]
        prompt = RAGPrompts.intent_classification_prompt().format(
            intent_tree=json.dumps(intent_view, ensure_ascii=False),
            question=query,
        )
        response = self.llm.invoke(prompt)
        content = (response.content or "").strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
        raw = json.loads(content)
        if not isinstance(raw, list):
            raise ValueError("意图分类结果必须是 JSON 数组")

        scores = []
        seen = set()
        for item in raw:
            if not isinstance(item, dict) or item.get("id") not in self.by_id:
                continue
            if item["id"] in seen:
                continue
            try:
                score = float(item.get("score"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            score = min(1.0, max(0.0, score))
            if score < config.INTENT_MIN_SCORE:
                continue
            leaf = self.by_id[item["id"]]
            scores.append({
                **leaf,
                "score": score,
                "reason": str(item.get("reason", ""))[:200],
            })
            seen.add(item["id"])
        scores.sort(key=lambda item: item["score"], reverse=True)
        scores = scores[:3]

        ambiguous = False
        if len(scores) >= 2 and scores[0]["score"] > 0:
            ambiguous = (
                scores[1]["score"] / scores[0]["score"]
                >= config.INTENT_AMBIGUITY_RATIO
            )
        return {
            "scores": scores,
            "ambiguous": ambiguous,
            "source_filter": scores[0]["source"] if scores and not ambiguous else None,
        }

    def route(self, query: str):
        try:
            result = self.classify(query)
            if not result["scores"]:
                return {**result, "matched": False, "source": "intent_tree"}
            return {**result, "matched": True, "source": "intent_tree"}
        except Exception as exc:
            logger.warning("意图树路由失败，回退 BERT: %s", exc)
            return {
                "scores": [],
                "ambiguous": False,
                "source_filter": None,
                "matched": False,
                "source": "fallback",
            }
