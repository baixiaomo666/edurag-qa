"""FAQ + RAG 双层问答系统；请求编排由 LangGraph 主链负责。"""
import asyncio

from base.logger import logger
from base.config import config
from mysql_qa.retrieval.bm25_search import BM25Search
from mysql_qa.db.mysql_client import MySQLClient
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.qa_graph import build_qa_graph


class IntegratedQASystem:
    def __init__(self):
        self.bm25 = BM25Search()
        self.rag = RAGSystem(intent_cache=self.bm25.redis_client)
        self.mysql_client = MySQLClient()
        self.graph = build_qa_graph(self.bm25, self.rag, self.mysql_client)
        logger.info("LangGraph 主问答链初始化完成")

    async def query(self, q, source_filter=None, session_id=None, trace=None):
        """在线程池运行同步图和模型客户端，异步传回 LangGraph custom token stream。"""
        if not q or not q.strip():
            yield "请输入有效的问题~", False
            yield "", True
            return

        state = {
            "query": q,
            "source_filter": source_filter,
            "session_id": session_id,
            "trace": trace,
        }
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        sentinel = object()

        def publish(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def run_graph():
            try:
                for token in self.graph.stream(state, stream_mode="custom"):
                    if token:
                        publish(token)
            except Exception as exc:
                publish(exc)
            finally:
                publish(sentinel)

        worker = asyncio.create_task(asyncio.to_thread(run_graph))
        try:
            while True:
                event = await queue.get()
                if event is sentinel:
                    break
                if isinstance(event, Exception):
                    raise event
                yield str(event), False
            yield "", True
        except Exception as exc:
            logger.exception("LangGraph 主问答链执行失败: %s", exc)
            if trace is not None:
                trace.update({"layer": "fallback", "contexts": [], "error": str(exc)})
            fallback = f"抱歉，处理出错，请联系客服：{config.CUSTOMER_SERVICE_PHONE}"
            for char in fallback:
                yield char, False
                await asyncio.sleep(0.01)
            yield "", True
        finally:
            await worker


if __name__ == "__main__":
    qa = IntegratedQASystem()
    async def _demo():
        async for text, complete in qa.query("考研报名流程是什么？"):
            print(text, end="", flush=True)
    asyncio.run(_demo())
