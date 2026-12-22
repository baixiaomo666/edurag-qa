"""命令行入口同样通过 FAQ + LangGraph 主链处理问题。"""
import asyncio

from faq_milvus import IntegratedQASystem


async def run():
    qa = IntegratedQASystem()
    print("===== EduRAG LangGraph 主链 | 输入 exit 退出 =====")
    while True:
        query = input("请输入问题：").strip()
        if query.lower() == "exit":
            break
        source_filter = input("学科名称(回车不限定)：").strip() or None
        async for text, complete in qa.query(query, source_filter=source_filter):
            if text:
                print(text, end="", flush=True)
            if complete:
                print("\n")
                break


if __name__ == "__main__":
    asyncio.run(run())
