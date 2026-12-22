"""按 document_metadata.json 清单处理并 upsert 文档到配置的 Milvus 集合。"""
import argparse

from rag_qa.core.document_processor import process_documents
from rag_qa.core.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="学科目录根路径，例如 rag_qa/data")
    args = parser.parse_args()

    chunks = process_documents(args.directory)
    if not chunks:
        raise SystemExit("没有加载到可入库的文档，已停止")
    vector_store = VectorStore()
    vector_store.add_documents(chunks)
    documents = {}
    for chunk in chunks:
        metadata = chunk.metadata or {}
        documents.setdefault(metadata.get("file_path", "unknown"), metadata.get("effective_year"))
    covered = sum(bool(year) for year in documents.values())
    print(
        f"已 upsert {len(chunks)} 个 chunk；文档 {len(documents)} 份，"
        f"其中 {covered} 份有 effective_year（覆盖率 {covered / len(documents):.1%}）；"
        "未标注文档保持空值。"
    )


if __name__ == "__main__":
    main()
