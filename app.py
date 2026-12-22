"""Command-line entry point for the project."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter


def _embedding_payload(args: argparse.Namespace, chunk_options: dict, config) -> dict:
    from src.chunker import ChunkConfig, chunk_document
    from src.document_parser import parse_document
    from src.embedding import SentenceTransformerProvider, embed_chunks, prepare_embedding_model
    from src.embedding_demo import run_demo, vector_summary

    if args.prepare_embedding_model:
        return prepare_embedding_model(config)
    provider = SentenceTransformerProvider(config)
    if args.embedding_demo:
        return run_demo(provider, args.full_vectors)
    if args.embed_query is not None:
        vector = provider.embed_query(args.embed_query)
        count = provider.count_tokens(args.embed_query, input_type="query")
        return {"embedding_info": asdict(replace(provider.info, token_count=count)),
                "device": config.device, "load_seconds": provider.load_seconds,
                **vector_summary(vector, args.full_vectors)}
    document = parse_document(args.embed)
    chunks = chunk_document(document, ChunkConfig(**chunk_options))
    if chunks:
        provider.info  # Load outside the inference timer.
    started = perf_counter()
    embedded = embed_chunks(chunks, provider)
    elapsed = perf_counter() - started
    return {"source_name": document.source_name, "document_id": document.document_id,
            "warnings": document.warnings, "chunk_count": len(embedded), "device": config.device,
            "load_seconds": provider.load_seconds, "embedding_seconds": elapsed,
            "chunks": [{"chunk": asdict(item.chunk), "embedding_info": asdict(item.embedding_info),
                        **vector_summary(item.vector, args.full_vectors)} for item in embedded]}


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Knowledge Base Agent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show-config", action="store_true", help="显示脱敏后的有效配置")
    mode.add_argument("--parse", metavar="FILE", help="解析本地文档")
    mode.add_argument("--chunk", metavar="FILE", help="解析并切片")
    mode.add_argument("--embed", metavar="FILE", help="解析、切片并在本机向量化")
    mode.add_argument("--embed-query", metavar="TEXT", help="本机查询向量化")
    mode.add_argument("--prepare-embedding-model", action="store_true")
    mode.add_argument("--embedding-demo", action="store_true")
    mode.add_argument("--ingest", metavar="FILE")
    mode.add_argument("--search", metavar="QUERY")
    mode.add_argument("--ask", metavar="QUESTION")
    mode.add_argument("--list-documents", action="store_true")
    mode.add_argument("--delete-document", metavar="INSTANCE_ID")
    parser.add_argument("--knowledge-base")
    parser.add_argument("--db-path")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--source-name")
    parser.add_argument("--document-instance")
    parser.add_argument("--confirm-delete", action="store_true")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--strategy", choices=("fixed", "boundary"))
    parser.add_argument("--model-cache-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--full-vectors", action="store_true")
    args = parser.parse_args()
    database = args.ingest is not None or args.search is not None or args.ask is not None or args.list_documents or args.delete_document is not None
    embedding = (args.embed is not None or args.embed_query is not None or
                 args.prepare_embedding_model or args.embedding_demo)
    options = {key: value for key, value in vars(args).items()
               if key in ("chunk_size", "chunk_overlap", "strategy") and value is not None}
    if args.chunk is None and args.embed is None and args.ingest is None and options:
        parser.error("切片配置需要 --chunk 或 --embed。")
    if not (embedding or args.show_config) and args.ingest is None and args.search is None and args.ask is None and (args.model_cache_dir is not None or args.batch_size is not None or args.full_vectors):
        parser.error("模型选项需要 Embedding 命令。")
    if database and not args.knowledge_base:
        parser.error("数据库命令需要 --knowledge-base。")
    if not (database or args.show_config) and (args.knowledge_base or args.db_path is not None or args.top_k is not None or args.source_name or args.document_instance or args.confirm_delete):
        parser.error("数据库选项需要数据库命令。")
    if args.ask is not None and (args.source_name is not None or args.document_instance is not None):
        parser.error("--ask 暂不支持来源过滤。")
    if args.delete_document and not args.confirm_delete:
        parser.error("删除需要 --confirm-delete。")
    if not args.show_config and not embedding and not database and args.chunk is None and args.parse is None:
        print("AI Knowledge Base Agent | Phase 0")
        return 0

    from src.config import load_config, use_runtime_config
    from src.chunker import ChunkConfig, chunk_document
    from src.document_parser import DocumentParseError, parse_document
    from src.llm import LLMError

    try:
        overrides = {name: item for name, item in (
            ("dense_path", args.db_path), ("embedding_cache_path", args.model_cache_dir),
            ("embedding_batch_size", args.batch_size),
        ) if item is not None}
        # CLI search and ask are Dense-only. An explicit Top-K is their retrieval depth.
        if args.top_k is not None:
            overrides.update(final_top_k=args.top_k, dense_candidate_k=args.top_k, sparse_candidate_k=args.top_k)
        runtime = load_config("cli", **overrides) if database or embedding or args.show_config else None
        if args.show_config:
            payload = runtime.diagnostic()
        elif database:
            from src.vector_store import QdrantVectorStore, VectorStoreError
            from src.ingestion import ingest_document
            from src.lifecycle import active_pairs
            from src.retriever import retrieve
            from src.embedding import SentenceTransformerProvider

            with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as store:
                pairs = active_pairs(runtime.lifecycle_path, args.knowledge_base)
                scope = {} if pairs is None else {
                    "instance_ids": frozenset(pair.dense_instance_id for pair in pairs)
                }
                if pairs is not None and (args.ingest or args.delete_document):
                    raise VectorStoreError("请通过知识库管理处理该知识库的文档版本。")
                if args.ingest is not None:
                    provider = SentenceTransformerProvider(runtime.embedding)
                    payload = asdict(ingest_document(args.ingest, args.knowledge_base, provider, store, ChunkConfig(**options)))
                elif args.search is not None:
                    provider = SentenceTransformerProvider(runtime.embedding)
                    payload = [asdict(result) for result in retrieve(
                        args.search, args.knowledge_base, provider, store, top_k=args.top_k,
                        document_instance_id=args.document_instance, source_name=args.source_name, **scope)]
                elif args.ask is not None:
                    from src.llm import DeepSeekProvider
                    from src.rag import answer_question
                    from src.retrieval_pipeline import RetrievalPipeline
                    from src.context_builder import ContextTokenBudget
                    provider = SentenceTransformerProvider(runtime.embedding)
                    top_k = runtime.retrieval.final_top_k
                    strategy = (RetrievalPipeline(provider, store, runtime.retrieval,
                                                  instance_pairs=pairs) if pairs is not None else None)
                    budget = (ContextTokenBudget(runtime.context.max_tokens, partial(provider.count_tokens, input_type="document"))
                              if runtime.context.max_tokens is not None else None)
                    answer = answer_question(args.ask, args.knowledge_base, provider, store,
                                             DeepSeekProvider(runtime.llm), top_k=top_k, retrieval_strategy=strategy,
                                             max_context_chars=runtime.context.max_chars, context_token_budget=budget)
                    payload = {"answer": answer.answer, "citations": [asdict(c) for c in answer.citations],
                               "retrieved_count": len(answer.retrieved_results), "used_sources": answer.used_source_ids,
                               "model": answer.model, "status": answer.status, "usage": answer.usage,
                               "invalid_source_ids": answer.invalid_source_ids}
                elif args.list_documents:
                    payload = [asdict(doc) for doc in store.list_documents(args.knowledge_base)
                               if pairs is None or doc.document_instance_id in scope["instance_ids"]]
                else:
                    payload = {"deleted": store.delete_document(args.knowledge_base, args.delete_document)}
        elif embedding:
            payload = _embedding_payload(args, options, runtime.embedding)
        elif args.chunk is None:
            payload = asdict(parse_document(args.parse))
        else:
            config = ChunkConfig(**options)
            document = parse_document(args.chunk)
            chunks = chunk_document(document, config)
            payload = {"source_name": document.source_name, "document_id": document.document_id,
                       "file_type": document.file_type, "config": asdict(config),
                       "warnings": document.warnings, "chunk_count": len(chunks),
                       "chunks": [asdict(chunk) for chunk in chunks]}
    except (DocumentParseError, ValueError, OSError, LLMError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
