"""Module 15 RAG Exercises: Ingestion CLI, ChunkQualityScorer,
Chunk-Size Benchmark (256/512/1024), and Query Expansion + RRF.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
BENCHMARK_SIZES = (256, 512, 1024)

WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
SENTENCE_END_RE = re.compile(r"""[.!?]["'”’)\]]*\s*$""")


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class QualityScore:
    score: float
    avg_sentence_length: float
    vocabulary_richness: float
    ends_mid_sentence: bool


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    chunk_id: str
    metadata: dict[str, Any]


# --- Exercise 2: ChunkQualityScorer ---
class ChunkQualityScorer:
    """Rates chunks on average sentence length, vocabulary richness,
    and whether the chunk ends mid-sentence.
    """

    def __init__(self, threshold: float = 0.0) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self.threshold = threshold

    def evaluate(self, text: str) -> QualityScore:
        stripped = text.strip()
        words = WORD_RE.findall(stripped.casefold())
        vocab_richness = (len(set(words)) / len(words)) if words else 0.0

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
        avg_sent_len = (
            sum(len(WORD_RE.findall(s)) for s in sentences) / len(sentences)
            if sentences
            else 0.0
        )

        ends_mid_sentence = bool(stripped) and not bool(SENTENCE_END_RE.search(stripped))

        # Skor panjang kalimat ideal di kisaran 8-25 kata
        if avg_sent_len < 8.0:
            sent_score = avg_sent_len / 8.0
        elif avg_sent_len <= 25.0:
            sent_score = 1.0
        else:
            sent_score = max(0.0, 1.0 - (avg_sent_len - 25.0) / 25.0)

        completeness_score = 0.0 if ends_mid_sentence else 1.0
        total_score = 0.4 * sent_score + 0.4 * vocab_richness + 0.2 * completeness_score

        return QualityScore(
            score=round(total_score, 4),
            avg_sentence_length=round(avg_sent_len, 2),
            vocabulary_richness=round(vocab_richness, 4),
            ends_mid_sentence=ends_mid_sentence,
        )

    def filter_below_threshold(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        return [c for c in chunks if self.evaluate(c.text).score >= self.threshold]


# --- Chunking helpers (Exercise 1) ---
def _recursive_spans(
    text: str, start: int, end: int, max_len: int, seps: Sequence[str]
) -> list[tuple[int, int]]:
    stack = [(start, end)]
    spans: list[tuple[int, int]] = []
    while stack:
        s, e = stack.pop()
        if e - s <= max_len:
            spans.append((s, e))
            continue
        limit = s + max_len
        min_cut = s + max(1, max_len // 2)
        cut: int | None = None
        for sep in seps:
            pos = text.rfind(sep, min_cut, limit + len(sep))
            cand = pos + len(sep) if pos >= 0 else -1
            if min_cut < cand <= limit:
                cut = cand
                break
        if cut is None:
            cut = limit
        stack.append((cut, e))
        stack.append((s, cut))
    return sorted(spans)


def recursive_chunk(
    text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50
) -> list[Chunk]:
    if not text:
        return []
    core_len = chunk_size - overlap
    spans = _recursive_spans(text, 0, len(text), core_len, ("\n\n", "\n", ". ", "! ", "? ", " "))
    result: list[Chunk] = []
    for idx, (c_start, c_end) in enumerate(spans):
        start = max(0, c_start - overlap) if idx else c_start
        result.append(Chunk(text[start:c_end], doc_id, idx, start, c_end))
    return result


def fixed_chunk(
    text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50
) -> list[Chunk]:
    if not text:
        return []
    step = chunk_size - overlap
    return [
        Chunk(text[s : min(s + chunk_size, len(text))], doc_id, idx, s, min(s + chunk_size, len(text)))
        for idx, s in enumerate(range(0, len(text), step))
    ]


def chunk_text(
    text: str, doc_id: str, strategy: str, chunk_size: int, overlap: int
) -> list[Chunk]:
    if strategy == "recursive":
        return recursive_chunk(text, doc_id, chunk_size, overlap)
    if strategy == "fixed":
        return fixed_chunk(text, doc_id, chunk_size, overlap)
    raise ValueError(f"Unsupported chunk strategy: {strategy}")


# --- OpenRouter & ChromaDB clients ---
def get_openrouter_client() -> Any:
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install 'openai' and 'python-dotenv' first.") from exc

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def get_chroma_collection(persist_dir: str, collection_name: str, create: bool = True) -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("Install 'chromadb' first.") from exc

    client = chromadb.PersistentClient(path=persist_dir)
    if create:
        return client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
    return client.get_collection(name=collection_name)


def embed_batch(
    client: Any, texts: Sequence[str], model: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 100
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend(
            item.embedding for item in sorted(resp.data, key=lambda x: x.index)
        )
    return vectors


# --- Exercise 1: Document Ingestion ---
def load_docs(input_dir: Path) -> dict[str, str]:
    if not input_dir.is_dir():
        raise ValueError(f"Directory does not exist: {input_dir}")
    files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.casefold() in {".txt", ".md"}
    )
    docs = {p.relative_to(input_dir).as_posix(): p.read_text(encoding="utf-8") for p in files}
    if not docs:
        raise ValueError(f"No .txt or .md files found in {input_dir}")
    return docs


def ingest_documents(
    docs: dict[str, str],
    collection_name: str,
    persist_dir: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
    min_quality: float,
    embedding_model: str,
    client: Any,
) -> tuple[Any, int, int]:
    collection = get_chroma_collection(persist_dir, collection_name, create=True)
    scorer = ChunkQualityScorer(threshold=min_quality)

    raw_chunks = [
        c
        for doc_id, content in docs.items()
        for c in chunk_text(content, doc_id, strategy, chunk_size, overlap)
    ]
    kept_chunks = scorer.filter_below_threshold(raw_chunks)
    if not kept_chunks:
        return collection, len(raw_chunks), 0

    embeddings = embed_batch(client, [c.text for c in kept_chunks], model=embedding_model)

    for doc_id in docs:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])

    collection.add(
        ids=[f"{c.doc_id}_chunk_{c.chunk_index}" for c in kept_chunks],
        documents=[c.text for c in kept_chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "quality_score": scorer.evaluate(c.text).score,
            }
            for c in kept_chunks
        ],
    )
    return collection, len(raw_chunks), len(kept_chunks)


# --- Exercise 4: Query Expansion + Reciprocal Rank Fusion (RRF) ---
def generate_paraphrases(
    client: Any, query: str, model: str = DEFAULT_CHAT_MODEL
) -> list[str]:
    resp = client.chat.completions.create(
        model=model,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Generate exactly 3 semantically different paraphrases of the user query "
                    "while preserving intent. Return JSON: {\"paraphrases\": [\"...\", \"...\", \"...\"]}."
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    raw = resp.choices[0].message.content or ""
    data = json.loads(raw)
    paraphrases = data.get("paraphrases") if isinstance(data, dict) else None
    if not isinstance(paraphrases, list) or len(paraphrases) != 3:
        raise ValueError("LLM must return exactly 3 paraphrases.")
    return [p.strip() for p in paraphrases]


def retrieve_chunks(
    collection: Any,
    client: Any,
    query: str,
    top_k: int = 3,
    use_query_expansion: bool = False,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    total_in_db = collection.count()
    if total_in_db == 0:
        return []

    queries = [query]
    if use_query_expansion:
        queries.extend(generate_paraphrases(client, query, model=chat_model))

    query_vecs = embed_batch(client, queries, model=embedding_model)
    res = collection.query(
        query_embeddings=query_vecs,
        n_results=min(top_k, total_in_db),
        include=["documents", "metadatas"],
    )

    rrf_scores: dict[str, float] = {}
    items: dict[str, RetrievedChunk] = {}

    for q_idx, ids in enumerate(res["ids"]):
        docs = res["documents"][q_idx]
        metas = res["metadatas"][q_idx]
        for rank, (cid, doc_text, meta) in enumerate(zip(ids, docs, metas), start=1):
            m = meta or {}
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))
            items[cid] = RetrievedChunk(
                text=doc_text,
                doc_id=str(m.get("doc_id", "")),
                chunk_index=int(m.get("chunk_index", 0)),
                score=0.0,
                chunk_id=cid,
                metadata=m,
            )

    ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            text=items[cid].text,
            doc_id=items[cid].doc_id,
            chunk_index=items[cid].chunk_index,
            score=round(rrf_scores[cid], 6),
            chunk_id=cid,
            metadata=items[cid].metadata,
        )
        for cid in ranked_ids
    ]


# --- Exercise 3: Chunk-Size Benchmark (256, 512, 1024) & Precision@3 ---
def precision_at_3(retrieved: Sequence[RetrievedChunk], relevant_doc_ids: Sequence[str]) -> float:
    relevant = set(relevant_doc_ids)
    hits = sum(1 for item in retrieved[:3] if item.doc_id in relevant)
    return round(hits / 3.0, 4)


def run_benchmark(
    docs: dict[str, str],
    qa_pairs: Sequence[dict[str, Any]],
    collection_prefix: str,
    persist_dir: str,
    strategy: str,
    overlap: int,
    min_quality: float,
    embedding_model: str,
    client: Any,
) -> dict[str, Any]:
    if len(docs) != 5:
        raise ValueError(f"Benchmark requires exactly 5 documents; got {len(docs)}.")
    if len(qa_pairs) != 10:
        raise ValueError(f"Benchmark requires exactly 10 QA pairs; got {len(qa_pairs)}.")

    report: dict[str, Any] = {}
    for size in BENCHMARK_SIZES:
        col_name = f"{collection_prefix}_{size}"
        col, total_c, kept_c = ingest_documents(
            docs=docs,
            collection_name=col_name,
            persist_dir=persist_dir,
            strategy=strategy,
            chunk_size=size,
            overlap=overlap,
            min_quality=min_quality,
            embedding_model=embedding_model,
            client=client,
        )
        scores = []
        for pair in qa_pairs:
            retrieved = retrieve_chunks(col, client, pair["question"], top_k=3, embedding_model=embedding_model)
            scores.append(precision_at_3(retrieved, pair["relevant_doc_ids"]))
        report[str(size)] = {
            "collection": col_name,
            "chunks_before_filter": total_c,
            "chunks_indexed": kept_c,
            "mean_precision_at_3": round(sum(scores) / len(scores), 4),
        }
    return report


# --- CLI Parser & Runner ---
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Module 15 RAG Exercises CLI.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--chunk-strategy", choices=("recursive", "fixed"), default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--collection-name", default="module15_docs")
    parser.add_argument("--persist-dir", default="./chroma_db")
    parser.add_argument("--min-quality-score", type=float, default=0.0)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--query-expansion", action="store_true")
    parser.add_argument("--benchmark-qa", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    client = get_openrouter_client()
    emb_model = args.embedding_model or os.environ.get("OPENROUTER_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    chat_model = args.chat_model or os.environ.get("OPENROUTER_CHAT_MODEL") or DEFAULT_CHAT_MODEL

    if args.benchmark_qa:
        if args.input_dir is None:
            parser.error("--input-dir is required with --benchmark-qa.")
        docs = load_docs(args.input_dir)
        qa_pairs = json.loads(args.benchmark_qa.read_text(encoding="utf-8"))
        out = run_benchmark(
            docs, qa_pairs, args.collection_name, args.persist_dir,
            args.chunk_strategy, args.overlap, args.min_quality_score, emb_model, client
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.query:
        col = get_chroma_collection(args.persist_dir, args.collection_name, create=False)
        retrieved = retrieve_chunks(
            col, client, args.query,
            top_k=args.top_k,
            use_query_expansion=args.query_expansion,
            embedding_model=emb_model,
            chat_model=chat_model,
        )
        print(json.dumps([asdict(r) for r in retrieved], indent=2, ensure_ascii=False))
        return 0

    if args.input_dir is None:
        parser.error("--input-dir is required when ingesting documents.")

    docs = load_docs(args.input_dir)
    col, total_c, kept_c = ingest_documents(
        docs, args.collection_name, args.persist_dir,
        args.chunk_strategy, args.chunk_size, args.overlap,
        args.min_quality_score, emb_model, client
    )
    print(
        f"Ingested {len(docs)} docs into '{args.collection_name}': "
        f"{kept_c}/{total_c} chunks kept (total in collection: {col.count()})."
    )
    return 0


if __name__ == "__main__":
    # Jika ditekan Run di VS Code tanpa argumen CLI, jalankan demo ingest + query otomatis
    if len(sys.argv) == 1:
        demo_dir = Path("./demo_docs_m15")
        demo_dir.mkdir(exist_ok=True)
        (demo_dir / "rag_intro.txt").write_text(
            "Retrieval-Augmented Generation (RAG) menggabungkan pencarian informasi dari dokumen "
            "dengan generasi jawaban oleh model bahasa. Retriever mencari potongan dokumen yang relevan, "
            "lalu generator menggunakan potongan tersebut sebagai konteks untuk menjawab.",
            encoding="utf-8",
        )
        (demo_dir / "chunking_intro.txt").write_text(
            "Chunking membagi dokumen panjang menjadi potongan yang lebih kecil. "
            "Setiap potongan diubah menjadi embedding dan disimpan dalam vector database "
            "agar dapat dicari berdasarkan kemiripan makna.",
            encoding="utf-8",
        )

        main([
            "--input-dir", str(demo_dir),
            "--persist-dir", "./rag_index_m15",
            "--collection-name", "rag_e2e_demo",
        ])
        sys.exit(
            main([
                "--query", "Apa itu RAG?",
                "--persist-dir", "./rag_index_m15",
                "--collection-name", "rag_e2e_demo",
            ])
        )

    sys.exit(main())