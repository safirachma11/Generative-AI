from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def resolve_chat_model(model: str | None) -> str:
    return model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def resolve_embedding_model(model: str | None) -> str:
    return model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _parse_json_score(raw_content: str | None) -> float:
    text = (raw_content or "").strip()
    if not text:
        return 0.0
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "score" in data:
            val = float(data["score"])
            return max(0.0, min(1.0, val))
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    return 0.0


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    response = openrouter_client.embeddings.create(
        model=resolve_embedding_model(model),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


class RAGPipeline:
    """Pipeline RAG sederhana berbasis ChromaDB + OpenRouter untuk evaluasi."""

    def __init__(
        self,
        persist_dir: str = "./eval_rag_db",
        collection_name: str = "rag_eval_demo",
        top_k: int = 2,
        chat_model: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.top_k = top_k
        self.chat_model = resolve_chat_model(chat_model)
        self.embedding_model = resolve_embedding_model(embedding_model)
        client = chromadb.PersistentClient(path=persist_dir)
        self._collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        if not docs:
            return
        texts = [d["text"] for d in docs]
        embeddings = embed_texts(texts, model=self.embedding_model)
        self._collection.add(
            ids=[d["id"] for d in docs],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {"doc_id": d.get("doc_id", d["id"]), "chunk_index": d.get("chunk_index", 0)}
                for d in docs
            ],
        )

    def query(self, question: str) -> dict[str, Any]:
        count = self._collection.count()
        if count == 0:
            return {"answer": "Tidak ada konteks dokumen yang tersedia.", "sources": []}

        q_emb = embed_texts([question], model=self.embedding_model)[0]
        res = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(self.top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        sources: list[dict[str, Any]] = []
        for text, meta, dist in zip(
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
        ):
            m = meta or {}
            sources.append(
                {
                    "text": text,
                    "doc_id": str(m.get("doc_id", "")),
                    "chunk_index": int(m.get("chunk_index", 0)),
                    "score": round(1.0 - float(dist) / 2.0, 4),
                }
            )

        context_block = "\n\n".join(s["text"] for s in sources)
        completion = openrouter_client.chat.completions.create(
            model=self.chat_model,
            temperature=0.2,
            max_tokens=300,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Jawab pertanyaan hanya berdasarkan konteks yang diberikan. "
                        "Jika informasi tidak ada di konteks, katakan secara jelas."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Konteks:\n{context_block}\n\nPertanyaan:\n{question}",
                },
            ],
        )
        answer = (completion.choices[0].message.content or "").strip()
        return {"answer": answer, "sources": sources}


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info


def evaluate_faithfulness(answer: str, context: str, model: str | None = None) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    return _parse_json_score(response.choices[0].message.content)


def evaluate_answer_relevance(question: str, answer: str, model: str | None = None) -> float:
    """Score how well the answer addresses the question."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    return _parse_json_score(response.choices[0].message.content)


def evaluate_context_recall(context: str, ground_truth: str, model: str | None = None) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=128,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    return _parse_json_score(response.choices[0].message.content)


def run_rag_eval(test_cases: list[dict], pipeline: RAGPipeline) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        sources = output.get("sources", [])
        context = "\n\n".join(
            source.get("text") or source.get("doc_id", "")
            for source in sources
        )
        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )
    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    if not results:
        print("No evaluation results to display.")
        return
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


if __name__ == "__main__":
    rag = RAGPipeline(persist_dir="./eval_rag_db", collection_name="rag_eval_demo", top_k=2)

    if rag._collection.count() == 0:
        rag.add_documents(
            [
                {
                    "id": "doc_1",
                    "doc_id": "rag_overview",
                    "chunk_index": 0,
                    "text": (
                        "Retrieval-Augmented Generation (RAG) mengambil potongan dokumen relevan "
                        "dari vector database sebelum model bahasa menyusun jawaban."
                    ),
                },
                {
                    "id": "doc_2",
                    "doc_id": "rag_eval_metrics",
                    "chunk_index": 0,
                    "text": (
                        "Evaluasi RAG sering mengukur faithfulness (dukungan konteks terhadap jawaban), "
                        "answer relevance (ketepatan jawaban terhadap pertanyaan), dan context recall "
                        "(kelengkapan informasi ground truth di dalam konteks yang diambil)."
                    ),
                },
            ]
        )

    sample_test_cases = [
        {
            "question": "Apa tujuan utama RAG sebelum model bahasa menjawab?",
            "ground_truth": "RAG mengambil potongan dokumen relevan dari vector database sebagai konteks sebelum model bahasa menjawab.",
        },
        {
            "question": "Apa saja metrik evaluasi RAG yang disebutkan?",
            "ground_truth": "Faithfulness, answer relevance, dan context recall.",
        },
    ]

    eval_results = run_rag_eval(sample_test_cases, rag)
    for idx, item in enumerate(eval_results, start=1):
        print(f"\n--- Case {idx}: {item.question} ---")
        print(f"Answer           : {item.answer}")
        print(f"Faithfulness     : {item.faithfulness:.3f}")
        print(f"Answer Relevance : {item.answer_relevance:.3f}")
        print(f"Context Recall   : {item.context_recall:.3f}")

    print()
    print_eval_report(eval_results)