from dataclasses import dataclass
import re


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """
    Group a fixed number of sentences per chunk.
    Best for prose and narrative documents.
    """
    # Split on sentence endings - handles abbreviations imperfectly
    # but well enough for most technical text
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks: list[Chunk] = []
    step = max(1, sentences_per_chunk - overlap_sentences)

    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(
            Chunk(
                text=text_chunk,
                doc_id=doc_id,
                chunk_index=len(chunks),
                char_start=0,
                char_end=len(text_chunk),
            )
        )
    return chunks


doc = """RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time. Those documents are injected
into the context window. The model generates an answer from the context.
This avoids hallucination on factual questions. It also allows the model
to answer about recent events or private data it was not trained on."""

chunks = sentence_chunk(doc, "rag_intro", sentences_per_chunk=3, overlap_sentences=1)
for c in chunks:
    print(f" Chunk {c.chunk_index}: {c.text[:80]}...")