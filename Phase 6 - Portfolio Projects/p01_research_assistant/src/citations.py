import re
from src.retriever import RetrievedChunk


def extract_cited_sources(answer: str, chunks: list[RetrievedChunk]) -> list[dict]:
    cited_indices: list[int] = []
    for match in re.finditer(r'\[Source\s*(\d+)\]', answer):
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(chunks) and idx not in cited_indices:
            cited_indices.append(idx)

    return [
        {
            "number": i + 1,
            "source": chunks[idx].source,
            "page": chunks[idx].page,
            "score": chunks[idx].score,
            "excerpt": chunks[idx].text[:200] + ("..." if len(chunks[idx].text) > 200 else ""),
        }
        for i, idx in enumerate(cited_indices)
    ]


def format_sources_for_display(cited: list[dict]) -> str:
    if not cited:
        return ""
    lines = ["\n\n**Sources used:**"]
    for c in cited:
        page_info = f", p.{c['page']}" if c.get("page") else ""
        lines.append(f"- **[Source {c['number']}]** {c['source']}{page_info} (relevance: {c['score']:.2f})")
    return "\n".join(lines)
