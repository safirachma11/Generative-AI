# 20.4 LLM-as-Judge Evaluation
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv
from openai import APIStatusError, APITimeoutError, OpenAI

load_dotenv()

DEPRECATED_OR_UNAVAILABLE_MODELS = {
    "qwen/qwen3-coder:free",
    "openrouter/free",
    "free",
}

DEFAULT_JUDGE_MODELS = [
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum disetel di .env atau environment."
        )
    base_url = (
        os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        or "https://openrouter.ai/api/v1"
    )
    timeout_s = float(os.environ.get("OPENROUTER_TIMEOUT", "45.0"))
    max_retries = int(os.environ.get("OPENROUTER_MAX_RETRIES", "1"))
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_s,
        max_retries=max_retries,
    )


def _normalize_model(model_name: str) -> str:
    return model_name.removeprefix("openrouter/").strip()


def _get_judge_candidates(override_model: Optional[str] = None) -> list[str]:
    candidates: list[str] = []

    for raw in (
        override_model or "",
        os.environ.get("OPENROUTER_JUDGE_MODEL", ""),
        os.environ.get("OPENROUTER_CHAT_MODEL", ""),
    ):
        cleaned = _normalize_model(raw)
        if (
            cleaned
            and cleaned not in DEPRECATED_OR_UNAVAILABLE_MODELS
            and raw.strip() not in DEPRECATED_OR_UNAVAILABLE_MODELS
            and cleaned not in candidates
        ):
            candidates.append(cleaned)

    for fallback in DEFAULT_JUDGE_MODELS:
        cleaned = _normalize_model(fallback)
        if cleaned not in candidates:
            candidates.append(cleaned)

    return candidates


DEBUG_JUDGE = os.environ.get("EVAL_DEBUG", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


@dataclass
class EvalScore:
    score: float  # 0.0 - 1.0
    reasoning: str
    passed: bool


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Respons judge bukan objek JSON yang valid: {raw_text!r}")


def _extract_score(data: dict[str, Any]) -> float:
    if not data:
        raise ValueError("Respons JSON judge kosong ({}).")

    candidate_keys = [
        "score",
        "faithfulness_score",
        "answer_relevance_score",
        "relevance_score",
        "hallucination_score",
        "conciseness_score",
        "rating",
    ]
    raw_val: Any = None
    for key in candidate_keys:
        if key in data and data[key] is not None:
            raw_val = data[key]
            break

    if raw_val is None:
        for k, v in data.items():
            if "score" in k.lower() and isinstance(v, (int, float, str)):
                raw_val = v
                break

    if raw_val is None:
        raise ValueError(f"Field skor tidak ditemukan pada respons judge: {data!r}")

    if isinstance(raw_val, bool):
        val = 1.0 if raw_val else 0.0
    elif isinstance(raw_val, (int, float)):
        val = float(raw_val)
    elif isinstance(raw_val, str):
        s = raw_val.strip().lower().rstrip("%")
        label_map = {
            "high": 1.0,
            "very high": 1.0,
            "perfect": 1.0,
            "pass": 1.0,
            "passed": 1.0,
            "yes": 1.0,
            "true": 1.0,
            "medium": 0.5,
            "moderate": 0.5,
            "partial": 0.5,
            "low": 0.0,
            "none": 0.0,
            "fail": 0.0,
            "failed": 0.0,
            "no": 0.0,
            "false": 0.0,
        }
        if s in label_map:
            val = label_map[s]
        else:
            val = float(s)
    else:
        raise ValueError(f"Tipe nilai skor tidak didukung: {raw_val!r}")

    if 1.0 < val <= 10.0:
        val = val / 10.0
    elif 10.0 < val <= 100.0:
        val = val / 100.0

    return round(max(0.0, min(1.0, val)), 4)


def _extract_reasoning(data: dict[str, Any]) -> str:
    for key in ("reasoning", "reason", "explanation", "rationale", "comment"):
        if key in data and data[key] is not None:
            return str(data[key]).strip()
    return ""


def _call_chat(
    llm_client: OpenAI,
    model: str,
    system: str,
    user: str,
    use_json_mode: bool = True,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": 400,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    resp = llm_client.chat.completions.create(**kwargs)
    if resp.choices and resp.choices[0].message:
        content = resp.choices[0].message.content
        if isinstance(content, str) and content.strip():
            return content
    return "{}"


def judge(
    system: str,
    user: str,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
) -> EvalScore:
    """Call the judge LLM with model fallback and parse a structured score in [0.0, 1.0]."""
    llm_client = client or _get_client()
    candidates = _get_judge_candidates(model)
    last_error: Optional[Exception] = None
    pacing_delay = float(os.environ.get("OPENROUTER_PACING_DELAY", "1.5"))

    for idx, candidate_model in enumerate(candidates):
        if idx > 0 and pacing_delay > 0:
            time.sleep(pacing_delay)

        # Coba json_mode dulu; jika kosong/error format, coba plain_text sekali
        modes = (True, False) if "nemotron" in candidate_model else (True,)
        for use_json_mode in modes:
            try:
                raw = _call_chat(
                    llm_client,
                    candidate_model,
                    system,
                    user,
                    use_json_mode=use_json_mode,
                )
                if DEBUG_JUDGE:
                    mode_label = "json_mode" if use_json_mode else "plain_text"
                    print(f"[DEBUG RAW {mode_label} ({candidate_model})]: {raw}")

                data = _parse_json_payload(raw)
                score = _extract_score(data)
                reasoning = _extract_reasoning(data)
                return EvalScore(
                    score=score,
                    reasoning=reasoning,
                    passed=score >= 0.7,
                )
            except (APIStatusError, APITimeoutError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if DEBUG_JUDGE:
                    print(
                        f"[DEBUG FALLBACK ({candidate_model}, json={use_json_mode})]: {exc}"
                    )
                if isinstance(exc, APIStatusError) and exc.status_code == 429:
                    time.sleep(min(5.0, pacing_delay * 2))
                    break

    raise RuntimeError(
        f"Semua kandidat model judge gagal ({candidates}). Error terakhir: {last_error}"
    )


def eval_faithfulness(
    answer: str, context: str, client: Optional[OpenAI] = None
) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system=(
            "You are a strict RAG evaluator. Score whether every claim in the answer "
            "is supported by the provided context.\n"
            "Return a JSON object with exact keys:\n"
            '- "score": a number from 0.0 to 1.0 (1.0 = fully grounded in context, '
            "0.0 = contradicts or ignores context)\n"
            '- "reasoning": a concise one-sentence explanation'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_answer_relevance(
    question: str, answer: str, client: Optional[OpenAI] = None
) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system=(
            "You are a strict RAG evaluator. Score how directly and completely the answer "
            "addresses the question.\n"
            "Return a JSON object with exact keys:\n"
            '- "score": a number from 0.0 to 1.0 (1.0 = directly and completely answers '
            "the question, 0.0 = irrelevant or evasive)\n"
            '- "reasoning": a concise one-sentence explanation'
        ),
        user=f"Question: {question}\n\nAnswer: {answer}",
        client=client,
    )


def eval_hallucination(
    answer: str, context: str, client: Optional[OpenAI] = None
) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system=(
            "You are a strict RAG evaluator. Score whether the answer is free of fabricated "
            "facts or claims unsupported by the context.\n"
            "Return a JSON object with exact keys:\n"
            '- "score": a number from 0.0 to 1.0 (1.0 = no hallucinated claims, '
            "0.0 = clear hallucination)\n"
            '- "reasoning": a concise one-sentence explanation'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_conciseness(
    question: str,
    answer: str,
    ideal_words: int = 100,
    client: Optional[OpenAI] = None,
) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=(
            f"You are a strict evaluator. Score how concise and to-the-point the answer is "
            f"for the question (ideal around {ideal_words} words).\n"
            "Return a JSON object with exact keys:\n"
            '- "score": a number from 0.0 to 1.0 (1.0 = concise and direct, '
            "0.0 = overly verbose or padded)\n"
            '- "reasoning": a concise one-sentence explanation'
        ),
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
        client=client,
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(
        score=round(max(0.0, min(1.0, combined)), 4),
        reasoning=llm_score.reasoning,
        passed=combined >= 0.7,
    )


@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str = ""


def run_eval_suite(
    cases: list[RAGEvalCase], client: Optional[OpenAI] = None
) -> dict[str, Any]:
    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    if not cases:
        summary = {m: 0.0 for m in metrics}
        summary["n"] = 0
        return {"summary": summary, "results": []}

    results: list[dict[str, Any]] = []
    for case in cases:
        result = {
            "question": case.question,
            "faithfulness": eval_faithfulness(
                case.answer, case.context, client=client
            ).score,
            "answer_relevance": eval_answer_relevance(
                case.question, case.answer, client=client
            ).score,
            "hallucination": eval_hallucination(
                case.answer, case.context, client=client
            ).score,
        }
        results.append(result)

    summary: dict[str, Any] = {
        m: round(sum(float(r[m]) for r in results) / len(results), 4)
        for m in metrics
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    sample_cases = [
        RAGEvalCase(
            question="What does RAG stand for?",
            context="RAG stands for Retrieval-Augmented Generation, connecting LLMs to external knowledge.",
            answer="RAG stands for Retrieval-Augmented Generation.",
            ground_truth="Retrieval-Augmented Generation",
        )
    ]
    report = run_eval_suite(sample_cases)
    compact_output = {
        "summary": {
            "faithfulness": report["summary"]["faithfulness"],
            "answer_relevance": report["summary"]["answer_relevance"],
            "hallucination": report["summary"]["hallucination"],
        }
    }
    print(json.dumps(compact_output, indent=2))