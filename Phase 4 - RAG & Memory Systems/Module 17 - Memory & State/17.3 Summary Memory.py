from dataclasses import dataclass, field
import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(
        self,
        max_recent_turns: int = 6,
        summary_model: str | None = None,
    ):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model or os.environ.get(
            "OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL
        )
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[: self.max_recent]
            self._recent = self._recent[self.max_recent :]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
        prev_block = f"Previous summary: {self._summary}\n\n" if self._summary else ""
        new_summary_prompt = (
            "Summarise this conversation segment concisely (2-3 sentences).\n"
            "Preserve key facts, decisions, and user preferences. Omit pleasantries.\n"
            f"{prev_block}"
            f"Conversation segment:\n{formatted}"
        )
        response = openrouter_client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return (response.choices[0].message.content or "").strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system.strip():
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend({"role": m.role, "content": m.content} for m in self._recent)
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


if __name__ == "__main__":
    mem = SummaryMemory(max_recent_turns=2)
    turns = [
        ("user", "Hi, my name is Alice and I am building a RAG app with ChromaDB."),
        ("assistant", "Nice to meet you, Alice! ChromaDB is great for local dev."),
        ("user", "We decided to use text-embedding-3-small for embeddings."),
        ("assistant", "Good choice—1536 dimensions and low cost."),
        ("user", "What chunk size should we start with?"),
        ("assistant", "Try 512 tokens with 64-token overlap."),
    ]
    for role, content in turns:
        mem.add(role, content)

    print("Stats:", mem.stats())
    for m in mem.get_messages(system_prompt="You are a helpful AI assistant."):
        print(f"  [{m['role']}] {m['content'][:100]}")
