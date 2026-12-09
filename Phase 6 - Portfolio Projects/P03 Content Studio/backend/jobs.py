import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    brief: ContentBrief
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None


class JobManager:
    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief) -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str, model: str = "openai/gpt-4o-mini") -> None:
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        job.progress.append(f"[{self._ts()}] Starting content pipeline for: {job.brief.topic}")
        job.progress.append(f"[{self._ts()}] 🔍 Researcher gathering facts and statistics...")

        completed_steps = [0]
        next_stages = [
            ("✅ Researcher completed.", "✍️ Writer drafting the article..."),
            ("✅ Writer completed.", "📝 Editor polishing content and improving flow..."),
            ("✅ Editor completed.", "🎯 SEO Specialist optimising for search..."),
            ("✅ SEO Specialist completed.", None),
        ]

        def on_task_complete(_task_output) -> None:
            idx = completed_steps[0]
            if idx < len(next_stages):
                done_msg, next_msg = next_stages[idx]
                job.progress.append(f"[{self._ts()}] {done_msg}")
                if next_msg:
                    job.progress.append(f"[{self._ts()}] {next_msg}")
            completed_steps[0] += 1

        try:
            loop = asyncio.get_running_loop()
            crew = build_crew(job.brief, model=model, task_callback=on_task_complete)
            result = await loop.run_in_executor(None, crew.kickoff)

            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ✅ Content pipeline completed.")

        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ❌ Failed: {e}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")
