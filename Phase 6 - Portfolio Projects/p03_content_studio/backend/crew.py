import os
import pathlib
from dataclasses import dataclass
from dotenv import find_dotenv, load_dotenv

_PROJECT_DIR = pathlib.Path(__file__).resolve().parents[1]
_CACHE_DIR = _PROJECT_DIR / ".crewai_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_CACHE_DIR)
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

import crewai_core.settings
crewai_core.settings.DEFAULT_CONFIG_PATH = _CACHE_DIR / "settings.json"

load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))

from crewai import Agent, Crew, LLM, Process, Task
from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str


def build_crew(brief: ContentBrief, model: str = "openai/gpt-4o-mini", task_callback=None) -> Crew:
    """Assemble a CrewAI crew using OpenRouter."""
    if model == "openrouter/free":
        or_model = "openrouter/openrouter/free"
    elif model.startswith("openrouter/"):
        or_model = model
    else:
        or_model = f"openrouter/{model}"
    llm = LLM(
        model=or_model,
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        temperature=0.7,
    )

    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    researcher = Agent(
        role="Senior Content Researcher",
        goal=f"Research '{brief.topic}' thoroughly for a {brief.audience} audience and produce a structured research brief.",
        backstory="""You are a meticulous researcher with a talent for finding the most relevant
facts, statistics, and insights. You understand what different audiences care about and
tailor your research brief accordingly. You always cite specific data points.""",
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=f"Write a {brief.target_words}-word {brief.tone} article about '{brief.topic}' for {brief.audience}.",
        backstory="""You are an experienced technical and content writer who transforms research
into compelling, well-structured articles. You write in active voice, use concrete examples,
and structure content with clear headings and logical flow. You always hit word count targets.""",
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal="Edit the article for clarity, accuracy, flow, and audience fit. Produce a polished final draft.",
        backstory="""You are a sharp editor who improves content without losing the author's voice.
You fix logical gaps, improve transitions, eliminate redundancy, and ensure every paragraph
earns its place. You flag factual claims that need verification.""",
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimise the article for search engines targeting the keyword '{brief.primary_keyword}'.",
        backstory="""You are an SEO specialist who improves content discoverability without
compromising readability. You optimise title tags, add keyword variations, improve heading
structure, and add internal linking suggestions. You never keyword-stuff.""",
        llm=llm,
        tools=[seo_tool, word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    research_task = Task(
        description=f"""Research the topic: "{brief.topic}"
Target audience: {brief.audience}
Primary keyword: {brief.primary_keyword}

Use the Research Topic Summariser tool, then expand on its output with your own analysis.
Produce a structured research brief including:
1. Core concepts and definitions the audience needs to understand
2. Key facts and statistics (with sources where possible)
3. Common misconceptions to address
4. Practical angles most relevant to {brief.audience}
5. Recommended article structure (outline with H2 sections)""",
        expected_output="""A comprehensive research brief in markdown format with:
- Executive summary (3 sentences)
- Core concepts section
- Statistics and data points
- Recommended article outline with 4-6 H2 sections
- Notes on audience expectations""",
        agent=researcher,
    )

    writing_task = Task(
        description=f"""Write a complete article based on the research brief provided.

Topic: {brief.topic}
Audience: {brief.audience}
Tone: {brief.tone}
Target word count: {brief.target_words} words (±10%)
Primary keyword: {brief.primary_keyword}

Requirements:
- Use the research brief's recommended outline
- Write in {brief.tone} tone throughout
- Include a compelling H1 title and introduction that hooks the reader
- Use H2 and H3 headings to structure content
- Include at least 2 practical examples or case studies
- End with a clear conclusion and call to action
- Use the Word and Readability Analyser tool to verify word count before submitting""",
        expected_output=f"A complete, well-structured article of {brief.target_words} words in markdown format.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description="""Edit the article for publication quality.

Review and improve:
1. Opening hook - does it immediately engage the target audience?
2. Logical flow - does each section lead naturally to the next?
3. Clarity - remove jargon, simplify complex sentences where possible
4. Accuracy - flag any claims that seem unsupported
5. Conciseness - cut any padding or repetition
6. Consistency - uniform terminology and formatting throughout

Use the Word and Readability Analyser tool to verify readability metrics.
Preserve the author's voice - improve, don't rewrite.""",
        expected_output="""The polished, edited article in markdown format plus a short editor's note
(3-5 bullet points) summarising the key changes made.""",
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=f"""Optimise the edited article for SEO.

Primary keyword: "{brief.primary_keyword}"

Tasks:
1. Run the SEO Keyword Analyser tool on the article
2. Optimise the H1 title to include the primary keyword naturally
3. Ensure the primary keyword appears in the first 100 words
4. Add 2-3 semantic keyword variations throughout (do not keyword-stuff)
5. Suggest a meta description (150-160 characters) that includes the keyword
6. Add a "Key Takeaways" section at the top if not already present
7. Ensure all H2 headings are descriptive and scannable
8. Add a final SEO report showing score and remaining recommendations""",
        expected_output="""The SEO-optimised article in markdown format, followed by:
- Suggested meta description
- SEO analysis report from the tool
- List of any remaining improvement suggestions""",
        agent=seo_specialist,
        context=[editing_task],
    )

    crew = Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
        task_callback=task_callback,
    )
    return crew
