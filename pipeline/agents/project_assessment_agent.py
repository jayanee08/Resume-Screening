"""
agents/project_assessment_agent.py — Project Assessment + Git Analyst Agent (Agent 4)

Execution order in the resume pipeline:
    1. resume_supervisor          → routes here after skill_match is filled
    2. project_assessment_agent   → THIS FILE
    3. resume_supervisor          → sees project_assessment filled → routes next

Two completely independent LLM calls — scoring never sees GitHub data:

    CALL A — GitHub Verification (ReAct loop with tools)
        Fetches the candidate's public repos and checks which resume projects
        exist on GitHub. Returns verification metadata only.

    CALL B — Project Scoring (single clean LLM call, NO tools)
        Receives only resume text + JD. Scores projects purely on technical
        depth, architecture, technologies, complexity, and JD alignment.
        GitHub results are NEVER passed to this call.

    COMBINE → merge both results into ProjectAssessment and return.
"""

import logging
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from core.resume_config import ProjectAssessment, ResumeScreeningState
from core.config import settings
from tools.resume_tools import fetch_github_repos, score_git_repository

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 8   # fetch_repos (1) + score_git_repository (≤3) + reasoning rounds
MAX_SCORE_CALLS = 3  # hard cap enforced in code — prevents iteration exhaustion

_TOOLS    = [fetch_github_repos, score_git_repository]
_TOOL_MAP = {t.name: t for t in _TOOLS}


# =============================================================================
# INTERNAL SCHEMAS — used only inside this agent, not exported
# =============================================================================
#This model defines the exact format that the GitHub verification LLM must return.
class _GitHubVerification(BaseModel):
    """What the GitHub verification call returns."""
    verified_count:      int        = Field(default=0)
    total_projects:      int        = Field(default=0)
    verification_ratio:  float      = Field(default=0.0)
    matched_projects:    list[str]  = Field(default=[])
    unverified_projects: list[str]  = Field(default=[])
    git_feedback:        str        = Field(default="")
    github_summary:      str        = Field(default="")


class _ProjectScoring(BaseModel):
    """What the project scoring call returns."""
    # score_justification is FIRST and REQUIRED — forces LLM to reason before committing to a number
    score_justification: str = Field(
        description=(
            "Write your full analysis here FIRST: technical strengths of each project, "
            "architecture decisions observed, technologies used, problem complexity, and "
            "how well the projects align with the Job Description. "
            "This reasoning determines the score below — be thorough."
        )
    )
    complexity: str = Field(
        description="'High', 'Medium', or 'Low' — based on the analysis written above"
    )
    project_score: int = Field(
        description=(
            "Final score 0–100, derived from your justification above. "
            "Must be CONSISTENT with the complexity and analysis. "
            "High complexity + strong JD alignment → 70–95. "
            "Medium complexity + partial JD alignment → 40–69. "
            "Low complexity or poor JD alignment → 10–39. "
            "Score of 0 is reserved for empty or completely irrelevant portfolios only."
        )
    )


# =============================================================================
# CALL A — GITHUB VERIFICATION PROMPT
# =============================================================================

_GITHUB_SYSTEM_PROMPT = """You are a GitHub verification agent.
Your ONLY job is to check which of the candidate's resume projects exist in their GitHub repositories.

You have two tools:
  fetch_github_repos(github_url)        — returns all public repos: name, description, language, topics
  score_git_repository(repo_full_name)  — returns README, commit count, languages, repo health

STEP 1 — Fetch repos
  Call fetch_github_repos(github_url) once to get the full repo list.
  If no github_url is provided, skip all steps and return defaults.

STEP 2 — Verify each project
  For each resume project, find the best-matching repo using proportional evidence:

  STRONG MATCH → VERIFIED immediately (no README needed):
    Repo name is a clear slug/abbreviation of the project name AND language is consistent.
    "expense-tracker" for "Expense Tracker (Python)" → VERIFIED ✅

  AMBIGUOUS MATCH → call score_git_repository for README confirmation (max 3 calls total):
    Name is partial or description is empty.

  NO MATCH → UNVERIFIED:
    No repo could plausibly be the same project, OR repo description contradicts the project.
    "waste-management-system" for "Expense Tracker" → UNVERIFIED ❌
    "hostel-allocation-system" for "Library Management System" → UNVERIFIED ❌

STEP 3 — Report
  Return:
    verified_count, total_projects, verification_ratio,
    matched_projects (list of "Resume Project → repo_name"),
    unverified_projects (list of project names),
    git_feedback (2 sentences on GitHub activity — or "GitHub unavailable: <reason>"),
    github_summary (overall GitHub profile assessment)

If fetch_github_repos returns an API error, stop immediately.
Set all defaults and set git_feedback/github_summary to describe the error.
Do NOT retry after an error."""


# =============================================================================
# CALL B — PROJECT SCORING PROMPT
# =============================================================================

_SCORING_SYSTEM_PROMPT = """You are a senior technical interviewer scoring a candidate's project portfolio.

Your task: assign project_score (0–100), complexity (High/Medium/Low), and score_justification.

CRITICAL RULE: Base your assessment ENTIRELY on the project descriptions in the resume
and their relevance to the Job Description. Do NOT consider GitHub, repositories,
verification status, or code availability — those are not relevant here.

A candidate with no GitHub profile whose projects are technically advanced and JD-relevant
MUST receive a high score. Evaluate the work as described.

Score these five dimensions:

  1. Technical depth
     What is the hardest problem solved? Evidence of ML pipelines, vector databases,
     distributed systems, async APIs, real-time processing, custom algorithms, production deployment?
     Simple CRUD and tutorial clones are Low depth.

  2. Architecture and scope
     End-to-end system (multiple components, auth, deployment) or isolated scripts?
     Multi-component systems with clear design decisions score higher.

  3. Technologies used
     Are the tools modern and production-grade? Do they match the job's requirements?
     Using FastAPI + PostgreSQL + Docker for a backend role > Flask + SQLite with no containerisation.

  4. Problem complexity
     Is the problem non-trivial? Does it require domain knowledge or novel design?
     Systems that handle scale, concurrency, or AI/ML score higher than standard web apps.

  5. JD alignment — THE most important dimension
     How directly do these projects demonstrate readiness for THIS specific role?
     Match each project against the JD's required skills and responsibilities.
     A RAG chatbot for an LLM engineer role scores very high on JD alignment.

complexity:
  High   → ML systems, RAG pipelines, distributed architectures, production APIs with scale
  Medium → Full-stack web apps, REST APIs, data pipelines, CLI tools
  Low    → Tutorial clones, simple CRUD, hello-world scripts

project_score: holistic 0–100 reflecting all five dimensions combined

score_justification: 3–5 sentences covering:
  - What the projects demonstrate technically
  - Where they are strong and where they fall short
  - How well they align with this specific JD
  Do NOT mention GitHub, repositories, or verification in score_justification."""


# =============================================================================
# AGENT NODE
# =============================================================================

def project_assessment_agent_node(state: ResumeScreeningState) -> dict:
    """
    Two-call architecture:
      Call A — GitHub verification (ReAct loop, tools allowed)
      Call B — Project scoring    (single clean LLM call, NO tools, NO GitHub data)
    Results are merged into ProjectAssessment and returned.
    """
    logger.info("[PROJECT ASSESSMENT] Starting...")

    parsed_resume = state.get("parsed_resume", {})
    resume_text   = state.get("resume_text", "")
    jd_text       = state.get("jd_text", "")
    projects      = parsed_resume.get("projects", [])
    github_url    = parsed_resume.get("github_url", "")
    candidate     = parsed_resume.get("name", "Candidate")

    if not projects and not github_url:
        logger.warning("[PROJECT ASSESSMENT] No projects and no GitHub URL — skipping")
        return {
            "project_assessment": {"message": "No project details found in this resume."},
            "agent_steps": ["PROJECT ASSESSMENT → skipped: no projects or GitHub URL in resume"],
            "errors":      ["Project Assessment: no projects or GitHub URL found in parsed resume"],
        }

    try:
        llm = ChatOpenAI(model=settings.llm_model, temperature=0.0)

        # ── CALL A: GitHub Verification ───────────────────────────────────────
        github_result = _run_github_verification(
            llm, projects, github_url, candidate
        )
        logger.info(
            f"[PROJECT ASSESSMENT] GitHub: verified={github_result.verified_count}/"
            f"{github_result.total_projects}"
        )

        # ── CALL B: Project Scoring (clean, isolated from GitHub) ────────────
        scoring_result = _score_projects(llm, resume_text, projects, jd_text)
        logger.info(
            f"[PROJECT ASSESSMENT] Score={scoring_result.project_score}/100 "
            f"complexity={scoring_result.complexity}"
        )

        # ── Merge into ProjectAssessment ──────────────────────────────────────
        result = ProjectAssessment(
            project_score       = scoring_result.project_score,
            complexity          = scoring_result.complexity,
            score_justification = scoring_result.score_justification,
            verified_count      = github_result.verified_count,
            total_projects      = github_result.total_projects,
            verification_ratio  = github_result.verification_ratio,
            matched_projects    = github_result.matched_projects,
            unverified_projects = github_result.unverified_projects,
            git_feedback        = github_result.git_feedback,
            github_summary      = github_result.github_summary,
        )

        step = (
            f"PROJECT ASSESSMENT → score={result.project_score}/100, "
            f"complexity={result.complexity}, "
            f"verified={result.verified_count}/{result.total_projects} projects"
        )
        return {
            "project_assessment": result.model_dump(),
            "agent_steps":        [step],
        }

    except Exception as e:
        logger.error(f"[PROJECT ASSESSMENT] Failed: {e}", exc_info=True)
        return {
            "project_assessment": {"message": "Project assessment could not be completed."},
            "agent_steps": [f"PROJECT ASSESSMENT → failed: {e}"],
            "errors":      [f"Project Assessment error: {e}"],
        }


# =============================================================================
# CALL A IMPLEMENTATION
# =============================================================================

def _run_github_verification(
    llm: ChatOpenAI,
    projects: list[str],
    github_url: str,
    candidate: str,
) -> _GitHubVerification:
    """
    ReAct loop using GitHub tools. Returns verification metadata only.
    Completely isolated from scoring.
    """
    if not github_url:
        return _GitHubVerification(
            total_projects      = len(projects),
            unverified_projects = list(projects),
            git_feedback        = "No GitHub URL provided.",
            github_summary      = "No GitHub URL provided.",
        )

    llm_with_tools = llm.bind_tools(_TOOLS)

    messages = [
        SystemMessage(content=_GITHUB_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Candidate: {candidate}\n\n"
            f"Resume Projects:\n" + "\n".join(f"  - {p}" for p in projects) + "\n\n"
            f"GitHub URL: {github_url}"
        )),
    ]

    tools_called      = []
    api_failed        = False
    score_repo_calls  = 0

    for i in range(MAX_ITERATIONS):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            name = tool_call["name"]
            args = tool_call["args"]

            # Block retries after API failure
            if api_failed and name in ("fetch_github_repos", "score_git_repository"):
                messages.append(ToolMessage(
                    content="GitHub API unavailable. Verification complete.",
                    tool_call_id=tool_call["id"],
                ))
                continue

            # Hard cap on score_git_repository
            if name == "score_git_repository" and score_repo_calls >= MAX_SCORE_CALLS:
                messages.append(ToolMessage(
                    content=f"Repository scoring limit ({MAX_SCORE_CALLS}) reached. Verification complete.",
                    tool_call_id=tool_call["id"],
                ))
                continue

            tool_result = _TOOL_MAP[name].invoke(args)
            tools_called.append(name)

            if name == "score_git_repository":
                score_repo_calls += 1

            # Detect API errors
            if isinstance(tool_result, dict) and "error" in tool_result:
                api_failed = True
                messages.append(ToolMessage(
                    content=(
                        f"GitHub API error: {tool_result['error']}. "
                        "Stop calling GitHub tools. Verification complete."
                    ),
                    tool_call_id=tool_call["id"],
                ))
                continue

            messages.append(ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"],
            ))

    logger.info(f"[PROJECT ASSESSMENT] GitHub tools used: {tools_called}")

    # Extract structured verification result from the GitHub conversation
    verifier = llm.with_structured_output(_GitHubVerification)
    return verifier.invoke(messages)


# =============================================================================
# CALL B IMPLEMENTATION
# =============================================================================

def _score_projects(
    llm: ChatOpenAI,
    resume_text: str,
    projects: list[str],
    jd_text: str,
) -> _ProjectScoring:
    """
    Two-step scoring — reason freely first, then extract structured data from that reasoning.

    Step 1: Plain text call — LLM writes a full assessment with no structured-output
            constraints. This produces genuine reasoning without the LLM defaulting to 0.

    Step 2: Structured extraction call — LLM reads its own reasoning and extracts
            score_justification, complexity, project_score. Because the reasoning
            already contains the score logic, the numeric output is consistent.
    """
    project_list = "\n".join(f"  - {p}" for p in projects) if projects else "  (see resume text)"

    human_content = (
        f"Projects listed in resume:\n{project_list}\n\n"
        f"Full Resume Text (contains complete project descriptions):\n{resume_text}\n\n"
        f"Job Description:\n{jd_text}"
    )

    # ── Step 1: Free-text reasoning ──────────────────────────────────────────
    reasoning_messages = [
        SystemMessage(content=_SCORING_SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ]
    reasoning_response = llm.invoke(reasoning_messages)
    reasoning_text = reasoning_response.content
    logger.info(f"[PROJECT SCORING] Reasoning preview: {reasoning_text[:200]}")

    # ── Step 2: Extract structured result from the reasoning ─────────────────
    # The LLM reads its own analysis — project_score will match the reasoning.
    extraction_messages = reasoning_messages + [
        reasoning_response,
        HumanMessage(content=(
            "Based on your analysis above, extract the structured scoring result. "
            "project_score must reflect the quality level you described — "
            "do not output 0 unless the portfolio is completely empty or irrelevant."
        )),
    ]

    scorer = llm.with_structured_output(_ProjectScoring)
    result = scorer.invoke(extraction_messages)
    logger.info(
        f"[PROJECT SCORING] score={result.project_score} complexity={result.complexity}"
    )
    return result
