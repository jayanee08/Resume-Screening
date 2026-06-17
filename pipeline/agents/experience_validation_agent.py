"""
agents/experience_validation_agent.py — Experience Validation Agent (Agent 5)

Execution order in the resume pipeline:
    1. resume_supervisor            → routes here after project_assessment is filled
    2. experience_validation_agent  → THIS FILE
    3. resume_supervisor            → sees experience_validation filled → routes next

Scoring is entirely LLM-driven. One job only:
    Read the resume and JD, find which parts of the candidate's experience are
    relevant to the JD role, and score purely based on that relevance.

No graduation year checks. No time math. No inconsistency detection.
Just: how relevant is this person's experience to this specific role?

Two-step pattern:
    Step 1 — Free-text reasoning: LLM analyses the resume against the JD
    Step 2 — Structured extraction: LLM extracts score from its own reasoning
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from core.resume_config import ExperienceValidation, ResumeScreeningState
from core.config import settings

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are a recruiter evaluating how relevant a candidate's experience is to a job description.

Your ONLY task: read the candidate's resume and the job description, then decide how much of
the candidate's experience is relevant to this specific role.

How to score:
  - Read every role, internship, or work experience mentioned in the resume
  - For each one, decide: is this relevant to the JD's domain, required skills, and responsibilities?
  - Count only the years from relevant roles
  - Ignore completely unrelated roles (e.g. retail job when applying for an AI Engineer role)
  - Freshers with no work experience are NOT penalised — score them 30–49 range

Scoring guide:
  80–100 → Strong, directly relevant experience that matches the JD well
  50–79  → Moderate relevant experience, partially matches the JD
  30–49  → Fresher (no work experience) or very limited relevant experience
  0–29   → Work experience exists but is entirely unrelated to the JD

Do NOT factor in: graduation year, total career length, number of jobs, or anything
other than whether the experience is relevant to the JD."""


def experience_validation_agent_node(state: ResumeScreeningState) -> dict:
    """
    LLM-driven experience relevance scoring. No hardcoded logic.
    Two-step: free-text reasoning → structured extraction.
    """
    logger.info("[EXPERIENCE VALIDATION] Starting...")

    resume_text   = state.get("resume_text", "")
    jd_text       = state.get("jd_text", "")
    parsed_resume = state.get("parsed_resume", {})
    candidate     = parsed_resume.get("name", "Candidate")

    try:
        llm = ChatOpenAI(model=settings.llm_model, temperature=0.0)

        human_content = (
            f"Candidate: {candidate}\n\n"
            f"Full Resume:\n{resume_text}\n\n"
            f"Job Description:\n{jd_text}"
        )

        # Step 1 — Free-text reasoning: LLM reads resume + JD and reasons about relevance
        reasoning_messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]
        reasoning_response = llm.invoke(reasoning_messages)
        logger.info(
            f"[EXPERIENCE VALIDATION] Reasoning: {reasoning_response.content[:200]}"
        )
        #A new instruction asking it to convert that reasoning into a structured schema
        # Step 2 — Structured extraction from the reasoning
        extraction_messages = reasoning_messages + [
            reasoning_response,
            HumanMessage(content=(
                "Based on your analysis above, extract the structured result. "
                "consistency_score must match your reasoning — do not default to 0."
            )),
        ]

        extractor = llm.with_structured_output(ExperienceValidation)
        result: ExperienceValidation = extractor.invoke(extraction_messages)

        logger.info(
            f"[EXPERIENCE VALIDATION] score={result.consistency_score}/100 "
            f"relevant_years={result.relevant_years} warnings={result.warnings}"
        )

        step = (
            f"EXPERIENCE VALIDATION → score={result.consistency_score}/100, "
            f"relevant_years={result.relevant_years}"
        )

        return {
            "experience_validation": result.model_dump(),
            "agent_steps":           [step],
        }

    except Exception as e:
        logger.error(f"[EXPERIENCE VALIDATION] Failed: {e}", exc_info=True)
        return {
            "experience_validation": {"message": "Experience validation could not be completed."},
            "agent_steps": [f"EXPERIENCE VALIDATION → failed: {e}"],
            "errors":      [f"Experience Validation error: {e}"],
        }
