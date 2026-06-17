"""
agents/question_generator_agent.py — Question Generator Agent (Agent 7)

Execution order in the resume pipeline:
    1. resume_supervisor           → routes here after final_ranking is filled
    2. question_generator_agent    → THIS FILE
    3. interrupt()                 → pauses for human review (accept / reject / modify)
    4. resume_supervisor           → sees hitl_action and routes to END or back here

Two-step LLM pattern (consistent with other agents):
    Step 1 — Free-text generation: LLM writes questions naturally
    Step 2 — Structured extraction: LLM parses its own output into GeneratedQuestions schema

HITL (Human-in-the-Loop):
    After generating questions, the agent calls interrupt() with the questions dict.
    Execution pauses until the UI resumes with Command(resume={"action": ...}).
    - "accept"  → questions finalised, returned in state
    - "reject"  → questions discarded, empty dict returned
    - "modify"  → regenerate using modification_instruction, then interrupt() again
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from core.resume_config import ResumeScreeningState
from core.resume_config import GeneratedQuestions
from core.config import settings

logger = logging.getLogger(__name__)


# =============================================================================
# PROMPTS
# =============================================================================

_APTITUDE_CODING_SYSTEM_PROMPT = """You are a technical recruitment specialist creating assessment questions for a job role.

Generate questions ONLY for the types requested.

For APTITUDE questions:
  - Create MCQ questions with exactly 4 options each
  - By default, derive questions from the Job Description — cover role-specific logical reasoning, domain tradeoffs, and decision making
  - If a MODIFICATION REQUEST is present, follow it exactly. If it asks for general topics (e.g. maths, arithmetic, probability, percentages, ratios, data interpretation), generate questions on those topics regardless of the JD
  - Each question must have a clear single correct answer
  - Difficulty: mix of easy, medium, and hard
  - If the MODIFICATION REQUEST specifies a count (e.g. "4 more"), generate exactly that many additional questions

For CODING questions:
  - Base problems on the JD's required tech stack and responsibilities
  - Include: problem title, full problem statement, one concrete input/output example, and difficulty tag
  - Difficulty tags: "Easy" (basic implementation), "Medium" (problem-solving), "Hard" (system design or optimisation)
  - If a MODIFICATION REQUEST specifies different topics or difficulty, follow it exactly

Write questions naturally and thoroughly. The number of questions is up to you unless the request specifies a count — then generate exactly that many."""


_INTERVIEW_SYSTEM_PROMPT = """You are a senior technical interviewer creating personalised interview questions for a specific candidate.

You have the candidate's resume, their projects, and the job description. Your task: generate interview questions that are tailored to THIS candidate — not generic questions, not copied from the JD.

For INTERVIEW questions:
  - Probe the candidate's actual projects: ask about design decisions, trade-offs, what they'd change
  - Probe skill gaps: if the JD requires something the candidate doesn't have, ask how they'd learn it
  - Ask about career transitions if relevant
  - Include a "Listen For" guide per question — what a strong answer sounds like
  - Include technical depth questions that only someone who worked on their specific projects could answer

Do NOT:
  - Ask generic questions like "Tell me about yourself"
  - Ask about skills the candidate clearly has mastered
  - Repeat questions that standard interview guides would produce

Write questions naturally. Generate as many as you judge necessary for a thorough interview."""


_EXTRACT_PROMPT = """Based on the questions you just wrote, extract the structured result.

Rules:
- options: exactly 4 strings for each aptitude question
- answer: must be the exact text of one of the 4 options
- difficulty: must be exactly "Easy", "Medium", or "Hard"
- If a question type was NOT requested, return an empty list for that type
- Do NOT include questions for types that were not requested"""


# =============================================================================
# AGENT NODE
# =============================================================================

def question_generator_agent_node(state: ResumeScreeningState) -> dict:
    """
    Generates questions, calls interrupt() for HITL review, then applies the user decision.
    On modify: reads modification_instruction and regenerates before interrupting again.
    """
    logger.info("[QUESTION GENERATOR] Starting...")

    question_types        = state.get("question_types", [])
    hitl_action           = state.get("hitl_action", "")
    modification_count    = state.get("modification_count", 0)
    modification_instr    = state.get("modification_instruction", "")
    prev_questions        = state.get("questions", {})
    resume_text           = state.get("resume_text", "")
    jd_text               = state.get("jd_text", "")
    parsed_resume         = state.get("parsed_resume", {})
    skill_match           = state.get("skill_match", {})

    candidate  = parsed_resume.get("name", "Candidate")
    is_modify  = (hitl_action == "modify")

    try:
        llm = ChatOpenAI(model=settings.llm_model, temperature=0.3)
        generated = _generate_questions(
            llm, question_types, jd_text, resume_text, parsed_resume, skill_match,
            is_modify=is_modify,
            modification_instruction=modification_instr,
            prev_questions=prev_questions,
        )
        logger.info(
            f"[QUESTION GENERATOR] Generated: "
            f"aptitude={len(generated.aptitude)}, "
            f"coding={len(generated.coding)}, "
            f"interview={len(generated.interview)}"
        )

    except Exception as e:
        logger.error(f"[QUESTION GENERATOR] Generation failed: {e}", exc_info=True)
        return {
            "questions":   {"message": "Question generation could not be completed."},
            "hitl_action": "reject",
            "agent_steps": [f"QUESTION GENERATOR → failed: {e}"],
            "errors":      [f"Question Generator error: {e}"],
        }

    generated_dict = generated.model_dump()

    # ── Interrupt: hand control to the UI ────────────────────────────────────
    logger.info("[QUESTION GENERATOR] Pausing for HITL review...")
    user_decision = interrupt({
        "questions":          generated_dict,
        "modification_count": modification_count,
        "candidate":          candidate,
    })

    # ── Resume: apply the user's decision ────────────────────────────────────
    action      = user_decision.get("action", "accept")
    instruction = user_decision.get("instruction", "")
    new_count   = modification_count + (1 if action == "modify" else 0)

    if action == "reject":
        logger.info("[QUESTION GENERATOR] User rejected questions")
        return {
            "questions":               {},
            "hitl_action":             "reject",
            "modification_count":      new_count,
            "modification_instruction": "",
            "agent_steps": ["QUESTION GENERATOR → HITL rejected by user"],
        }

    logger.info(f"[QUESTION GENERATOR] User decision: {action}")
    return {
        "questions":               generated_dict,
        "hitl_action":             action,
        "modification_instruction": instruction,
        "modification_count":      new_count,
        "agent_steps": [
            f"QUESTION GENERATOR → {action}: "
            f"aptitude={len(generated.aptitude)}, "
            f"coding={len(generated.coding)}, "
            f"interview={len(generated.interview)}"
        ],
    }


# =============================================================================
# GENERATION HELPERS
# =============================================================================

def _generate_questions(
    llm: ChatOpenAI,
    question_types: list,
    jd_text: str,
    resume_text: str,
    parsed_resume: dict,
    skill_match: dict,
    is_modify: bool,
    modification_instruction: str,
    prev_questions: dict,
) -> GeneratedQuestions:
    """Two-step generation: free text then structured extraction."""

    aptitude_needed  = "aptitude"  in question_types
    coding_needed    = "coding"    in question_types
    interview_needed = "interview" in question_types

    types_requested = []
    if aptitude_needed:  types_requested.append("APTITUDE (MCQ)")
    if coding_needed:    types_requested.append("CODING")
    if interview_needed: types_requested.append("INTERVIEW (personalised)")

    modify_prefix = ""
    if is_modify and modification_instruction:
        modify_prefix = (
            f"MODIFICATION REQUEST: {modification_instruction}\n\n"
            f"Previously generated questions (revise or extend as requested):\n"
            f"{_format_prev_questions(prev_questions)}\n\n"
            f"---\n\n"
        )

    # ── Step 1: Free-text generation ─────────────────────────────────────────
    if interview_needed and (aptitude_needed or coding_needed):
        system_prompt = _APTITUDE_CODING_SYSTEM_PROMPT + "\n\n" + _INTERVIEW_SYSTEM_PROMPT
        human_content = (
            f"{modify_prefix}"
            f"Generate these question types: {', '.join(types_requested)}\n\n"
            f"=== JOB DESCRIPTION ===\n{jd_text}\n\n"
            f"=== CANDIDATE: {parsed_resume.get('name', 'Candidate')} ===\n"
            f"Resume Text:\n{resume_text}\n\n"
            f"Projects: {', '.join(parsed_resume.get('projects', [])) or 'None listed'}\n"
            f"Skills: {', '.join(parsed_resume.get('skills', [])) or 'Not specified'}\n"
            f"Missing Skills (vs JD): {', '.join(skill_match.get('missing_skills', [])) or 'None'}\n"
        )
    elif interview_needed:
        system_prompt = _INTERVIEW_SYSTEM_PROMPT
        human_content = (
            f"{modify_prefix}"
            f"Generate INTERVIEW questions only.\n\n"
            f"=== JOB DESCRIPTION ===\n{jd_text}\n\n"
            f"=== CANDIDATE: {parsed_resume.get('name', 'Candidate')} ===\n"
            f"Resume Text:\n{resume_text}\n\n"
            f"Projects: {', '.join(parsed_resume.get('projects', [])) or 'None listed'}\n"
            f"Missing Skills (vs JD): {', '.join(skill_match.get('missing_skills', [])) or 'None'}\n"
        )
    else:
        system_prompt = _APTITUDE_CODING_SYSTEM_PROMPT
        jd_label = (
            "=== JOB DESCRIPTION (reference only — "
            "follow the MODIFICATION REQUEST above for question topics, not the JD) ==="
            if (is_modify and modification_instruction)
            else "=== JOB DESCRIPTION ==="
        )
        human_content = (
            f"{modify_prefix}"
            f"Generate these question types: {', '.join(types_requested)}\n\n"
            f"{jd_label}\n{jd_text}\n"
        )

    reasoning_messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_content),
    ]
    reasoning_response = llm.invoke(reasoning_messages)

    # ── Step 2: Structured extraction ─────────────────────────────────────────
    extraction_messages = reasoning_messages + [
        reasoning_response,
        HumanMessage(content=_EXTRACT_PROMPT),
    ]
    extractor = llm.with_structured_output(GeneratedQuestions)
    result: GeneratedQuestions = extractor.invoke(extraction_messages)

    if not aptitude_needed:
        result.aptitude = []
    if not coding_needed:
        result.coding = []
    if not interview_needed:
        result.interview = []

    return result


def _format_prev_questions(prev: dict) -> str:
    """Format previously generated questions for the modify prompt."""
    lines = []
    for q in prev.get("aptitude", []):
        lines.append(f"[Aptitude] {q.get('question', '')}")
    for q in prev.get("coding", []):
        lines.append(f"[Coding] {q.get('title', '')}: {q.get('problem', '')[:120]}...")
    for q in prev.get("interview", []):
        lines.append(f"[Interview] {q.get('question', '')}")
    return "\n".join(lines) if lines else "(none)"
