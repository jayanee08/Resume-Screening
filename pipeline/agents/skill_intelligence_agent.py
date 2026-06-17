"""
agents/skill_intelligence_agent.py — Skill Intelligence Agent (Agent 3)

Execution order in the resume pipeline:
    1. resume_supervisor          → routes here after parsed_resume is filled
    2. skill_intelligence_agent   → THIS FILE — semantic skill matching via embeddings
    3. resume_supervisor          → sees skill_match filled → routes to next agent

Internal pattern — ReAct (identical to Agent 2):
    1. Build messages: [SystemMessage, HumanMessage(candidate skills + JD)]
    2. llm.bind_tools([calculate_embedding_similarity]) — LLM can call the tool
    3. Loop up to MAX_ITERATIONS:
          response = llm_with_tools.invoke(messages)
          if response.tool_calls → execute tool → append ToolMessage → continue
          if no tool_calls       → break (reasoning complete)
    4. Final structured extraction: llm.with_structured_output(SkillMatch).invoke(messages)

Tool: assess_skill_compatibility — LLM classifies each JD skill using domain knowledge.
No hardcoded rules; works for any technology, including uncommon tools and aliases.

    tier "exact"   → matched_skills  weight 1.00   (same technology)
    tier "related" → partial_skills  weight 0.65   (same domain: MySQL↔PostgreSQL, AWS↔Azure)
    tier "partial" → partial_skills  weight 0.45   (same category: Java↔Python)
    tier "none"    → missing_skills  weight 0.00   (unrelated: Java↔Excel)

match_score = int( sum(weights) / len(jd_skills) * 100 )
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from core.resume_config import SkillMatch, ResumeScreeningState
from core.config import settings
from tools.resume_tools import assess_skill_compatibility

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 5

# Tools this agent can call during the ReAct loop.
_TOOLS    = [assess_skill_compatibility]
_TOOL_MAP = {t.name: t for t in _TOOLS}

_SYSTEM_PROMPT = """You are a Skill Intelligence Agent — a senior technical recruiter assessing candidates.
Your job: compare a candidate's skills against job description requirements and produce an accurate match report.

You MUST call the assess_skill_compatibility tool. Never estimate matches yourself.

STEPS:
1. Extract the required technical skills from the job description.
   - Include: technologies, languages, frameworks, platforms, databases, tools.
   - Exclude: soft skills (communication, teamwork, leadership, problem-solving, etc.).
   - Use the skill names exactly as written in the JD.

2. Call assess_skill_compatibility(candidate_skills=<list from resume>, jd_skills=<extracted list>).
   The tool uses LLM domain knowledge — no hardcoded rules, works for any technology.
   It returns per-JD-skill:
     - best_candidate_match  (closest candidate skill)
     - is_exact_match        (True only if same technology)
     - similarity_tier       ("exact" | "related" | "partial" | "none")
     - weight                (1.00 | 0.65 | 0.45 | 0.00)
     - reasoning             (why the tool classified it this way)

3. Map tool output to the final report:

   similarity_tier == "exact"               → matched_skills   (weight = 1.00)
   similarity_tier == "related" or "partial" → partial_skills   (weight from tool)
                                               also add "JD_SKILL → CANDIDATE_SKILL" to partial_details
   similarity_tier == "none"                → missing_skills   (weight = 0.00)

4. Compute:
   match_score = int( sum(weight for each jd_skill) / len(jd_skills) * 100 )

5. Return structured SkillMatch:
   - match_score:          int 0–100
   - matched_skills:       JD skills with tier "exact"
   - partial_skills:       JD skills with tier "related" or "partial"
   - partial_details:      ["JD_SKILL → CANDIDATE_SKILL", ...] for each partial
   - missing_skills:       JD skills with tier "none"
   - jd_skills_extracted:  all JD skills identified in step 1

EXAMPLE — JD: Java, PostgreSQL / Resume: Java, MySQL, Python:
  assess_skill_compatibility returns:
    Java       → tier="exact",   weight=1.00
    PostgreSQL → tier="related", weight=0.65, best_match=MySQL

  Final output:
    matched_skills  = ["Java"]
    partial_skills  = ["PostgreSQL"]
    partial_details = ["PostgreSQL → MySQL"]
    missing_skills  = []
    match_score     = int((1.00 + 0.65) / 2 * 100) = 82
"""


# =============================================================================
# AGENT NODE
# =============================================================================

def skill_intelligence_agent_node(state: ResumeScreeningState) -> dict:
    """
    ReAct-pattern skill intelligence agent.

    Reads parsed_resume (Agent 2 output) and jd_text from shared state.
    Calls calculate_embedding_similarity to measure semantic similarity.
    Returns SkillMatch with a weighted overall score plus matched/partial/missing lists.

    Args:
        state: full shared pipeline state

    Returns:
        Partial state update with skill_match, agent_steps, and any errors.
    """
    logger.info("[SKILL INTELLIGENCE] Starting semantic skill matching...")

    parsed_resume    = state.get("parsed_resume", {})
    jd_text          = state.get("jd_text", "")
    candidate_skills = parsed_resume.get("skills", [])

    # Guard: need candidate skills and JD text
    if not candidate_skills:
        logger.warning("[SKILL INTELLIGENCE] No candidate skills — skipping")
        return {
            "skill_match": {},
            "agent_steps": ["SKILL INTELLIGENCE → skipped: no skills in parsed_resume"],
            "errors":      ["Skill Intelligence: no candidate skills found in parsed_resume"],
        }

    if not jd_text.strip():
        logger.warning("[SKILL INTELLIGENCE] jd_text is empty — skipping")
        return {
            "skill_match": {},
            "agent_steps": ["SKILL INTELLIGENCE → skipped: empty jd_text"],
            "errors":      ["Skill Intelligence: jd_text was empty"],
        }

    try:
        llm            = ChatOpenAI(model=settings.llm_model, temperature=0.0)
        llm_with_tools = llm.bind_tools(_TOOLS)

        # ── Initial message list ──────────────────────────────────────────────
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Candidate Skills: {candidate_skills}\n\n"
                f"Job Description:\n{jd_text}"
            )),
        ]

        tools_called = []

        # ── ReAct loop: Reason → Act → Observe ───────────────────────────────
        for i in range(MAX_ITERATIONS):
            logger.info(f"[SKILL INTELLIGENCE] Iteration {i + 1}/{MAX_ITERATIONS}")

            response = llm_with_tools.invoke(messages)
            messages.append(response)   # AIMessage — may contain tool_calls

            if not response.tool_calls:
                logger.info("[SKILL INTELLIGENCE] No tool calls — reasoning complete")
                break

            # Act: execute every tool the LLM requested
            for tool_call in response.tool_calls:
                name = tool_call["name"]
                args = tool_call["args"]
                logger.info(f"[SKILL INTELLIGENCE] → calling tool '{name}' with args keys={list(args.keys())}")

                tool_result = _TOOL_MAP[name].invoke(args)
                tools_called.append(name)

                # Observe: feed result back as ToolMessage
                messages.append(ToolMessage(
                    content      = str(tool_result),
                    tool_call_id = tool_call["id"],
                ))
                logger.info(f"[SKILL INTELLIGENCE] ← tool '{name}' returned {len(str(tool_result))} chars")

        # ── Final structured extraction ───────────────────────────────────────
        parser = llm.with_structured_output(SkillMatch)
        result: SkillMatch = parser.invoke(messages)

        logger.info(
            f"[SKILL INTELLIGENCE] Done: score={result.match_score}/100 | "
            f"matched={len(result.matched_skills)} | "
            f"partial={len(result.partial_skills)} | "
            f"missing={len(result.missing_skills)}"
        )

        step = (
            f"SKILL INTELLIGENCE → score={result.match_score}/100, "
            f"matched={len(result.matched_skills)}, "
            f"partial={len(result.partial_skills)}, "
            f"missing={len(result.missing_skills)}"
        )
        if tools_called:
            step += f" (tools used: {', '.join(tools_called)})"

        return {
            "skill_match": result.model_dump(),
            "agent_steps": [step],
        }

    except Exception as e:
        logger.error(f"[SKILL INTELLIGENCE] Failed: {e}", exc_info=True)
        return {
            "skill_match": {},
            "agent_steps": [f"SKILL INTELLIGENCE → failed: {e}"],
            "errors":      [f"Skill Intelligence error: {e}"],
        }
