"""
agents/resume_supervisor.py — Resume Supervisor (Orchestrator)

The supervisor runs after EVERY agent completes.
It reads state and decides which agent runs next.

Waterfall execution order:
    1. resume_parser_agent         → fills parsed_resume
    2. skill_intelligence_agent    → fills skill_match
    3. project_assessment_agent    → fills project_assessment
    4. experience_validation_agent → fills experience_validation
    5. ranking_agent               → fills final_ranking
    6. END                         → pipeline complete
"""

import logging
from typing import Literal

from core.resume_config import ResumeScreeningState, ResumeAgentNames

logger = logging.getLogger(__name__)


# =============================================================================
# SUPERVISOR NODE
# =============================================================================

def resume_supervisor_node(state: ResumeScreeningState) -> dict:
    """
    Reads the current state and decides which agent runs next.

    Pure routing logic — no LLM call.
    Waterfall: checks which output fields are still empty and routes to the
    first unfinished agent.  Error guard prevents infinite loops when an agent
    fails and leaves its output field empty.

    Args:
        state: the full shared resume screening state

    Returns:
        dict with next_agent set to the node that should run next
    """
    logger.info("[RESUME SUPERVISOR] Evaluating pipeline progress...")

    has_parsed_resume         = bool(state.get("parsed_resume"))
    has_skill_match           = bool(state.get("skill_match"))
    has_project_assessment    = bool(state.get("project_assessment"))
    has_experience_validation = bool(state.get("experience_validation"))
    has_final_ranking         = bool(state.get("final_ranking"))
    has_errors                = bool(state.get("errors"))

    logger.info(
        f"[RESUME SUPERVISOR] parsed_resume={has_parsed_resume} | "
        f"skill_match={has_skill_match} | "
        f"project_assessment={has_project_assessment} | "
        f"experience_validation={has_experience_validation} | "
        f"final_ranking={has_final_ranking} | "
        f"errors={has_errors}"
    )

    # ── Hard safety counter ───────────────────────────────────────────────────
    steps = state.get("agent_steps", [])
    supervisor_calls = sum(1 for s in steps if s.startswith("SUPERVISOR →"))
    if supervisor_calls >= 10:
        logger.error("[RESUME SUPERVISOR] Safety abort — pipeline exceeded 10 supervisor calls")
        return {
            "next_agent":  ResumeAgentNames.END,
            "agent_steps": ["SUPERVISOR → END: Safety abort — pipeline exceeded maximum steps"],
        }

    # ── Loop detection via agent_steps ───────────────────────────────────────
    steps_str = " ".join(steps)
    pa_ran = "PROJECT ASSESSMENT" in steps_str
    ev_ran = "EXPERIENCE VALIDATION" in steps_str
    fr_ran = "FINAL RANKING" in steps_str

    # ── Waterfall routing ─────────────────────────────────────────────────────
    # Stage 1 — Resume Parser
    if not has_parsed_resume and not has_errors:
        next_agent = ResumeAgentNames.RESUME_PARSER
        msg        = "No parsed resume yet → routing to Resume Parser Agent"

    elif not has_parsed_resume and has_errors:
        next_agent = ResumeAgentNames.END
        msg        = "Parser failed with errors → aborting to END"

    # Stage 2 — Skill Intelligence
    elif has_parsed_resume and not has_skill_match and not has_errors:
        next_agent = ResumeAgentNames.SKILL_INTELLIGENCE
        msg        = "Resume parsed → routing to Skill Intelligence Agent"

    elif has_parsed_resume and not has_skill_match and has_errors:
        next_agent = ResumeAgentNames.END
        msg        = "Skill matching failed with errors → aborting to END"

    # Stage 3 — Project Assessment
    elif has_parsed_resume and has_skill_match and not has_project_assessment:
        if pa_ran:
            next_agent = ResumeAgentNames.END
            msg        = "Project Assessment already ran but produced no result → aborting"
        else:
            next_agent = ResumeAgentNames.PROJECT_ASSESSMENT
            msg        = "Skill match done → routing to Project Assessment Agent"

    # Stage 4 — Experience Validation
    elif has_parsed_resume and has_skill_match and has_project_assessment and not has_experience_validation:
        if ev_ran:
            next_agent = ResumeAgentNames.END
            msg        = "Experience Validation already ran but produced no result → aborting"
        else:
            next_agent = ResumeAgentNames.EXPERIENCE_VALIDATOR
            msg        = "Project assessment done → routing to Experience Validation Agent"

    # Stage 5 — Final Ranking
    elif has_parsed_resume and has_skill_match and has_project_assessment and has_experience_validation and not has_final_ranking:
        if fr_ran:
            next_agent = ResumeAgentNames.END
            msg        = "Final Ranking already ran but produced no result → aborting"
        else:
            next_agent = ResumeAgentNames.FINAL_RANKER
            msg        = "Experience validated → routing to Final Ranking Agent"

    # Stage 6 — Question Generator
    elif has_parsed_resume and has_skill_match and has_project_assessment and has_experience_validation and has_final_ranking:
        question_types     = state.get("question_types", [])
        questions          = state.get("questions", {})
        hitl_action        = state.get("hitl_action", "")
        modification_count = state.get("modification_count", 0)
        recommendation     = state.get("final_ranking", {}).get("recommendation", "")

        if not question_types:
            next_agent = ResumeAgentNames.END
            msg        = "No question types selected → skipping question generation"

        elif recommendation == "Reject":
            next_agent = ResumeAgentNames.END
            msg        = "Candidate rejected → skipping question generation"

        elif hitl_action in ("accept", "reject"):
            next_agent = ResumeAgentNames.END
            msg        = f"HITL decision '{hitl_action}' received → pipeline done"

        elif hitl_action == "modify" and modification_count >= 3:
            next_agent = ResumeAgentNames.END
            msg        = "Max modification loops (3) reached → using last generated questions"

        elif hitl_action == "modify":
            next_agent = ResumeAgentNames.QUESTION_GENERATOR
            msg        = f"Modification requested (loop {modification_count}) → re-routing to Question Generator"

        elif not questions:
            next_agent = ResumeAgentNames.QUESTION_GENERATOR
            msg        = "Final ranking done → routing to Question Generator Agent"

        else:
            next_agent = ResumeAgentNames.END
            msg        = "All stages complete → pipeline done"

    # All stages complete
    else:
        next_agent = ResumeAgentNames.END
        msg        = "All agents complete → pipeline done"

    logger.info(f"[RESUME SUPERVISOR] {msg}")

    return {
        "next_agent":  next_agent,
        "agent_steps": [f"SUPERVISOR → {next_agent}: {msg}"],
    }


# =============================================================================
# CONDITIONAL ROUTER
# =============================================================================

def route_resume_agent(
    state: ResumeScreeningState,
) -> Literal["resume_parser_agent", "skill_intelligence_agent", "project_assessment_agent", "experience_validation_agent", "ranking_agent", "question_generator_agent", "__end__"]:
    """
    Called by LangGraph after every supervisor node to decide which edge to follow.

    This is NOT a node — it is the routing function passed to add_conditional_edges().
    Reads next_agent from state and returns the matching node name string.

    Returns:
        Exact node name string, or "__end__" to terminate the graph.
    """
    next_agent = state.get("next_agent", ResumeAgentNames.END)

    if next_agent == ResumeAgentNames.END:
        return "__end__"

    return next_agent
