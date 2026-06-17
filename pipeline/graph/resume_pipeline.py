"""
graph/resume_pipeline.py — LangGraph Resume Screening Pipeline

Wires all resume agents into an executable graph.

Graph topology (Phase 3 — full pipeline + Question Generator):

    START → Supervisor → Resume Parser → Supervisor
                      → Skill Intelligence → Supervisor
                      → Project Assessment → Supervisor
                      → Experience Validation → Supervisor
                      → Final Ranking → Supervisor
                      → Question Generator → interrupt() → Supervisor
                      → END

HITL (Human-in-the-Loop):
    The Question Generator agent calls interrupt() after generating questions.
    graph.invoke() returns with "__interrupt__" in the result.
    The UI calls resume_question_generation(action, instruction, thread_id) to continue.

Module-level singleton:
    _CHECKPOINTER and _GRAPH_INSTANCE are created once per Python process.
    Streamlit preserves module globals between reruns (Python module cache).
    This ensures the same checkpointer is used across the initial invoke and any
    HITL resume invoke — required for interrupt/resume to work correctly.
"""

import logging

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from core.resume_config import ResumeScreeningState, ResumeAgentNames
from agents.resume_supervisor import resume_supervisor_node, route_resume_agent
from agents.resume_parser_agent import resume_parser_agent_node
from agents.skill_intelligence_agent import skill_intelligence_agent_node
from agents.project_assessment_agent import project_assessment_agent_node
from agents.experience_validation_agent import experience_validation_agent_node
from agents.ranking_agent import ranking_agent_node
from agents.question_generator_agent import question_generator_agent_node

logger = logging.getLogger(__name__)

# Module-level singleton — MemorySaver keeps checkpoint state alive between
# Streamlit reruns (Python's module cache preserves module globals).
_CHECKPOINTER    = MemorySaver()
_GRAPH_INSTANCE  = None


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def build_resume_screening_graph():
    """
    Construct and compile the resume screening LangGraph pipeline.
    Compiled with MemorySaver to support HITL interrupt/resume.

    Returns:
        A compiled graph ready to run with .invoke() or .stream()
    """
    logger.info("[RESUME GRAPH] Building graph...")

    graph = StateGraph(ResumeScreeningState)

    # --- Nodes ---
    graph.add_node(ResumeAgentNames.SUPERVISOR,           resume_supervisor_node)
    graph.add_node(ResumeAgentNames.RESUME_PARSER,        resume_parser_agent_node)
    graph.add_node(ResumeAgentNames.SKILL_INTELLIGENCE,   skill_intelligence_agent_node)
    graph.add_node(ResumeAgentNames.PROJECT_ASSESSMENT,   project_assessment_agent_node)
    graph.add_node(ResumeAgentNames.EXPERIENCE_VALIDATOR, experience_validation_agent_node)
    graph.add_node(ResumeAgentNames.FINAL_RANKER,         ranking_agent_node)
    graph.add_node(ResumeAgentNames.QUESTION_GENERATOR,   question_generator_agent_node)

    # --- Entry point ---
    graph.add_edge(START, ResumeAgentNames.SUPERVISOR)

    # --- Return edges: every specialist agent → supervisor ---
    graph.add_edge(ResumeAgentNames.RESUME_PARSER,        ResumeAgentNames.SUPERVISOR)
    graph.add_edge(ResumeAgentNames.SKILL_INTELLIGENCE,   ResumeAgentNames.SUPERVISOR)
    graph.add_edge(ResumeAgentNames.PROJECT_ASSESSMENT,   ResumeAgentNames.SUPERVISOR)
    graph.add_edge(ResumeAgentNames.EXPERIENCE_VALIDATOR, ResumeAgentNames.SUPERVISOR)
    graph.add_edge(ResumeAgentNames.FINAL_RANKER,         ResumeAgentNames.SUPERVISOR)
    graph.add_edge(ResumeAgentNames.QUESTION_GENERATOR,   ResumeAgentNames.SUPERVISOR)

    # --- Conditional edges: supervisor → next agent or END ---
    graph.add_conditional_edges(
        ResumeAgentNames.SUPERVISOR,
        route_resume_agent,
        {
            ResumeAgentNames.RESUME_PARSER:        ResumeAgentNames.RESUME_PARSER,
            ResumeAgentNames.SKILL_INTELLIGENCE:   ResumeAgentNames.SKILL_INTELLIGENCE,
            ResumeAgentNames.PROJECT_ASSESSMENT:   ResumeAgentNames.PROJECT_ASSESSMENT,
            ResumeAgentNames.EXPERIENCE_VALIDATOR: ResumeAgentNames.EXPERIENCE_VALIDATOR,
            ResumeAgentNames.FINAL_RANKER:         ResumeAgentNames.FINAL_RANKER,
            ResumeAgentNames.QUESTION_GENERATOR:   ResumeAgentNames.QUESTION_GENERATOR,
            "__end__":                             END,
        },
    )

    compiled = graph.compile(checkpointer=_CHECKPOINTER)
    logger.info("[RESUME GRAPH] Graph compiled successfully")
    return compiled


def get_compiled_graph():
    """Return the module-level graph singleton (builds once, reused across calls)."""
    global _GRAPH_INSTANCE
    if _GRAPH_INSTANCE is None:
        _GRAPH_INSTANCE = build_resume_screening_graph()
    return _GRAPH_INSTANCE


# =============================================================================
# PIPELINE RUNNER — synchronous
# =============================================================================

def run_resume_screening(
    resume_text: str,
    jd_text: str,
    question_types: list = None,
    thread_id: str = None,
    auto_accept: bool = False,
) -> dict:
    """
    Run the full resume screening pipeline synchronously.

    If question_types is non-empty and thread_id is provided, the graph may pause
    at interrupt() for HITL. Check result.get("__interrupt__") to detect this.
    Use resume_question_generation() to continue after the user reviews questions.

    Args:
        resume_text:    raw text extracted from the resume file
        jd_text:        the full job description text to screen against
        question_types: list of types to generate, e.g. ["aptitude", "coding", "interview"]
                        Pass [] or None to skip question generation entirely.
        thread_id:      unique ID for this pipeline run (required for HITL resume)
        auto_accept:    if True, automatically accept any HITL interrupt without pausing
                        (used by file-upload and API flows that cannot do interactive review)

    Returns:
        Final state dict, or interrupted state dict if HITL paused the graph.
    """
    logger.info("[RESUME PIPELINE] Starting resume screening...")

    graph = get_compiled_graph()

    initial_state = {
        # Inputs
        "resume_text":             resume_text,
        "jd_text":                 jd_text,
        # Agent outputs (all empty — filled by agents as pipeline runs)
        "parsed_resume":           {},
        "skill_match":             {},
        "project_assessment":      {},
        "experience_validation":   {},
        "final_ranking":           {},
        # Question generation
        "question_types":          question_types or [],
        "questions":               {},
        "hitl_action":             "",
        "modification_instruction": "",
        "modification_count":      0,
        # Supervisor control
        "next_agent":              "",
        "screening_complete":      False,
        # Audit trail
        "agent_steps":             [],
        "errors":                  [],
        # Required by MessagesState base class
        "messages":                [],
    }

    config = {
        "configurable": {"thread_id": thread_id or "default"},
        "recursion_limit": 30,
    }

    result = graph.invoke(initial_state, config=config)

    if auto_accept:
        while result.get("__interrupt__"):
            logger.info("[RESUME PIPELINE] Auto-accepting HITL interrupt")
            result = graph.invoke(
                Command(resume={"action": "accept", "instruction": ""}),
                config=config,
            )

    logger.info(
        f"[RESUME PIPELINE] Complete. "
        f"Candidate: {result.get('parsed_resume', {}).get('name', 'Unknown')}"
    )
    return result


def resume_question_generation(
    action: str,
    instruction: str,
    thread_id: str,
) -> dict:
    """
    Resume a paused graph after HITL review of generated questions.

    Args:
        action:      "accept", "reject", or "modify"
        instruction: user's modification text (only meaningful when action == "modify")
        thread_id:   must match the thread_id used in the original run_resume_screening() call

    Returns:
        Final state dict, or interrupted state again if action was "modify" and
        the graph paused for another review (check result.get("__interrupt__") again).
    """
    logger.info(f"[RESUME PIPELINE] Resuming with HITL action: {action}")

    graph = get_compiled_graph()
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 30,
    }

    result = graph.invoke(
        Command(resume={"action": action, "instruction": instruction}),
        config=config,
    )
    logger.info(f"[RESUME PIPELINE] Resumed. hitl_action={result.get('hitl_action', '?')}")
    return result


# =============================================================================
# PIPELINE RUNNER — streaming
# =============================================================================

def stream_resume_screening(resume_text: str, jd_text: str):
    """
    Stream pipeline results node-by-node.

    Yields:
        dict: {node_name: partial_state_update} for each completed node
    """
    logger.info("[RESUME PIPELINE STREAM] Starting...")

    graph = get_compiled_graph()

    initial_state = {
        "resume_text":             resume_text,
        "jd_text":                 jd_text,
        "parsed_resume":           {},
        "skill_match":             {},
        "project_assessment":      {},
        "experience_validation":   {},
        "final_ranking":           {},
        "question_types":          [],
        "questions":               {},
        "hitl_action":             "",
        "modification_instruction": "",
        "modification_count":      0,
        "next_agent":              "",
        "screening_complete":      False,
        "agent_steps":             [],
        "errors":                  [],
        "messages":                [],
    }

    for chunk in graph.stream(initial_state):
        yield chunk
