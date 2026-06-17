# Question Generator Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Question Generator Agent (7th in pipeline) that generates aptitude, coding, and interview questions for shortlisted candidates, with a Human-in-the-Loop review step (accept / reject / modify) before finalising.

**Architecture:** One new specialist agent (`question_generator_agent`) added after Final Ranking. It uses LangGraph `interrupt()` to pause execution and hand control to the Streamlit UI for human review. A module-level `MemorySaver` singleton enables stateful graph resumption via `thread_id`.

**Tech Stack:** LangGraph (`interrupt`, `Command`, `MemorySaver`), LangChain OpenAI, Pydantic, Streamlit, FastAPI

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `pipeline/core/question_config.py` | **Create** | Pydantic schemas for all 3 question types |
| `pipeline/core/resume_config.py` | **Modify** | Add 5 HITL state fields + `QUESTION_GENERATOR` agent name |
| `pipeline/agents/question_generator_agent.py` | **Create** | Two-step LLM generation + `interrupt()` HITL |
| `pipeline/agents/resume_supervisor.py` | **Modify** | Stage 6 routing + updated `route_resume_agent` return type |
| `pipeline/graph/resume_pipeline.py` | **Modify** | New node, `MemorySaver` singleton, `resume_question_generation()` helper |
| `pipeline/api/server.py` | **Modify** | `question_types` on request, `questions` on response, auto-accept mode |
| `pipeline/ui/resume_dashboard.py` | **Modify** | Question type checkboxes, HITL panel, Questions tab, download button |

---

## Task 1: Pydantic Schemas for Question Types

**Files:**
- Create: `pipeline/core/question_config.py`

- [ ] **Step 1: Create `question_config.py`**

```python
"""
core/question_config.py — Pydantic schemas for the Question Generator Agent
"""

from pydantic import BaseModel, Field


class AptitudeQuestion(BaseModel):
    question: str = Field(description="The aptitude question text")
    options:  list[str] = Field(description="Exactly 4 answer options")
    answer:   str = Field(description="The correct option text (must match one of the options exactly)")


class CodingQuestion(BaseModel):
    title:      str = Field(description="Short title of the coding problem")
    problem:    str = Field(description="Full problem statement")
    example:    str = Field(description="Input/output example showing expected behaviour")
    difficulty: str = Field(description="One of: 'Easy', 'Medium', 'Hard'")


class InterviewQuestion(BaseModel):
    question:   str = Field(description="The interview question to ask the candidate")
    listen_for: str = Field(description="Interviewer guide — what a strong answer looks like")


class GeneratedQuestions(BaseModel):
    aptitude:  list[AptitudeQuestion]  = Field(default=[], description="Empty if aptitude not selected")
    coding:    list[CodingQuestion]    = Field(default=[], description="Empty if coding not selected")
    interview: list[InterviewQuestion] = Field(default=[], description="Empty if interview not selected")
```

- [ ] **Step 2: Verify the file is importable**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "from core.question_config import GeneratedQuestions; print('OK', GeneratedQuestions.model_fields.keys())"
```

Expected output: `OK dict_keys(['aptitude', 'coding', 'interview'])`

- [ ] **Step 3: Commit**

```bash
git add pipeline/core/question_config.py
git commit -m "feat: add Pydantic schemas for question generator agent (AptitudeQuestion, CodingQuestion, InterviewQuestion, GeneratedQuestions)"
```

---

## Task 2: State Fields and Agent Name

**Files:**
- Modify: `pipeline/core/resume_config.py`

- [ ] **Step 1: Add `QUESTION_GENERATOR` to `ResumeAgentNames`**

In `resume_config.py`, find the `ResumeAgentNames` class (line ~237) and add one line:

```python
class ResumeAgentNames:
    SUPERVISOR            = "resume_supervisor"
    RESUME_PARSER         = "resume_parser_agent"
    SKILL_INTELLIGENCE    = "skill_intelligence_agent"
    PROJECT_ASSESSMENT    = "project_assessment_agent"
    EXPERIENCE_VALIDATOR  = "experience_validation_agent"
    FINAL_RANKER          = "ranking_agent"
    QUESTION_GENERATOR    = "question_generator_agent"   # ← ADD THIS LINE
    END                   = "END"
```

- [ ] **Step 2: Add 5 new state fields to `ResumeScreeningState`**

In `resume_config.py`, after the `--- Agent 6 output ---` block (after `final_ranking: dict[str, Any]`), add:

```python
    # --- Agent 7 output + HITL control ---
    question_types:            list[str]        # ["aptitude", "coding", "interview"] — set before graph.invoke()
    questions:                 dict[str, Any]   # GeneratedQuestions serialised to dict; {} until generated
    hitl_action:               str              # "accept" | "reject" | "modify" | "" — set by agent after interrupt
    modification_instruction:  str              # user's feedback when hitl_action == "modify"
    modification_count:        int              # how many modify loops have run (max 3)
```

- [ ] **Step 3: Verify import still works**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "from core.resume_config import ResumeScreeningState, ResumeAgentNames; print('OK', ResumeAgentNames.QUESTION_GENERATOR)"
```

Expected: `OK question_generator_agent`

- [ ] **Step 4: Commit**

```bash
git add pipeline/core/resume_config.py
git commit -m "feat: add question_types, questions, hitl_action, modification_instruction, modification_count to ResumeScreeningState"
```

---

## Task 3: Question Generator Agent

**Files:**
- Create: `pipeline/agents/question_generator_agent.py`

- [ ] **Step 1: Create the agent file**

```python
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
    - "accept"  → questions finalised, return them in state
    - "reject"  → questions discarded, return empty dict
    - "modify"  → regenerate using modification_instruction, then interrupt() again
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from core.resume_config import ResumeScreeningState
from core.question_config import GeneratedQuestions
from core.config import settings

logger = logging.getLogger(__name__)


# =============================================================================
# PROMPTS
# =============================================================================

_APTITUDE_CODING_SYSTEM_PROMPT = """You are a technical recruitment specialist creating assessment questions for a job role.

Generate questions ONLY for the types requested. Base all questions strictly on the Job Description provided.

For APTITUDE questions:
  - Create MCQ questions with exactly 4 options each
  - Cover: logical reasoning, domain tradeoffs, and role-specific decision making derived from the JD
  - Each question must have a clear single correct answer
  - Difficulty: mix of easy, medium, and hard
  - Do NOT generate trivial general-knowledge questions — every question must be relevant to the role

For CODING questions:
  - Base problems on the JD's required tech stack and responsibilities
  - Include: problem title, full problem statement, one concrete input/output example, and difficulty tag
  - Difficulty tags: "Easy" (basic implementation), "Medium" (problem-solving), "Hard" (system design or optimization)
  - Problems should reflect skills the JD requires

Write questions naturally and thoroughly. The number of questions is up to you — generate as many as you judge to be useful for a screening round."""


_INTERVIEW_SYSTEM_PROMPT = """You are a senior technical interviewer creating personalised interview questions for a specific candidate.

You have the candidate's resume, their projects, and the job description. Your task: generate interview questions that are tailored to THIS candidate — not generic questions, not copied from the JD.

For INTERVIEW questions:
  - Probe the candidate's actual projects: ask about design decisions, trade-offs, what they'd change
  - Probe skill gaps: if the JD requires something the candidate doesn't have, ask how they'd learn it
  - Ask about career transition if relevant (e.g., moving from backend to ML)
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

    question_types         = state.get("question_types", [])
    hitl_action            = state.get("hitl_action", "")
    modification_count     = state.get("modification_count", 0)
    modification_instr     = state.get("modification_instruction", "")
    prev_questions         = state.get("questions", {})
    resume_text            = state.get("resume_text", "")
    jd_text                = state.get("jd_text", "")
    parsed_resume          = state.get("parsed_resume", {})
    skill_match            = state.get("skill_match", {})

    candidate = parsed_resume.get("name", "Candidate")
    is_modify = (hitl_action == "modify")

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

    # ── Resume: apply user's decision ────────────────────────────────────────
    action      = user_decision.get("action", "accept")
    instruction = user_decision.get("instruction", "")
    new_count   = modification_count + (1 if action == "modify" else 0)

    if action == "reject":
        logger.info("[QUESTION GENERATOR] User rejected questions")
        return {
            "questions":              {},
            "hitl_action":            "reject",
            "modification_count":     new_count,
            "modification_instruction": "",
            "agent_steps": [f"QUESTION GENERATOR → HITL rejected by user"],
        }

    logger.info(f"[QUESTION GENERATOR] User decision: {action}")
    return {
        "questions":              generated_dict if action == "accept" else generated_dict,
        "hitl_action":            action,
        "modification_instruction": instruction,
        "modification_count":     new_count,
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
    question_types: list[str],
    jd_text: str,
    resume_text: str,
    parsed_resume: dict,
    skill_match: dict,
    is_modify: bool,
    modification_instruction: str,
    prev_questions: dict,
) -> GeneratedQuestions:
    """Two-step generation: free text then structured extraction."""

    aptitude_needed = "aptitude" in question_types
    coding_needed   = "coding"   in question_types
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
        # Both JD-based and resume-based types requested — include all context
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
        human_content = (
            f"{modify_prefix}"
            f"Generate these question types: {', '.join(types_requested)}\n\n"
            f"=== JOB DESCRIPTION ===\n{jd_text}\n"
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

    # Zero out types that were not requested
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
```

- [ ] **Step 2: Verify the agent is importable**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "from agents.question_generator_agent import question_generator_agent_node; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add pipeline/agents/question_generator_agent.py
git commit -m "feat: add question_generator_agent with interrupt() HITL and two-step LLM generation"
```

---

## Task 4: Supervisor Stage 6 Routing

**Files:**
- Modify: `pipeline/agents/resume_supervisor.py`

- [ ] **Step 1: Update `resume_supervisor_node` — add Stage 6 block**

In `resume_supervisor.py`, find the `# All stages complete` block at the end of the waterfall (currently at line ~123).
Replace it with:

```python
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

    # All stages complete (no question types in state — old pipeline runs)
    else:
        next_agent = ResumeAgentNames.END
        msg        = "All agents complete → pipeline done"
```

- [ ] **Step 2: Update `route_resume_agent` return type annotation**

In `resume_supervisor.py`, find the `route_resume_agent` function. Update its return type `Literal[...]` to include `"question_generator_agent"`:

```python
def route_resume_agent(
    state: ResumeScreeningState,
) -> Literal[
    "resume_parser_agent",
    "skill_intelligence_agent",
    "project_assessment_agent",
    "experience_validation_agent",
    "ranking_agent",
    "question_generator_agent",
    "__end__",
]:
```

- [ ] **Step 3: Verify syntax**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "from agents.resume_supervisor import resume_supervisor_node, route_resume_agent; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add pipeline/agents/resume_supervisor.py
git commit -m "feat: add supervisor Stage 6 routing for question generator agent with HITL loop detection"
```

---

## Task 5: Pipeline Graph — New Node + MemorySaver Singleton

**Files:**
- Modify: `pipeline/graph/resume_pipeline.py`

- [ ] **Step 1: Add imports**

At the top of `resume_pipeline.py`, add these imports after the existing ones:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from agents.question_generator_agent import question_generator_agent_node
```

- [ ] **Step 2: Add a module-level checkpointer and graph singleton**

After the `logger = logging.getLogger(__name__)` line, add:

```python
# Module-level singleton — MemorySaver keeps checkpoint state alive between
# Streamlit reruns (Python's module cache preserves module globals).
_CHECKPOINTER = MemorySaver()
_GRAPH_INSTANCE = None
```

- [ ] **Step 3: Update `build_resume_screening_graph()` — add new node, edge, and checkpointer**

Replace the existing `build_resume_screening_graph()` function body:

```python
def build_resume_screening_graph():
    """
    Construct and compile the resume screening LangGraph pipeline.
    Compiled with MemorySaver to support HITL interrupt/resume.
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
```

- [ ] **Step 4: Add `get_compiled_graph()` helper**

After `build_resume_screening_graph()`, add:

```python
def get_compiled_graph():
    """Return the module-level graph singleton (builds once, reused across calls)."""
    global _GRAPH_INSTANCE
    if _GRAPH_INSTANCE is None:
        _GRAPH_INSTANCE = build_resume_screening_graph()
    return _GRAPH_INSTANCE
```

- [ ] **Step 5: Update `run_resume_screening()` to accept `question_types` and `thread_id`**

Replace the existing `run_resume_screening` function:

```python
def run_resume_screening(
    resume_text: str,
    jd_text: str,
    question_types: list[str] | None = None,
    thread_id: str | None = None,
) -> dict:
    """
    Run the full resume screening pipeline synchronously.

    If question_types is provided and thread_id is given, the graph may pause
    at interrupt() for HITL. The caller checks result.get("__interrupt__") to
    detect this. Use resume_question_generation() to continue.

    Args:
        resume_text:    raw text extracted from the resume file
        jd_text:        the full job description text
        question_types: list of types to generate, e.g. ["aptitude", "coding", "interview"]
                        Pass [] or None to skip question generation entirely.
        thread_id:      unique ID for this pipeline run (required for HITL resume)

    Returns:
        Final state dict, or interrupted state if HITL paused the graph.
    """
    logger.info("[RESUME PIPELINE] Starting resume screening...")

    graph = get_compiled_graph()

    initial_state = {
        "resume_text":             resume_text,
        "jd_text":                 jd_text,
        "parsed_resume":           {},
        "skill_match":             {},
        "project_assessment":      {},
        "experience_validation":   {},
        "final_ranking":           {},
        "question_types":          question_types or [],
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

    config = {
        "configurable": {"thread_id": thread_id or "default"},
        "recursion_limit": 30,
    }

    result = graph.invoke(initial_state, config=config)
    logger.info(
        f"[RESUME PIPELINE] Complete. "
        f"Candidate: {result.get('parsed_resume', {}).get('name', 'Unknown')}"
    )
    return result
```

- [ ] **Step 6: Add `resume_question_generation()` for HITL resume**

After `run_resume_screening`, add:

```python
def resume_question_generation(
    action: str,
    instruction: str,
    thread_id: str,
) -> dict:
    """
    Resume a paused graph after HITL review.

    Args:
        action:      "accept", "reject", or "modify"
        instruction: user's modification text (only used when action == "modify")
        thread_id:   must match the thread_id used in the original run_resume_screening() call

    Returns:
        Final state dict, or interrupted state again (if action was "modify" and
        max loops not yet reached — check result.get("__interrupt__") again).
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
```

- [ ] **Step 7: Update `stream_resume_screening` initial state**

In `stream_resume_screening`, add the 5 new fields to `initial_state` (same defaults as above):

```python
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
```

- [ ] **Step 8: Verify the pipeline builds**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "from graph.resume_pipeline import get_compiled_graph; g = get_compiled_graph(); print('OK nodes:', list(g.nodes.keys()))"
```

Expected output includes: `question_generator_agent`

- [ ] **Step 9: Commit**

```bash
git add pipeline/graph/resume_pipeline.py
git commit -m "feat: add question_generator_agent node, MemorySaver singleton, resume_question_generation() HITL helper"
```

---

## Task 6: API Updates

**Files:**
- Modify: `pipeline/api/server.py`

- [ ] **Step 1: Add `question_types` to `ScreenRequest`**

Find the `ScreenRequest` model and add one field:

```python
class ScreenRequest(BaseModel):
    resume_text:    str       = Field(..., description="Raw resume text to screen")
    jd_text:        str       = Field(..., description="Job description text to screen against")
    question_types: list[str] = Field(default=[], description="Question types to generate: 'aptitude', 'coding', 'interview'. API auto-accepts (no HITL).")
```

- [ ] **Step 2: Add `questions` to `ScreenResponse`**

Find the `ScreenResponse` model and add one field:

```python
class ScreenResponse(BaseModel):
    status:                str
    timestamp:             str
    execution_time_s:      float
    parsed_resume:         Optional[dict]
    skill_match:           Optional[dict]
    project_assessment:    Optional[dict]
    experience_validation: Optional[dict]
    final_ranking:         Optional[dict]
    questions:             Optional[dict]    # ← ADD THIS
    agent_steps:           list[str]
    errors:                list[str]
```

- [ ] **Step 3: Update `POST /screen` to pass `question_types` and auto-accept HITL**

Add `import uuid` at the top of `server.py` (near the existing imports).

Replace the `screen_resume` function body:

```python
@app.post("/screen", response_model=ScreenResponse, tags=["Screening"])
async def screen_resume(req: ScreenRequest):
    """
    Screen a resume against a job description.
    If question_types is provided, questions are auto-generated and auto-accepted (no HITL).
    """
    logger.info("[API] POST /screen")
    start = time.time()

    try:
        thread_id = str(uuid.uuid4())
        state = run_resume_screening(req.resume_text, req.jd_text, req.question_types, thread_id)

        # Auto-accept HITL if graph paused for questions
        from graph.resume_pipeline import resume_question_generation
        while state.get("__interrupt__"):
            logger.info("[API] Auto-accepting HITL interrupt")
            state = resume_question_generation("accept", "", thread_id)

        return ScreenResponse(
            status                = "success",
            timestamp             = datetime.now().isoformat(),
            execution_time_s      = round(time.time() - start, 2),
            parsed_resume         = state.get("parsed_resume"),
            skill_match           = state.get("skill_match"),
            project_assessment    = state.get("project_assessment"),
            experience_validation = state.get("experience_validation"),
            final_ranking         = state.get("final_ranking"),
            questions             = state.get("questions") or None,
            agent_steps           = state.get("agent_steps", []),
            errors                = state.get("errors", []),
        )
    except Exception as e:
        logger.error(f"[API] /screen failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 4: Update `POST /screen/upload` similarly**

In `screen_resume_upload`, after `state = run_resume_screening(resume_text, jd_text)`:

Replace:
```python
        state = run_resume_screening(resume_text, jd_text)
```
With:
```python
        thread_id = str(uuid.uuid4())
        state = run_resume_screening(resume_text, jd_text, [], thread_id)
```

And update its `return` to include `questions=state.get("questions") or None`.

- [ ] **Step 5: Verify the API server starts without import errors**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "import api.server; print('OK')"
```

Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git add pipeline/api/server.py
git commit -m "feat: add question_types to API request, questions to API response, auto-accept HITL in REST mode"
```

---

## Task 7: Streamlit UI — Checkboxes, HITL Panel, Questions Tab

**Files:**
- Modify: `pipeline/ui/resume_dashboard.py`

This is the largest change. Make each sub-step atomically.

### 7a — Session state + imports

- [ ] **Step 1: Add new session state keys and imports**

At the top of `resume_dashboard.py`, find the existing session state initialization block (around line 39) and add:

```python
if "results"              not in st.session_state: st.session_state["results"]              = {}
if "batch_results"        not in st.session_state: st.session_state["batch_results"]        = []
if "settings_show_key"    not in st.session_state: st.session_state["settings_show_key"]    = False
# ── NEW ──────────────────────────────────────────────────────────────────────
if "hitl_pending"         not in st.session_state: st.session_state["hitl_pending"]         = False
if "hitl_questions"       not in st.session_state: st.session_state["hitl_questions"]        = {}
if "hitl_thread_id"       not in st.session_state: st.session_state["hitl_thread_id"]        = ""
if "hitl_candidate"       not in st.session_state: st.session_state["hitl_candidate"]        = ""
if "hitl_mod_count"       not in st.session_state: st.session_state["hitl_mod_count"]        = 0
if "hitl_partial_state"   not in st.session_state: st.session_state["hitl_partial_state"]    = {}
```

Also add at the top of the file (after existing imports, before `st.set_page_config`):

```python
import uuid
```

### 7b — Question type checkboxes

- [ ] **Step 2: Add checkboxes above the run button**

Find the section `# ─── RUN BUTTON ───` (around line 893). Just BEFORE `st.markdown("<div style='height:6px'></div>", ...)`, add:

```python
# ─────────────────────────────────────────────────────────────────────────────
# QUESTION GENERATION OPTIONS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<div style='background:#1E293B;border:1px solid #334155;border-radius:10px;"
    "padding:0.85rem 1.4rem;margin-bottom:0.6rem'>"
    "<div style='font-size:0.8rem;font-weight:700;color:#94A3B8;text-transform:uppercase;"
    "letter-spacing:0.08em;margin-bottom:0.6rem'>Generate Questions For (optional)</div>"
    "<div style='font-size:0.75rem;color:#475569;margin-bottom:0.5rem'>"
    "Only generated for shortlisted candidates (Hire / Consider / Strong Hire). "
    "You will review questions before they are finalised.</div>"
    "</div>",
    unsafe_allow_html=True,
)

_qcol1, _qcol2, _qcol3 = st.columns(3)
with _qcol1:
    _gen_aptitude  = st.checkbox("Aptitude Questions",  key="gen_aptitude")
with _qcol2:
    _gen_coding    = st.checkbox("Coding Questions",    key="gen_coding")
with _qcol3:
    _gen_interview = st.checkbox("Interview Questions", key="gen_interview")

_selected_question_types = []
if _gen_aptitude:  _selected_question_types.append("aptitude")
if _gen_coding:    _selected_question_types.append("coding")
if _gen_interview: _selected_question_types.append("interview")
```

- [ ] **Step 3: Update `is_ready` and info message**

After creating `_selected_question_types`, the existing `is_ready` stays unchanged (question types are optional). No change needed here.

### 7c — Pipeline execution with HITL support

- [ ] **Step 4: Update the "Paste text" run block to support HITL**

Find the `if run_btn and os.getenv("OPENAI_API_KEY"):` block. In the "Paste text" mode section, replace the existing `run_resume_screening` call:

Replace:
```python
            from graph.resume_pipeline import run_resume_screening
            progress.progress(20, text="Agents running — this takes ~30–60 seconds…")
            start       = time.time()
            final_state = run_resume_screening(resume_text.strip(), jd_text.strip())
            elapsed     = time.time() - start
```

With:
```python
            from graph.resume_pipeline import run_resume_screening
            progress.progress(20, text="Agents running — this takes ~30–60 seconds…")
            start       = time.time()
            thread_id   = str(uuid.uuid4())
            final_state = run_resume_screening(
                resume_text.strip(), jd_text.strip(),
                _selected_question_types, thread_id
            )
            elapsed = time.time() - start
```

Then, after `progress.progress(100, ...)` and the "Pipeline Complete" banner, replace:

```python
            st.session_state["results"]       = final_state
            st.session_state["batch_results"] = []
```

With:

```python
            if final_state.get("__interrupt__"):
                interrupt_val = final_state["__interrupt__"][0].value
                st.session_state["hitl_pending"]       = True
                st.session_state["hitl_questions"]      = interrupt_val.get("questions", {})
                st.session_state["hitl_thread_id"]      = thread_id
                st.session_state["hitl_candidate"]      = interrupt_val.get("candidate", "")
                st.session_state["hitl_mod_count"]      = interrupt_val.get("modification_count", 0)
                st.session_state["hitl_partial_state"]  = final_state
                st.session_state["results"]             = {}
                st.session_state["batch_results"]       = []
            else:
                st.session_state["hitl_pending"]  = False
                st.session_state["results"]       = final_state
                st.session_state["batch_results"] = []
```

### 7d — HITL review panel

- [ ] **Step 5: Add the `_show_hitl_panel()` function**

Before `_show_parsed_result`, add this new function (anywhere in the section renderers block):

```python
def _show_questions_preview(questions: dict, question_types: list):
    """Expandable preview of generated questions for HITL review."""
    if "aptitude" in question_types and questions.get("aptitude"):
        with st.expander(f"Aptitude Questions ({len(questions['aptitude'])})"):
            for i, q in enumerate(questions["aptitude"], 1):
                st.markdown(f"**Q{i}.** {q.get('question', '')}")
                for opt in q.get("options", []):
                    st.markdown(f"- {opt}")
                st.markdown(
                    f"<span style='color:#4ADE80;font-size:0.82rem'>✓ Answer: {q.get('answer', '')}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")

    if "coding" in question_types and questions.get("coding"):
        with st.expander(f"Coding Questions ({len(questions['coding'])})"):
            for i, q in enumerate(questions["coding"], 1):
                diff_colors = {"Easy": "#4ADE80", "Medium": "#FCD34D", "Hard": "#F87171"}
                diff = q.get("difficulty", "Medium")
                dc   = diff_colors.get(diff, "#94A3B8")
                st.markdown(
                    f"**{i}. {q.get('title', '')}** "
                    f"<span style='background:{dc}22;color:{dc};border:1px solid {dc}66;"
                    f"border-radius:999px;padding:1px 10px;font-size:0.76rem'>{diff}</span>",
                    unsafe_allow_html=True,
                )
                st.write(q.get("problem", ""))
                st.code(q.get("example", ""), language="")
                st.markdown("---")

    if "interview" in question_types and questions.get("interview"):
        with st.expander(f"Interview Questions ({len(questions['interview'])})"):
            for i, q in enumerate(questions["interview"], 1):
                st.markdown(f"**Q{i}.** {q.get('question', '')}")
                st.markdown(
                    f"<div class='iblock' style='margin-top:4px'>"
                    f"<span style='color:#64748B;font-size:0.75rem'>LISTEN FOR: </span>"
                    f"{q.get('listen_for', '')}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")
```

- [ ] **Step 6: Add HITL panel rendering**

Just before the `# RESULTS — SINGLE RESUME` section, add:

```python
# ─────────────────────────────────────────────────────────────────────────────
# HITL — QUESTION REVIEW PANEL
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.get("hitl_pending"):
    from graph.resume_pipeline import resume_question_generation
    from langgraph.types import Command  # noqa: F401 — imported to verify availability

    questions   = st.session_state["hitl_questions"]
    thread_id   = st.session_state["hitl_thread_id"]
    candidate   = st.session_state["hitl_candidate"]
    mod_count   = st.session_state["hitl_mod_count"]

    _selected_question_types_display = [
        k for k in ["aptitude", "coding", "interview"]
        if questions.get(k)
    ]

    st.markdown(
        "<div style='border-top:1px solid #334155;margin:1.2rem 0'></div>"
        "<div style='font-size:1.1rem;font-weight:700;color:#F1F5F9;margin-bottom:0.4rem'>"
        "Review Generated Questions</div>"
        f"<div style='font-size:0.82rem;color:#64748B;margin-bottom:1rem'>"
        f"Candidate: <b style='color:#94A3B8'>{candidate}</b> &nbsp;·&nbsp; "
        f"Modification loop: {mod_count}/3</div>",
        unsafe_allow_html=True,
    )

    _show_questions_preview(questions, _selected_question_types_display)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    _ha, _hr, _hm = st.columns([1, 1, 2])

    with _ha:
        if st.button("✓ Accept", key="hitl_accept_btn", type="primary", use_container_width=True):
            with st.spinner("Finalising questions…"):
                final_state = resume_question_generation("accept", "", thread_id)
            st.session_state["results"]       = final_state
            st.session_state["hitl_pending"]  = False
            st.session_state["batch_results"] = []
            st.rerun()

    with _hr:
        if st.button("✗ Reject", key="hitl_reject_btn", use_container_width=True):
            with st.spinner("Rejecting questions…"):
                final_state = resume_question_generation("reject", "", thread_id)
            st.session_state["results"]       = final_state
            st.session_state["hitl_pending"]  = False
            st.session_state["batch_results"] = []
            st.rerun()

    with _hm:
        _mod_instr = st.text_input(
            "Describe changes (e.g. 'Add 2 harder coding questions on system design')",
            key        = "hitl_modify_input",
            label_visibility = "collapsed",
            placeholder = "Describe what to change — then click Modify",
        )
        if st.button("✎ Modify", key="hitl_modify_btn", use_container_width=True,
                     disabled=(not _mod_instr.strip())):
            with st.spinner("Regenerating questions…"):
                new_result = resume_question_generation("modify", _mod_instr.strip(), thread_id)

            if new_result.get("__interrupt__"):
                iv = new_result["__interrupt__"][0].value
                st.session_state["hitl_questions"] = iv.get("questions", {})
                st.session_state["hitl_mod_count"] = iv.get("modification_count", 0)
                st.session_state["hitl_candidate"] = iv.get("candidate", candidate)
                st.rerun()
            else:
                st.session_state["results"]       = new_result
                st.session_state["hitl_pending"]  = False
                st.session_state["batch_results"] = []
                st.rerun()
```

### 7e — Questions tab in results

- [ ] **Step 7: Add `_show_questions_tab()` function**

Add before `_show_parsed_result`:

```python
def _show_questions_tab(state: dict):
    """Render the Questions tab content."""
    questions    = state.get("questions", {})
    hitl_action  = state.get("hitl_action", "")
    question_types = state.get("question_types", [])
    parsed_resume  = state.get("parsed_resume", {})
    candidate_name = parsed_resume.get("name", "candidate")

    if hitl_action == "reject":
        st.info("Questions were not generated for this run — they were rejected during review.")
        return

    if not question_types:
        st.info("No question types were selected for this run.")
        return

    if not questions or questions.get("message"):
        st.warning(questions.get("message", "Questions were not generated."))
        return

    _show_questions_preview(questions, question_types)

    # ── Download button ───────────────────────────────────────────────────────
    md_content = _build_questions_markdown(questions, question_types, candidate_name)
    safe_name  = candidate_name.replace(" ", "_").replace("/", "_")
    st.download_button(
        label     = "Download Questions (.md)",
        data      = md_content,
        file_name = f"questions_{safe_name}.md",
        mime      = "text/markdown",
        key       = f"dl_questions_{safe_name}",
    )


def _build_questions_markdown(questions: dict, question_types: list, candidate_name: str) -> str:
    """Build a Markdown file containing all selected question types."""
    lines = [f"# Interview Questions — {candidate_name}\n\n"]

    if "aptitude" in question_types and questions.get("aptitude"):
        lines.append("## Aptitude Questions\n")
        for i, q in enumerate(questions["aptitude"], 1):
            lines.append(f"### Q{i}. {q.get('question', '')}\n")
            for opt in q.get("options", []):
                lines.append(f"- {opt}")
            lines.append(f"\n**Answer:** {q.get('answer', '')}\n\n")

    if "coding" in question_types and questions.get("coding"):
        lines.append("## Coding Questions\n")
        for i, q in enumerate(questions["coding"], 1):
            lines.append(
                f"### {i}. {q.get('title', '')} "
                f"[{q.get('difficulty', 'Medium')}]\n"
            )
            lines.append(f"{q.get('problem', '')}\n")
            lines.append(f"**Example:**\n```\n{q.get('example', '')}\n```\n\n")

    if "interview" in question_types and questions.get("interview"):
        lines.append("## Interview Questions\n")
        for i, q in enumerate(questions["interview"], 1):
            lines.append(f"### Q{i}. {q.get('question', '')}\n")
            lines.append(f"**Listen For:** {q.get('listen_for', '')}\n\n")

    return "\n".join(lines)
```

- [ ] **Step 8: Add "Questions" tab to `_show_parsed_result`**

In `_show_parsed_result`, find the line that creates tabs (around line 1338):

```python
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Parsed Resume",
        "Skill Match",
        "Project Assessment",
        "Experience",
        "Final Ranking",
        "Agent Steps",
        "Errors & Debug",
    ])
```

Replace with:

```python
    # Determine if Questions tab is relevant for this candidate
    _rec = state.get("final_ranking", {}).get("recommendation", "")
    _show_q_tab = (
        bool(state.get("question_types"))
        and _rec not in ("Reject", "")
    )
    _q_tab_label = "Questions" if _show_q_tab else "Questions (N/A)"

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Parsed Resume",
        "Skill Match",
        "Project Assessment",
        "Experience",
        "Final Ranking",
        "Agent Steps",
        "Errors & Debug",
        _q_tab_label,
    ])
```

Then, after the existing `with tab7:` block, add:

```python
    with tab8:
        if not _show_q_tab:
            st.info("Question generation was not requested for this run, or candidate was rejected.")
        else:
            _show_questions_tab(state)
```

- [ ] **Step 9: Update the header chip to say "7 Agents Active"**

Find in the header:
```python
"    <span class='hdr-chip hdr-chip-green'>⚡ 6 Agents Active</span>"
```

Change to:
```python
"    <span class='hdr-chip hdr-chip-green'>⚡ 7 Agents Active</span>"
```

- [ ] **Step 10: Verify Streamlit syntax (no import errors)**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "
import ast, sys
with open('ui/resume_dashboard.py') as f:
    src = f.read()
ast.parse(src)
print('Syntax OK')
"
```

Expected: `Syntax OK`

- [ ] **Step 11: Commit**

```bash
git add pipeline/ui/resume_dashboard.py
git commit -m "feat: add question type checkboxes, HITL review panel, Questions tab, and download button to Streamlit dashboard"
```

---

## Task 8: Final Integration Commit

- [ ] **Step 1: Run the existing pipeline without questions to verify no regressions**

```bash
cd "C:\Users\infan\Downloads\pipeline 1\pipeline"
python -c "
from graph.resume_pipeline import run_resume_screening
result = run_resume_screening('John Doe — Python developer with 3 years experience', 'We need a Python developer', [], 'test-thread-001')
print('Recommendation:', result.get('final_ranking', {}).get('recommendation', '?'))
print('Questions:', result.get('questions'))
print('HITL:', result.get('hitl_action'))
"
```

Expected: Recommendation printed, `questions = {}`, `hitl_action = ''` (no interrupt since `question_types=[]`).

- [ ] **Step 2: Commit the bug fix changes that were pending from previous session**

```bash
git status
git add pipeline/agents/project_assessment_agent.py
git add pipeline/agents/experience_validation_agent.py
git add pipeline/agents/ranking_agent.py
git add pipeline/agents/resume_supervisor.py
git add pipeline/graph/resume_pipeline.py
git commit -m "fix: prevent infinite pipeline loop — return non-empty dicts from agents, add supervisor loop detection and safety counter"
```

(Skip this step if the bug fixes were already committed.)

- [ ] **Step 3: Git log to verify all commits**

```bash
git log --oneline -10
```

Expected: All 7 feature commits visible.

---

## Self-Review

### Spec Coverage Check

| Spec Section | Covered By |
|---|---|
| Question types: Aptitude MCQ | `question_config.py` + Task 3 prompts |
| Question types: Coding with difficulty | `question_config.py` + Task 3 prompts |
| Question types: Interview with listen_for | `question_config.py` + Task 3 prompts |
| LLM decides question count | Prompts say "generate as many as you judge useful" |
| Graph Stage 6 routing | Task 4 supervisor changes |
| Skip for Reject candidates | Task 4 `recommendation == "Reject"` check |
| Skip when no types selected | Task 4 `not question_types` check |
| MemorySaver + thread_id | Task 5 singleton + config |
| interrupt() HITL | Task 3 agent + Task 7 UI |
| Accept → finalise | Task 7 Accept button |
| Reject → clear questions | Task 3 `action == "reject"` returns `{}` |
| Modify → regenerate (max 3) | Task 3 `is_modify` flag + Task 4 `modification_count >= 3` |
| Multi-select checkboxes | Task 7b |
| Questions tab (Hire/Consider/Strong Hire only) | Task 7e `_show_q_tab` check |
| Questions tab hidden for Reject | Task 7e `_rec not in ("Reject", "")` |
| HITL rejected message | `_show_questions_tab` `hitl_action == "reject"` branch |
| Download button (.md) | `_build_questions_markdown` + download_button |
| API auto-accept mode | Task 6 `while state.get("__interrupt__")` loop |
| `question_types` on API request | Task 6 `ScreenRequest.question_types` |
| `questions` on API response | Task 6 `ScreenResponse.questions` |
| Batch mode: no HITL | Checkboxes visible in single-mode; batch mode passes `[]` |

### Known Limitations (Out of Scope per Spec §11)
- Batch mode does not support question generation (HITL is single-resume only)
- Questions are not persisted between Streamlit sessions (MemorySaver is in-memory)
- No export format other than Markdown
