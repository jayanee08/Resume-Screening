# Question Generator Agent — Design Spec
**Date:** 2026-06-16  
**Status:** Implemented (2026-06-17) — commit `28965be7`  
**Feature:** Add a Human-in-the-Loop Question Generation agent to the resume screening pipeline

---

## 1. Overview

Add a `question_generator_agent` as the 7th agent in the pipeline (6th specialist + supervisor). When the user selects one or more question types (Aptitude, Coding, Interview), the agent generates questions after Final Ranking and presents them for human review before finalising. Questions are only shown for candidates with a **Consider, Hire, or Strong Hire** recommendation. Reject candidates are skipped entirely.

---

## 2. Question Types

### Aptitude Questions
- **Scope:** JD-only, shared across all shortlisted candidates
- **Format:** MCQ — question + 4 options + correct answer
- **Topics:** Logical reasoning, numerical aptitude, domain-relevant tradeoffs derived from the JD
- **Generation:** Upfront when the pipeline runs; not regenerated per candidate

### Coding Questions
- **Scope:** JD-only, shared across all shortlisted candidates
- **Format:** Problem statement + input/output example + difficulty tag (Easy / Medium / Hard)
- **Topics:** Practical problems based on the JD tech stack
- **Generation:** Upfront when the pipeline runs; not regenerated per candidate

### Interview Questions
- **Scope:** Personalised per candidate — based on their resume, listed projects, skill gaps vs JD
- **Format:** Question + "Listen For" interviewer guide
- **Topics:** Technical depth on projects, skill gap probing, behavioural, career transitions
- **Generation:** Once per shortlisted candidate after their Final Ranking

### Question Count
The LLM decides how many questions to generate based on relevance — no fixed limit imposed.

---

## 3. Architecture

### Graph Changes

The pipeline adds one new node and two new supervisor stages:

```
START → Supervisor
      → Resume Parser     → Supervisor
      → Skill Intelligence → Supervisor
      → Project Assessment → Supervisor
      → Experience Validation → Supervisor
      → Final Ranking     → Supervisor
      → Question Generator → Supervisor   ← NEW
      → END
```

### Supervisor Routing — Stage 6 (new)

```
question_types is empty          → skip → END
recommendation == "Reject"       → skip → END
questions is empty               → route to question_generator_agent
hitl_action == "accept"          → END
hitl_action == "reject"          → END
hitl_action == "modify"
  AND modification_count < 3    → re-route to question_generator_agent
  AND modification_count >= 3   → force END (safety limit)
```

### LangGraph HITL Requirements

Three additions required to support `interrupt()`:

1. **Checkpointer:** Graph compiled with `MemorySaver`
   ```python
   from langgraph.checkpoint.memory import MemorySaver
   graph.compile(checkpointer=MemorySaver())
   ```

2. **`interrupt()` inside the agent:** After generating questions, the agent pauses execution and hands control to the UI
   ```python
   from langgraph.types import interrupt
   user_decision = interrupt({"questions": generated_questions})
   ```

3. **`thread_id` config:** Each pipeline run gets a unique thread ID so LangGraph can resume the correct paused graph
   ```python
   config = {
       "configurable": {"thread_id": "run-<uuid>"},
       "recursion_limit": 30
   }
   ```

---

## 4. State Changes

Two new state fields added to `ResumeScreeningState`:

```python
# Set by UI before graph runs
question_types: list[str]           # e.g. ["aptitude", "coding", "interview"]

# Filled by question_generator_agent
questions: dict[str, Any]           # GeneratedQuestions serialised to dict

# HITL control fields
hitl_action: str                    # "accept" | "reject" | "modify" | ""
modification_instruction: str       # user's feedback text when action == "modify"
modification_count: int             # tracks how many modify loops have run (max 3)
```

---

## 5. Question Generator Agent

### File
`pipeline/agents/question_generator_agent.py`

### Two-Step LLM Pattern (consistent with existing agents)
- **Step 1 — Free-text generation:** LLM writes all questions naturally with no structured output constraint. Produces genuine, well-formed questions.
- **Step 2 — Structured extraction:** LLM reads its own output and extracts into the `GeneratedQuestions` schema.

### On Modify
When `hitl_action == "modify"`, the agent receives:
- The previously generated questions
- The `modification_instruction` from the user
- The agent regenerates, incorporating the instruction (e.g. "Add 3 more Azure questions" → keeps existing, appends new ones)

### Prompting Strategy
- **Aptitude + Coding prompt:** Receives only `jd_text`. Generates questions relevant to the role's domain, tech stack, and required skills.
- **Interview prompt:** Receives `resume_text`, `jd_text`, `parsed_resume.projects`, and `skill_match.missing_skills`. Generates questions that probe the candidate's actual experience, project depth, and gaps.

---

## 6. Pydantic Schemas

### New file: `pipeline/core/question_config.py`

```python
class AptitudeQuestion(BaseModel):
    question:  str
    options:   list[str]   # exactly 4 options
    answer:    str          # the correct option text

class CodingQuestion(BaseModel):
    title:      str
    problem:    str
    example:    str         # input/output example
    difficulty: str         # "Easy" | "Medium" | "Hard"

class InterviewQuestion(BaseModel):
    question:   str
    listen_for: str         # interviewer guide — what a good answer looks like

class GeneratedQuestions(BaseModel):
    aptitude:  list[AptitudeQuestion]   # empty list if type not selected
    coding:    list[CodingQuestion]     # empty list if type not selected
    interview: list[InterviewQuestion]  # empty list if type not selected
```

---

## 7. UI Changes

### Input Side
A multi-select checkbox group added above the Run button:

```
Generate Questions For:
  [ ] Aptitude Questions
  [ ] Coding Questions
  [ ] Interview Questions
```

If none are selected, the question generation stage is skipped entirely and no UI changes appear in results.

### HITL Mid-Run Panel
When the graph pauses at `interrupt()`, the dashboard renders a review panel:

```
┌──────────────────────────────────────────────────┐
│  Review Generated Questions                      │
│                                                  │
│  [Expandable preview of questions by type]       │
│                                                  │
│  [✓ Accept]   [✗ Reject]   [✎ Modify]           │
└──────────────────────────────────────────────────┘
```

- **Accept:** Graph resumes, questions finalised in state
- **Reject:** Graph resumes with reject signal, questions not included in report
- **Modify:** A text input appears — user describes changes → submit → graph reruns agent with instruction

### Output Side — Questions Tab
A new **"Questions"** tab is added inside each candidate's result panel, alongside the existing Skill Match, Project Assessment, Experience, Final Ranking tabs.

**Visibility rules:**
- Tab visible only for: Consider, Hire, Strong Hire
- Tab hidden for: Reject candidates
- If HITL was rejected: Tab shows message *"Questions were not generated for this run"*

**Tab contents:**
- **Aptitude section:** Shared across all shortlisted candidates — MCQ cards with options highlighted
- **Coding section:** Shared across all shortlisted candidates — problem + example + difficulty badge
- **Interview section:** Unique per candidate — question + listen_for guide

### Download
- Each shortlisted candidate gets a **"Download Questions"** button in the Questions tab
- Exports a single Markdown file: `questions_<candidate_name>.md`
- File contains all 3 sections (aptitude + coding shared, interview unique)
- If user selected only interview questions, aptitude/coding sections are omitted

---

## 8. API Changes

### `POST /screen` and `POST /screen/upload`
- Add `question_types: list[str]` to `ScreenRequest` (optional, defaults to `[]`)
- Add `questions` field to `ScreenResponse`
- HITL not supported via REST API (interrupt requires a stateful session) — API runs without question generation if `question_types` is empty, or generates and auto-accepts if `question_types` is provided (non-interactive mode)

---

## 9. Error Handling

| Scenario | Behaviour |
|---|---|
| LLM fails during question generation | Agent returns `{"questions": {"message": "Question generation failed"}, "errors": [...]}` — supervisor moves to END |
| User hits Modify 3 times | Supervisor forces END, last generated questions are used |
| Reject candidate reaches Stage 6 | Supervisor skips question_generator_agent entirely → END |
| `question_types` is empty | Supervisor skips question_generator_agent entirely → END |
| HITL Reject | `questions` cleared from state, Questions tab hidden from report |

---

## 10. Files Changed / Created

| File | Change |
|---|---|
| `core/resume_config.py` | Add `question_types`, `questions`, `hitl_action`, `modification_instruction`, `modification_count` to `ResumeScreeningState` |
| `core/question_config.py` | **New** — Pydantic schemas for all question types |
| `agents/question_generator_agent.py` | **New** — Question Generator agent with `interrupt()` |
| `agents/resume_supervisor.py` | Add Stage 6 routing logic |
| `graph/resume_pipeline.py` | Add new node, MemorySaver checkpointer, thread_id config |
| `api/server.py` | Add `question_types` to request, `questions` to response |
| `ui/resume_dashboard.py` | Multi-select input, HITL panel, Questions tab, download button |

---

## 11. Out of Scope

- Storing questions in a database between sessions
- Question difficulty configuration by user
- Export formats other than Markdown
- HITL via the REST API (API runs in auto-accept mode)
- Question generation in batch mode (HITL is single-resume only in Streamlit)

---

## 12. Implementation Notes (added post-implementation)

Decisions and clarifications made during implementation that differ from or extend the original design:

### Agent numbering
The spec called it the "6th specialist agent." In the final implementation it is Agent 7 overall (the supervisor is Agent 1 / orchestrator, specialists are Agents 2–7). `ResumeAgentNames.QUESTION_GENERATOR = "question_generator_agent"` was added to the constants class.

### Graph singleton pattern
The `MemorySaver` checkpointer and compiled graph are held as module-level globals in `graph/resume_pipeline.py` (`_CHECKPOINTER`, `_GRAPH_INSTANCE`). Python's module cache preserves these between Streamlit reruns, making HITL resume reliable without storing the graph in `st.session_state`.

### New public functions in `resume_pipeline.py`
- `get_compiled_graph()` — returns the singleton graph instance
- `run_resume_screening(resume_text, jd_text, question_types=[], thread_id=None)` — updated signature
- `resume_question_generation(action, instruction, thread_id)` — new HITL resume helper

### State field defaults in `initial_state`
Since `ResumeScreeningState` is a `TypedDict` (no Pydantic defaults), all 5 new fields must be set explicitly in the `initial_state` dict passed to `graph.invoke()`:
```python
"question_types":           [],
"questions":                {},
"hitl_action":              "",
"modification_instruction": "",
"modification_count":       0,
```

### Batch mode
Question generation is skipped in batch mode (the upload-multiple-files flow). The checkboxes only affect single-resume runs. Batch calls pass `question_types=[]` to `run_resume_screening`.

### `__interrupt__` detection
LangGraph wraps the interrupt value: `result["__interrupt__"][0].value` gives the dict passed to `interrupt({...})`. The UI reads `.value.get("questions", {})`, `.value.get("candidate", "")`, and `.value.get("modification_count", 0)`.

### Questions tab visibility
The 8th tab ("Questions") is shown for all candidates when `question_types` is non-empty AND `recommendation != "Reject"`. If the user rejected questions during HITL (`hitl_action == "reject"`), the tab shows an info message rather than hiding.
