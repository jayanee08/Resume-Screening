# Resume Screening Multi-Agent System — Full Documentation

A LangGraph-powered multi-agent pipeline that screens resumes against a job description, scores candidates across four dimensions, generates tailored interview/aptitude/coding questions, and supports Human-in-the-Loop (HITL) review of generated questions before finalising. Exposed via a Streamlit dashboard and a FastAPI REST gateway.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Overall Workflow — Step by Step](#overall-workflow--step-by-step)
3. [Tech Stack](#tech-stack)
4. [How to Run](#how-to-run)
5. [API Endpoints — Full Reference](#api-endpoints--full-reference)
6. [File Reference — Every File, Every Function](#file-reference--every-file-every-function)
   - [core/config.py](#coreconfigpy)
   - [core/resume_config.py](#coreresume_configpy)
   - [core/question_config.py](#corequestion_configpy)
   - [tools/resume_tools.py](#toolsresume_toolspy)
   - [agents/resume_supervisor.py](#agentsresume_supervisorpy)
   - [agents/resume_parser_agent.py](#agentsresume_parser_agentpy)
   - [agents/skill_intelligence_agent.py](#agentsskill_intelligence_agentpy)
   - [agents/project_assessment_agent.py](#agentsproject_assessment_agentpy)
   - [agents/experience_validation_agent.py](#agentsexperience_validation_agentpy)
   - [agents/ranking_agent.py](#agentsranking_agentpy)
   - [agents/question_generator_agent.py](#agentsquestion_generator_agentpy)
   - [graph/resume_pipeline.py](#graphresume_pipelinepy)
   - [api/server.py](#apiserverpy)
   - [ui/resume_dashboard.py](#uiresume_dashboardpy)
7. [Shared State Reference](#shared-state-reference)
8. [Streamlit Session State Keys](#streamlit-session-state-keys)
9. [Environment Variables](#environment-variables)
10. [Known Limitations](#known-limitations)

---

## Architecture Overview

```
START
  └─► Supervisor (resume_supervisor_node)
        │
        ├─► Resume Parser Agent          (Agent 2 — fills parsed_resume)
        │     └─► Supervisor
        │
        ├─► Skill Intelligence Agent     (Agent 3 — fills skill_match)
        │     └─► Supervisor
        │
        ├─► Project Assessment Agent     (Agent 4 — fills project_assessment)
        │     └─► Supervisor
        │
        ├─► Experience Validation Agent  (Agent 5 — fills experience_validation)
        │     └─► Supervisor
        │
        ├─► Final Ranking Agent          (Agent 6 — fills final_ranking)
        │     └─► Supervisor
        │
        ├─► Question Generator Agent     (Agent 7 — fills questions)
        │     └─► interrupt()  ◄── UI pauses here for HITL review
        │           ├── accept  → finalise questions → Supervisor → END
        │           ├── reject  → discard questions → Supervisor → END
        │           └── modify  → regenerate (max 3 loops) → interrupt() again
        │
        └─► END
```

**Hub-and-spoke pattern:** The Supervisor runs after every specialist agent. It reads state, decides what runs next, and writes the target into `next_agent`. A conditional edge then routes to that node. No agent calls another agent directly.

**HITL flow:** The Question Generator calls LangGraph's `interrupt()` after generating questions. The graph's `invoke()` returns with `__interrupt__` in the result. The Streamlit UI detects this, shows an inline Accept/Reject/Modify panel in the Questions tab, and calls `resume_question_generation(action, instruction, thread_id)` to resume via `Command(resume={...})`.

---

## Overall Workflow — Step by Step

### Single Resume (Paste Text)

1. User pastes resume text into the left panel and job description into the right panel.
2. User optionally checks Aptitude / Coding / Interview question checkboxes.
3. User clicks **Run Screening**.
4. `_reload_pipeline_modules()` reloads all pipeline modules once to flush stale code.
5. A unique `thread_id` (UUID) is generated.
6. `run_resume_screening(resume_text, jd_text, question_types, thread_id)` is called.
7. LangGraph graph starts at `START → Supervisor`.
8. **Supervisor** checks which state fields are empty and routes to the first unfinished agent.
9. **Resume Parser** (Agent 2): ReAct loop extracts name, skills, experience, projects, GitHub URL into `parsed_resume`.
10. **Supervisor** sees `parsed_resume` filled → routes to **Skill Intelligence**.
11. **Skill Intelligence** (Agent 3): calls `assess_skill_compatibility` tool, computes `match_score`, `matched_skills`, `partial_skills`, `missing_skills`.
12. **Supervisor** → routes to **Project Assessment**.
13. **Project Assessment** (Agent 4): Two independent LLM calls — GitHub verification (tools) + project scoring (clean). Fills `project_assessment`.
14. **Supervisor** → routes to **Experience Validation**.
15. **Experience Validation** (Agent 5): LLM reads resume + JD, scores experience relevance. Fills `experience_validation`.
16. **Supervisor** → routes to **Final Ranking**.
17. **Final Ranking** (Agent 6): Two-step LLM — generates a full markdown report, then extracts `final_score`, `recommendation`, `strengths`, `concerns`. Fills `final_ranking`.
18. **Supervisor** checks `question_types`. If empty or recommendation is "Reject" → routes to END.
19. **Question Generator** (Agent 7): Generates questions (free-text → structured extraction). Calls `interrupt()`.
20. Graph pauses. `run_resume_screening` returns state with `__interrupt__` key.
21. UI stores `hitl_pending=True`, `hitl_thread_id`, `hitl_questions` in session state.
22. All agent tabs (Parsed Resume, Skills, Projects, Experience, Final Ranking) are visible immediately. Questions tab shows HITL panel.
23. User clicks **Accept**, **Reject**, or **Modify** (with optional instruction text).
24. `resume_question_generation(action, instruction, thread_id)` resumes the graph via `Command(resume={"action": ..., "instruction": ...})`.
25. **Question Generator** receives the decision and returns. **Supervisor** routes to END.
26. Questions tab shows final questions (or "rejected" message).

### Batch Upload (Multiple Files)

1. User uploads multiple PDF/DOCX/TXT files.
2. On Run click: `_reload_pipeline_modules()` is called once (before the loop).
3. `hitl_pending_map = {}` is initialised.
4. For each file:
   a. `_extract_text_from_upload(file)` extracts text using `parse_resume_text` tool.
   b. A unique `thread_id` is generated per file.
   c. `_screen_single(text, jd, question_types, thread_id)` calls `run_resume_screening`.
   d. If `__interrupt__` detected: stores `hitl_pending_map["{idx}_{filename}"] = {...}`, appends result to `batch_results`, continues to next file (no `st.rerun()`).
   e. If no interrupt: appends complete result to `batch_results`.
5. After all files processed: renders ranking table (all candidates sorted by score).
6. For each candidate: renders expander with 8 tabs (Parsed Resume → Skills → Projects → Experience → Final Ranking → Questions → Agent Steps → Errors).
7. Questions tab: if `hitl_pending_map[result_key]` exists, renders inline Accept/Reject/Modify panel. After user acts, removes from map, updates `batch_results[ridx]["state"]`.

---

## Tech Stack

| Layer | Library | Version note |
|---|---|---|
| Orchestration | LangGraph (`StateGraph`, `interrupt`, `Command`, `MemorySaver`) | Requires LangGraph ≥ 0.2 |
| LLM | LangChain + OpenAI (`ChatOpenAI`, `with_structured_output`) | Uses `gpt-4o-mini` by default |
| Schemas | Pydantic v2 (`BaseModel`, `Field`) | Pydantic v2 required for `model_dump()` |
| Dashboard | Streamlit | Dark-themed, custom CSS |
| REST API | FastAPI + Uvicorn | CORS enabled for all origins |
| PDF extraction | PyMuPDF (`fitz`) + PaddleOCR (fallback for scanned pages) | |
| DOCX extraction | python-docx | |
| Image OCR | PaddleOCR + OpenCV / Pillow | |
| GitHub API | stdlib `urllib` (no extra library) | Optional `GITHUB_TOKEN` for rate limits |
| Settings | pydantic-settings (`BaseSettings`) | Reads from `.env` |

---

## How to Run

### Step 1 — Install Dependencies

```bash
cd "pipeline 1/pipeline"
pip install -r requirements.txt
```

### Step 2 — Create `.env` File

Create `pipeline/.env`:

```
OPENAI_API_KEY=sk-...
GITHUB_TOKEN=ghp_...     # optional — used by Project Assessment for GitHub API calls
```

### Step 3a — Run the Streamlit Dashboard

```bash
cd "pipeline 1/pipeline"
streamlit run ui/resume_dashboard.py
```

Opens at: **`http://localhost:8501`**

The dashboard is fully self-contained — paste resume text or upload files, paste the JD, select question types, and click Run Screening.

### Step 3b — Run the FastAPI Server

```bash
cd "pipeline 1/pipeline"
uvicorn api.server:app --reload --port 8000
```

Swagger UI (interactive API docs): **`http://localhost:8000/docs`**  
ReDoc (alternative docs): **`http://localhost:8000/redoc`**

Both interfaces let you test every endpoint directly in the browser without writing any code.

---

## API Endpoints — Full Reference

Base URL: `http://localhost:8000`

---

### `GET /health`

Health check. Returns model name and timestamp.

**URL:** `http://localhost:8000/health`

**Try it:**
```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-06-17T10:30:00.123456",
  "model": "gpt-4o-mini"
}
```

---

### `POST /screen`

Screen a resume provided as plain text in a JSON body. Questions are auto-accepted (no interactive HITL).

**URL:** `http://localhost:8000/screen`

**Request body (JSON):**
```json
{
  "resume_text": "John Doe\nPython Developer\n5 years experience...",
  "jd_text": "We are hiring a Senior Python Developer...",
  "question_types": ["aptitude", "coding"]
}
```

`question_types` is optional — omit it or pass `[]` to skip question generation.  
Allowed values: `"aptitude"`, `"coding"`, `"interview"` (any combination).

**Try it with curl:**
```bash
curl -X POST http://localhost:8000/screen \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Jane Smith, Python/Django developer, 3 years experience, built REST APIs",
    "jd_text": "Looking for a Python backend developer with Django, PostgreSQL, REST API experience",
    "question_types": ["aptitude"]
  }'
```

**Try it in Swagger UI:**  
Go to `http://localhost:8000/docs` → click `POST /screen` → click "Try it out" → fill in the JSON body → click "Execute".

**Response:**
```json
{
  "status": "success",
  "timestamp": "2026-06-17T10:31:45.000000",
  "execution_time_s": 18.5,
  "parsed_resume": {
    "name": "Jane Smith",
    "skills": ["Python", "Django", "REST APIs"],
    "experience_years": 3.0,
    "projects": [...],
    "github_url": "",
    "portfolio_urls": [],
    "education": [],
    "graduation_year": 0
  },
  "skill_match": {
    "match_score": 85,
    "matched_skills": ["Python", "Django"],
    "partial_skills": ["REST APIs"],
    "partial_details": ["REST APIs → REST APIs"],
    "missing_skills": ["PostgreSQL"],
    "jd_skills_extracted": ["Python", "Django", "PostgreSQL", "REST APIs"]
  },
  "project_assessment": { "project_score": 72, "complexity": "Medium", ... },
  "experience_validation": { "consistency_score": 75, "relevant_years": 3.0, ... },
  "final_ranking": {
    "final_score": 76,
    "recommendation": "Hire",
    "hiring_summary": "...",
    "strengths": [...],
    "concerns": [...]
  },
  "questions": {
    "aptitude": [
      {
        "question": "...",
        "options": ["A", "B", "C", "D"],
        "answer": "B"
      }
    ],
    "coding": [],
    "interview": []
  },
  "agent_steps": [...],
  "errors": []
}
```

---

### `POST /screen/upload`

Screen a single resume file. Accepts `multipart/form-data` — one file upload + a text form field.

**URL:** `http://localhost:8000/screen/upload`

**Form fields:**
- `resume_file` — file upload (PDF, DOCX, or TXT)
- `jd_text` — plain text string

**Try it with curl:**
```bash
curl -X POST http://localhost:8000/screen/upload \
  -F "resume_file=@/path/to/resume.pdf" \
  -F "jd_text=Looking for a Python backend developer..."
```

**Try it in Swagger UI:**  
Go to `http://localhost:8000/docs` → `POST /screen/upload` → "Try it out" → upload a file → fill `jd_text` → Execute.

**Note:** This endpoint does NOT pass `question_types` — questions are skipped (`[]`). Use `POST /screen` with the text if you need question generation via the API.

**Response:** Same `ScreenResponse` structure as `POST /screen`.

---

### `POST /screen/upload/batch`

Screen multiple resume files against one job description. Files are processed sequentially; each runs the full agent pipeline.

**URL:** `http://localhost:8000/screen/upload/batch`

**Form fields:**
- `resume_files` — multiple file uploads (hold Ctrl in Swagger UI to select multiple)
- `jd_text` — plain text string

**Try it with curl:**
```bash
curl -X POST http://localhost:8000/screen/upload/batch \
  -F "resume_files=@/path/to/resume1.pdf" \
  -F "resume_files=@/path/to/resume2.docx" \
  -F "jd_text=Looking for a Python backend developer..."
```

**Try it in Swagger UI:**  
Go to `http://localhost:8000/docs` → `POST /screen/upload/batch` → "Try it out" → add multiple files → Execute.

**Response:**
```json
{
  "total": 2,
  "successful": 2,
  "failed": 0,
  "total_time_s": 42.1,
  "results": [
    {
      "filename": "resume1.pdf",
      "status": "success",
      "parsed_resume": {...},
      "skill_match": {...},
      "project_assessment": {...},
      "agent_steps": [...],
      "errors": [],
      "execution_time_s": 20.3
    },
    {
      "filename": "resume2.docx",
      "status": "success",
      ...
    }
  ]
}
```

---

### `GET /screen/stream`

Stream pipeline results as Server-Sent Events. Each agent's output arrives as it completes — no waiting for the full pipeline.

**URL:** `http://localhost:8000/screen/stream?resume_text=...&jd_text=...`

**Query parameters:**
- `resume_text` — URL-encoded resume text
- `jd_text` — URL-encoded job description text

**Try it with curl:**
```bash
curl -N "http://localhost:8000/screen/stream?resume_text=Jane%20Smith%20Python%20developer&jd_text=Python%20backend%20role"
```

**Event format (each line):**
```
data: {"agent": "resume_parser_agent", "status": "completed", "data": {...}}

data: {"agent": "skill_intelligence_agent", "status": "completed", "data": {...}}

data: {"agent": "PIPELINE", "status": "complete"}
```

**Note:** Streaming mode does not support HITL or question generation (`question_types` is always `[]`).

---

## File Reference — Every File, Every Function

---

### `core/config.py`

**Status:** Original  
**Purpose:** System-wide settings loaded from the `.env` file using `pydantic-settings`.

#### Class: `Settings(BaseSettings)`

Reads environment variables (or `.env` file) and exposes them as typed attributes.

| Attribute | Type | Default | Source |
|---|---|---|---|
| `openai_api_key` | `str` | `""` | `OPENAI_API_KEY` env var |
| `llm_model` | `str` | `"gpt-4o-mini"` | `LLM_MODEL` env var |

**Priority order:** environment variable → `.env` file → default value.  
`extra = "ignore"` means unknown env vars do not cause errors.

#### Module-level: `settings = Settings()`

A shared singleton. Every module that needs the API key or model name imports `settings` from this module:
```python
from core.config import settings
llm = ChatOpenAI(model=settings.llm_model)
```

---

### `core/resume_config.py`

**Status:** Modified  
**Purpose:** All Pydantic schemas for structured LLM output, plus the shared graph state and agent name constants.

#### Class: `ParsedResume(BaseModel)`

Structured output schema for the Resume Parser agent.

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Full name extracted from resume |
| `skills` | `list[str]` | Technical/soft skills explicitly listed (never inferred) |
| `experience_years` | `float` | Total years of professional experience (0 if unclear) |
| `projects` | `list[str]` | Project titles only — no descriptions |
| `github_url` | `str` | GitHub profile URL if `github.com` appears; else `""` |
| `portfolio_urls` | `list[str]` | All non-GitHub links (Netlify, LinkedIn, personal sites, etc.) |
| `education` | `list[str]` | Each entry as "Degree, Institution Year" |
| `graduation_year` | `int` | Most recent graduation year; 0 if not found |

#### Class: `ProjectAssessment(BaseModel)`

Output schema for the Project Assessment agent.

| Field | Type | Description |
|---|---|---|
| `project_score` | `int` | 0–100 based on technical depth, architecture, tech stack, JD alignment — GitHub does NOT affect this score |
| `complexity` | `str` | `"High"` / `"Medium"` / `"Low"` |
| `score_justification` | `str` | Detailed explanation of the score |
| `verified_count` | `int` | Resume projects confirmed to exist on GitHub |
| `total_projects` | `int` | Total projects listed in resume |
| `verification_ratio` | `float` | `verified_count / total_projects` |
| `matched_projects` | `list[str]` | `"Resume Project → github_repo_name"` pairs |
| `unverified_projects` | `list[str]` | Project names with no GitHub match |
| `git_feedback` | `str` | Observations on GitHub commit activity and repo health |
| `github_summary` | `str` | Overall GitHub profile assessment |

#### Class: `ExperienceValidation(BaseModel)`

Output schema for the Experience Validation agent.

| Field | Type | Description |
|---|---|---|
| `summary` | `str` | Which parts of the candidate's experience are relevant to the JD |
| `relevant_years` | `float` | Years of directly relevant experience (excludes unrelated roles) |
| `consistency_score` | `int` | 0–100 relevance score (80–100 strong, 50–79 moderate, 30–49 fresher, 0–29 unrelated) |
| `warnings` | `list[str]` | Flagged only when experience is entirely unrelated to JD |

#### Class: `FinalRanking(BaseModel)`

Output schema for the Final Ranking agent.

| Field | Type | Description |
|---|---|---|
| `final_score` | `int` | Weighted holistic score 0–100 (Skill 35%, Project 40%, Experience 25%) |
| `recommendation` | `str` | `"Strong Hire"` (≥80) / `"Hire"` (65–79) / `"Consider"` (45–64) / `"Reject"` (<45) |
| `hiring_summary` | `str` | 2–3 sentence verdict explaining the recommendation |
| `strengths` | `list[str]` | 3–5 key candidate strengths |
| `concerns` | `list[str]` | Key gaps or concerns (empty if none) |
| `report` | `str` | Full markdown evaluation report (downloadable) |

#### Class: `SkillMatch(BaseModel)`

Output schema for the Skill Intelligence agent.

| Field | Type | Description |
|---|---|---|
| `match_score` | `int` | Overall 0–100 weighted score |
| `matched_skills` | `list[str]` | JD skills with exact candidate match (`tier="exact"`, weight 1.00) |
| `partial_skills` | `list[str]` | JD skills with related/partial match (weight 0.65 or 0.45) |
| `partial_details` | `list[str]` | Human-readable mappings e.g. `["PostgreSQL → MySQL"]` |
| `missing_skills` | `list[str]` | JD skills with no relevant candidate skill (weight 0.00) |
| `jd_skills_extracted` | `list[str]` | All required skills extracted from the JD |

#### Class: `ResumeScreeningState(MessagesState)`

The shared "baton" passed between all agents via LangGraph's state graph.

| Field | Who fills it | Description |
|---|---|---|
| `resume_text` | Pipeline runner | Raw text from resume |
| `jd_text` | Pipeline runner | Job description text |
| `parsed_resume` | Resume Parser | `ParsedResume.model_dump()` |
| `skill_match` | Skill Intelligence | `SkillMatch.model_dump()` |
| `project_assessment` | Project Assessment | `ProjectAssessment.model_dump()` |
| `experience_validation` | Experience Validation | `ExperienceValidation.model_dump()` |
| `final_ranking` | Final Ranking | `FinalRanking.model_dump()` |
| `question_types` | Pipeline runner | `["aptitude", "coding", "interview"]` — any subset |
| `questions` | Question Generator | `GeneratedQuestions.model_dump()` — empty until generated |
| `hitl_action` | Question Generator | `"accept"` / `"reject"` / `"modify"` / `""` |
| `modification_instruction` | UI via resume | User's modification text |
| `modification_count` | Question Generator | Number of modify loops so far (max 3) |
| `next_agent` | Supervisor | Which node to run next |
| `screening_complete` | Supervisor | True when pipeline is done |
| `agent_steps` | All agents | Append-only audit log (`Annotated[list, operator.add]`) |
| `errors` | All agents | Append-only error log (`Annotated[list, operator.add]`) |
| `messages` | MessagesState | LangChain message history (required by base class) |

#### Class: `ResumeAgentNames`

String constants for all node names — prevents typo bugs in routing logic.

| Constant | Value |
|---|---|
| `SUPERVISOR` | `"resume_supervisor"` |
| `RESUME_PARSER` | `"resume_parser_agent"` |
| `SKILL_INTELLIGENCE` | `"skill_intelligence_agent"` |
| `PROJECT_ASSESSMENT` | `"project_assessment_agent"` |
| `EXPERIENCE_VALIDATOR` | `"experience_validation_agent"` |
| `FINAL_RANKER` | `"ranking_agent"` |
| `QUESTION_GENERATOR` | `"question_generator_agent"` |
| `END` | `"END"` |

---

### `core/question_config.py`

**Status:** New  
**Purpose:** Pydantic schemas for the three question types generated by the Question Generator agent.

#### Class: `AptitudeQuestion(BaseModel)`

One multiple-choice question.

| Field | Type | Description |
|---|---|---|
| `question` | `str` | The aptitude question text |
| `options` | `list[str]` | Exactly 4 answer options |
| `answer` | `str` | Correct option text — must exactly match one of the 4 options |

#### Class: `CodingQuestion(BaseModel)`

One coding problem.

| Field | Type | Description |
|---|---|---|
| `title` | `str` | Short title of the problem |
| `problem` | `str` | Full problem statement |
| `example` | `str` | Input/output example |
| `difficulty` | `str` | `"Easy"` / `"Medium"` / `"Hard"` |

#### Class: `InterviewQuestion(BaseModel)`

One personalised interview question.

| Field | Type | Description |
|---|---|---|
| `question` | `str` | The interview question text |
| `listen_for` | `str` | Interviewer guide — what a strong answer looks like |

#### Class: `GeneratedQuestions(BaseModel)`

Top-level container returned by the Question Generator agent.

| Field | Type | Default |
|---|---|---|
| `aptitude` | `list[AptitudeQuestion]` | `[]` — empty if aptitude not selected |
| `coding` | `list[CodingQuestion]` | `[]` — empty if coding not selected |
| `interview` | `list[InterviewQuestion]` | `[]` — empty if interview not selected |

---

### `tools/resume_tools.py`

**Status:** Modified (prior session — PaddleOCR replaces pypdf)  
**Purpose:** LangChain tools used by agents. All functions decorated with `@tool` are callable by the LLM during ReAct loops.

#### Module-level: `_ocr_instance`, `_ocr_init_failed`

Lazy singleton state. PaddleOCR is only initialised when a page actually needs OCR. `_ocr_init_failed` prevents repeated failed init attempts.

#### Function: `_get_ocr() → PaddleOCR | None`

Returns a cached PaddleOCR instance. Tries multiple constructor signatures (`use_angle_cls`, `lang`, `show_log`) in order to support different PaddleOCR versions. Returns `None` if OCR is unavailable.

#### Function: `_ocr_image_array(img_array: np.ndarray) → str`

Runs PaddleOCR on a numpy `H×W×3 uint8` image array. Filters detections with confidence < 0.5. Returns plain text (newline-separated lines).

#### Function: `_render_page_to_array(page) → np.ndarray`

Renders a PyMuPDF page at 2× zoom into a numpy RGB image array. The 2× zoom improves OCR accuracy on low-resolution scans.

#### Function: `_extract_pdf(path: Path) → str`

Extracts text from a PDF file. Strategy per page:
1. Call `page.get_text()` (PyMuPDF) — instant, no model needed for digitally generated PDFs.
2. If the page yields < 50 chars (scanned/image page), fall back to `_render_page_to_array` + `_ocr_image_array`.

Returns all pages joined with `\n\n`.

#### Function: `_extract_image(path: Path) → str`

OCR a standalone image file (JPEG, PNG, BMP, TIFF). Uses OpenCV (`cv2.imread`) to load the image, then calls `_ocr_image_array`. Falls back to PIL if OpenCV is not installed.

#### Function: `_extract_docx(path: Path) → str`

Extracts text from a `.docx` file using python-docx. Joins all paragraph texts with newlines.

#### Tool: `fetch_github_repos(github_url: str) → dict`

LangChain `@tool`. Called by the Project Assessment agent during GitHub verification.

- Extracts GitHub username from the URL using regex.
- Calls `https://api.github.com/users/{username}/repos?sort=updated&per_page=30`.
- Uses `GITHUB_TOKEN` env var if set (higher rate limits).
- Returns: `{"username", "repo_count", "repos": [{"name", "full_name", "description", "language", "stars", "forks", "topics", "updated_at", "html_url"}]}`.
- On error: returns `{"error": "..."}`.

#### Tool: `score_git_repository(repo_full_name: str) → dict`

LangChain `@tool`. Called by the Project Assessment agent to assess a specific repo.

- `repo_full_name` format: `"username/repo-name"`.
- Calls GitHub API for: repo metadata, README (base64-decoded for length), last 10 commits, language breakdown.
- Returns: `{"name", "description", "stars", "forks", "open_issues", "size_kb", "has_readme", "readme_length_chars", "recent_commits_count", "languages", "topics", "created_at", "updated_at"}`.

#### Tool: `assess_skill_compatibility(candidate_skills: list[str], jd_skills: list[str]) → dict`

LangChain `@tool`. Called by the Skill Intelligence agent.

Uses `ChatOpenAI(model="gpt-4o-mini", temperature=0.0)` to classify each JD skill against the candidate's skill list using LLM domain knowledge (no hardcoded rules).

Returns per JD skill:
- `best_candidate_match`: closest candidate skill (or `null`)
- `is_exact_match`: `true` only for same technology
- `similarity_tier`: `"exact"` | `"related"` | `"partial"` | `"none"`
- `weight`: `1.00` | `0.65` | `0.45` | `0.00`
- `reasoning`: one sentence

Tier definitions:
- **exact** (1.00): same technology — `PostgreSQL` for `PostgreSQL`, `JS` for `JavaScript`
- **related** (0.65): same specific domain — `MySQL` for `PostgreSQL`, `Azure` for `AWS`
- **partial** (0.45): same broad category but different paradigm — `Python` for `Java`, `MongoDB` for `PostgreSQL`
- **none** (0.00): unrelated — `Excel` for `Java`

#### Tool: `parse_resume_text(file_path: str) → str`

LangChain `@tool`. Called by the Resume Parser agent (or directly by the UI/API for file extraction).

Dispatches to the appropriate extractor based on file extension:
- `.pdf` → `_extract_pdf`
- `.docx` / `.doc` → `_extract_docx`
- `.jpg` / `.jpeg` / `.png` / `.bmp` / `.tiff` → `_extract_image`
- `.txt` / `.md` → `path.read_text(encoding="utf-8")`

Never raises — returns a string starting with `"Error:"` on failure.

---

### `agents/resume_supervisor.py`

**Status:** Modified  
**Purpose:** Pure routing node — no LLM call. Reads state, decides which agent runs next, writes it to `next_agent`. Runs after every specialist agent.

#### Function: `resume_supervisor_node(state: ResumeScreeningState) → dict`

The LangGraph node function for the supervisor.

**Safety guards:**
- Counts `"SUPERVISOR →"` entries in `agent_steps`. If ≥ 10, aborts to END (prevents infinite loops).
- Loop detection: checks `agent_steps` string for agent names that already ran (prevents re-running agents that produced no output).

**Waterfall routing logic:**

| Stage | Condition | Routes to |
|---|---|---|
| 1 | `parsed_resume` empty, no errors | `resume_parser_agent` |
| 1 | `parsed_resume` empty, has errors | `END` |
| 2 | `parsed_resume` filled, `skill_match` empty | `skill_intelligence_agent` |
| 3 | `skill_match` filled, `project_assessment` empty | `project_assessment_agent` |
| 4 | `project_assessment` filled, `experience_validation` empty | `experience_validation_agent` |
| 5 | `experience_validation` filled, `final_ranking` empty | `ranking_agent` |
| 6a | all 5 stages done, `question_types` empty | `END` |
| 6b | all 5 done, recommendation == `"Reject"` | `END` |
| 6c | all 5 done, `hitl_action` in `("accept", "reject")` | `END` |
| 6d | all 5 done, `hitl_action == "modify"`, `modification_count >= 3` | `END` |
| 6e | all 5 done, `hitl_action == "modify"` | `question_generator_agent` |
| 6f | all 5 done, `questions` empty | `question_generator_agent` |
| else | everything done | `END` |

Returns: `{"next_agent": "<node name>", "agent_steps": ["SUPERVISOR → ..."]}`

#### Function: `route_resume_agent(state: ResumeScreeningState) → Literal[...]`

Called by LangGraph's conditional edge after every supervisor node. Not a graph node — it is the routing function passed to `add_conditional_edges()`.

Reads `state["next_agent"]` and returns the exact node name string, or `"__end__"` to terminate the graph.

---

### `agents/resume_parser_agent.py`

**Status:** Modified (prior session — ReAct pattern)  
**Purpose:** Parses raw resume text into structured fields using a ReAct reasoning loop.

#### Constants

- `MAX_ITERATIONS = 5` — maximum ReAct loop iterations
- `_TOOLS = [parse_resume_text]` — tools the LLM can call
- `_TOOL_MAP` — `{tool_name: tool}` dict for fast lookup
- `_SYSTEM_PROMPT` — instructs the LLM to extract ONLY explicitly stated information (never infer skills from job title or profession)

Key rules in the system prompt:
- Skills must come word-for-word from the resume (no inference)
- JD is excluded from the parser's input entirely (prevents hallucinating JD requirements as candidate skills)
- `github_url` only if URL contains `"github.com"` — never Netlify, Vercel, etc.
- `portfolio_urls` captures all non-GitHub links

#### Function: `resume_parser_agent_node(state: ResumeScreeningState) → dict`

ReAct-pattern node function.

1. Checks `resume_text` is non-empty; returns error state if empty.
2. Creates `ChatOpenAI` with `temperature=0.0` and binds `_TOOLS`.
3. Builds initial messages: `[SystemMessage(_SYSTEM_PROMPT), HumanMessage(resume_text)]`. JD text is intentionally excluded.
4. **ReAct loop** (up to `MAX_ITERATIONS`):
   - Calls `llm_with_tools.invoke(messages)` → `AIMessage` (may have `tool_calls`)
   - If `tool_calls` present: executes each tool, appends `ToolMessage` with result
   - If no `tool_calls`: breaks (reasoning complete)
5. **Structured extraction**: calls `llm.with_structured_output(ParsedResume).invoke(messages)` to parse accumulated conversation into schema.
6. Returns: `{"parsed_resume": parsed.model_dump(), "agent_steps": [...], "errors": [...]}`

---

### `agents/skill_intelligence_agent.py`

**Status:** Original  
**Purpose:** Compares candidate skills against JD requirements using semantic classification.

#### Constants

- `MAX_ITERATIONS = 5`
- `_TOOLS = [assess_skill_compatibility]`
- `_SYSTEM_PROMPT` — 5-step instructions: extract JD skills → call tool → map tiers → compute score → return `SkillMatch`

**Score formula:**  
`match_score = int(sum(weight per JD skill) / len(jd_skills) * 100)`

Tier weights: exact=1.00, related=0.65, partial=0.45, none=0.00

#### Function: `skill_intelligence_agent_node(state: ResumeScreeningState) → dict`

ReAct-pattern node function.

1. Reads `parsed_resume["skills"]` and `jd_text` from state.
2. Guards: returns error if no candidate skills or empty JD.
3. ReAct loop calls `assess_skill_compatibility` tool with both skill lists.
4. Final structured extraction into `SkillMatch` schema.
5. Returns: `{"skill_match": result.model_dump(), "agent_steps": [...], "errors": [...]}`

---

### `agents/project_assessment_agent.py`

**Status:** Original  
**Purpose:** Two-call architecture — GitHub verification and project scoring are completely isolated from each other to prevent GitHub status from biasing the score.

#### Internal Classes

**`_GitHubVerification(BaseModel)`** — internal schema for Call A output:
- `verified_count`, `total_projects`, `verification_ratio`
- `matched_projects` (`list[str]`) — `"Resume Project → repo_name"` format
- `unverified_projects`, `git_feedback`, `github_summary`

**`_ProjectScoring(BaseModel)`** — internal schema for Call B output. Note: `score_justification` is the FIRST field — forces the LLM to reason before committing to a number (prevents defaulting to 0).
- `score_justification`, `complexity`, `project_score`

#### Constants

- `MAX_ITERATIONS = 8` — GitHub verification may need: fetch_repos (1) + score_repo (≤3) + reasoning rounds
- `MAX_SCORE_CALLS = 3` — hard cap on `score_git_repository` calls
- `_TOOLS = [fetch_github_repos, score_git_repository]`
- `_GITHUB_SYSTEM_PROMPT` — instructs the LLM to verify which resume projects exist on GitHub using a 3-tier match strategy (strong match / ambiguous → check README / no match)
- `_SCORING_SYSTEM_PROMPT` — instructs the LLM to score projects on 5 dimensions (technical depth, architecture, technologies, problem complexity, JD alignment). Explicitly forbids referencing GitHub.

#### Function: `project_assessment_agent_node(state: ResumeScreeningState) → dict`

1. Guards: if no projects and no GitHub URL, returns with "no project details" message.
2. Calls `_run_github_verification` (Call A).
3. Calls `_score_projects` (Call B) — completely isolated, never sees GitHub data.
4. Merges both results into `ProjectAssessment`.
5. Returns: `{"project_assessment": result.model_dump(), "agent_steps": [...], "errors": [...]}`

#### Function: `_run_github_verification(llm, projects, github_url, candidate) → _GitHubVerification`

ReAct loop for GitHub verification.
- If no `github_url`: returns defaults immediately (no API calls).
- Hard cap: blocks `score_git_repository` calls after `MAX_SCORE_CALLS` reached.
- API error detection: sets `api_failed=True` and stops all GitHub calls on error.
- Returns structured `_GitHubVerification` via `with_structured_output`.

#### Function: `_score_projects(llm, resume_text, projects, jd_text) → _ProjectScoring`

Two-step scoring:
1. Free-text reasoning call (no structured output) — LLM writes full project analysis.
2. Structured extraction call — LLM reads its own analysis and extracts `score_justification`, `complexity`, `project_score`. The reasoning makes the numeric score consistent with the analysis.

---

### `agents/experience_validation_agent.py`

**Status:** Original  
**Purpose:** Scores how relevant the candidate's work experience is to the JD role. Pure LLM reasoning — no hardcoded time math or graduation year checks.

#### Constants

- `_SYSTEM_PROMPT` — instructs the LLM to read every role and decide how many years are relevant. Scoring guide: 80–100 strong relevant experience; 50–79 moderate; 30–49 fresher/limited; 0–29 entirely unrelated.

#### Function: `experience_validation_agent_node(state: ResumeScreeningState) → dict`

Two-step pattern:
1. **Free-text reasoning call:** `[SystemMessage, HumanMessage(resume + JD)]` → LLM writes relevance analysis.
2. **Structured extraction call:** LLM reads its own analysis and extracts into `ExperienceValidation` schema.

Returns: `{"experience_validation": result.model_dump(), "agent_steps": [...], "errors": [...]}`

---

### `agents/ranking_agent.py`

**Status:** Original  
**Purpose:** Reads all 5 agent outputs and produces the final weighted score, recommendation, and a downloadable markdown report.

#### Internal Class: `_RankingExtract(BaseModel)`

Internal schema for structured extraction from the report. Fields: `final_score`, `recommendation`, `hiring_summary`, `strengths`, `concerns`.

`final_score` formula: `(skill_match × 0.35) + (project_score × 0.40) + (experience_score × 0.25)`, then adjusted qualitatively.

#### Constants

- `_REPORT_SYSTEM_PROMPT` — instructs the LLM to write a full markdown report with 8 sections: Executive Summary, Score Breakdown, Skill Analysis, Project Assessment, Experience Analysis, Strengths, Areas for Development, Hiring Recommendation.
- `_EXTRACT_PROMPT` — second-step prompt that extracts structured fields from the generated report.

#### Function: `ranking_agent_node(state: ResumeScreeningState) → dict`

Two-step pattern:
1. **Report generation call:** assembles a human message with all 5 agent outputs (skill scores, project score, experience score, candidate profile, JD) → LLM writes the full markdown report.
2. **Structured extraction call:** LLM reads its own report → extracts `final_score`, `recommendation`, `hiring_summary`, `strengths`, `concerns` into `_RankingExtract`.
3. Combines into `FinalRanking` (includes the raw `report` string for download).
4. Returns: `{"final_ranking": result.model_dump(), "agent_steps": [...], "errors": [...]}`

---

### `agents/question_generator_agent.py`

**Status:** New  
**Purpose:** Generates tailored assessment questions, pauses the graph for HITL review via `interrupt()`, then applies the user's decision.

#### Constants

**`_APTITUDE_CODING_SYSTEM_PROMPT`**  
Controls aptitude and coding question generation:
- Aptitude: by default derives questions from the JD. But if a `MODIFICATION REQUEST` is present, follows it exactly — including requests for general math, probability, data interpretation, etc. This overrides the JD-anchored default.
- Coding: bases problems on JD's required tech stack.

**`_INTERVIEW_SYSTEM_PROMPT`**  
Controls interview question generation:
- Requires questions personalised to THIS candidate (their actual projects, skill gaps).
- Forbids generic questions like "Tell me about yourself".
- Every question must include a "Listen For" guide.

**`_EXTRACT_PROMPT`**  
Second-step extraction prompt: forces LLM to map its free-text questions to the `GeneratedQuestions` schema. Rules: exactly 4 options per aptitude question; answer must match an option exactly; difficulty must be `"Easy"` / `"Medium"` / `"Hard"`.

#### Function: `question_generator_agent_node(state: ResumeScreeningState) → dict`

Main node function. Runs on every visit (initial generation and each modify loop).

1. Reads `question_types`, `hitl_action`, `modification_count`, `modification_instruction`, `prev_questions`, `resume_text`, `jd_text`, `parsed_resume`, `skill_match`.
2. Calls `_generate_questions(...)` with `is_modify` flag and previous questions if modifying.
3. Calls `interrupt({"questions": ..., "modification_count": ..., "candidate": ...})` — graph pauses here.
4. On resume: receives `user_decision = {"action": ..., "instruction": ...}`.
5. If `action == "reject"`: returns empty questions.
6. Otherwise: returns generated questions with updated `hitl_action` and `modification_count`.

#### Function: `_generate_questions(llm, question_types, jd_text, resume_text, parsed_resume, skill_match, is_modify, modification_instruction, prev_questions) → GeneratedQuestions`

Core two-step question generation:

**Step 1 — Free-text generation:**
- Selects system prompt based on which question types are needed (aptitude/coding, interview, or both combined).
- If `is_modify` and `modification_instruction`: prepends a `MODIFICATION REQUEST: <instruction>` block to the human message. The JD block is relabelled "reference only" so the LLM follows the modification instruction, not the JD.
- Includes previous questions in the modify prompt so the LLM can revise or extend them.

**Step 2 — Structured extraction:**
- Extends the conversation with `_EXTRACT_PROMPT`.
- Uses `llm.with_structured_output(GeneratedQuestions)` for reliable schema compliance.
- Post-extracts: clears any question types that were not requested (enforces `[]` for unselected types).

#### Function: `_format_prev_questions(prev: dict) → str`

Formats previously generated questions for the modify prompt. One line per question: `[Aptitude] ...`, `[Coding] title: problem...`, `[Interview] ...`.

---

### `graph/resume_pipeline.py`

**Status:** Modified  
**Purpose:** Wires all agent nodes into a compiled `StateGraph` and exposes the public API used by the UI and REST server.

#### Module-level singletons

```python
_CHECKPOINTER   = MemorySaver()
_GRAPH_INSTANCE = None
```

`_CHECKPOINTER` is the `MemorySaver` instance compiled into the graph. It stores LangGraph checkpoints (thread state) in memory. The same instance must be used for both `graph.invoke(initial_state)` and `graph.invoke(Command(resume=...))` — that is how HITL works.

`_GRAPH_INSTANCE` holds the compiled graph. Built once on first access, reused on all subsequent calls.

**Critical:** Both are module-level globals, preserved by Python's module cache across Streamlit reruns. If `importlib.reload(graph.resume_pipeline)` is called, a new `MemorySaver()` replaces the old one, destroying all in-flight HITL thread state. This is why `_reload_pipeline_modules()` must only be called once per Run click, not inside a per-file loop.

#### Function: `build_resume_screening_graph() → CompiledGraph`

Constructs the `StateGraph`:
1. Creates `StateGraph(ResumeScreeningState)`.
2. Adds 7 nodes (supervisor + 6 specialist agents).
3. Adds entry edge: `START → resume_supervisor`.
4. Adds return edges: every specialist agent → `resume_supervisor`.
5. Adds conditional edges: `resume_supervisor → (next node)` via `route_resume_agent`.
6. Compiles with `checkpointer=_CHECKPOINTER`.

#### Function: `get_compiled_graph() → CompiledGraph`

Returns `_GRAPH_INSTANCE`. Calls `build_resume_screening_graph()` on first access, then reuses. Thread-safe for Streamlit's single-threaded model.

#### Function: `run_resume_screening(resume_text, jd_text, question_types=None, thread_id=None, auto_accept=False) → dict`

Main pipeline entry point. Called by both the UI and the REST API.

Parameters:
- `resume_text` — raw text from resume
- `jd_text` — job description text
- `question_types` — `["aptitude", "coding", "interview"]` subset, or `[]` / `None` to skip
- `thread_id` — unique ID for this run. Required for HITL — the same ID must be passed to `resume_question_generation()` to resume the graph.
- `auto_accept` — if `True`, automatically accept any HITL interrupt in a `while` loop. Used by the API server (which cannot do interactive review).

Behaviour:
1. Calls `graph.invoke(initial_state, config={"configurable": {"thread_id": ...}, "recursion_limit": 30})`.
2. If `auto_accept=True`: loops `graph.invoke(Command(resume={"action": "accept", "instruction": ""}), config=...)` until no `__interrupt__` remains.
3. Returns the final state dict.

If `auto_accept=False` and questions are requested, the returned state will have `"__interrupt__"` key when the graph pauses. The UI detects this and stores HITL state.

#### Function: `resume_question_generation(action, instruction, thread_id) → dict`

Resumes a paused graph after HITL review.

Parameters:
- `action` — `"accept"` / `"reject"` / `"modify"`
- `instruction` — user's modification text (only meaningful for `"modify"`)
- `thread_id` — must match the `thread_id` from the original `run_resume_screening()` call (uses the same `_CHECKPOINTER` to find the checkpoint)

Returns the final state, or another interrupted state if `action == "modify"` and the graph pauses again for the next review cycle.

#### Function: `stream_resume_screening(resume_text, jd_text) → Iterator[dict]`

Streaming variant. Yields `{node_name: partial_state_update}` for each completed node. Does not support HITL — `question_types` is always `[]`.

---

### `api/server.py`

**Status:** Modified  
**Purpose:** FastAPI REST gateway. All endpoints auto-accept HITL — the API has no interactive session for human review.

#### Startup

`lifespan()` context manager logs model name and API key status on startup.

#### Request/Response Models

**`ScreenRequest(BaseModel)`**
- `resume_text: str` — raw resume text
- `jd_text: str` — job description text
- `question_types: list[str] = []` — optional; API auto-accepts any generated questions

**`ScreenResponse(BaseModel)`**  
Fields: `status`, `timestamp`, `execution_time_s`, `parsed_resume`, `skill_match`, `project_assessment`, `experience_validation`, `final_ranking`, `questions`, `agent_steps`, `errors`.

#### Endpoint: `GET /health`

Returns `{"status": "healthy", "timestamp": ..., "model": "gpt-4o-mini"}`.

#### Endpoint: `POST /screen`

1. Generates a `thread_id` (UUID).
2. Calls `run_resume_screening(resume_text, jd_text, question_types, thread_id)`.
3. Auto-accepts HITL: `while state.get("__interrupt__"): state = resume_question_generation("accept", "", thread_id)`.
4. Returns `ScreenResponse`.

#### Endpoint: `POST /screen/upload`

1. Saves uploaded file to a temp file.
2. Calls `parse_resume_text.invoke({"file_path": tmp_path})` to extract text.
3. If extraction returns `"Error:"` prefix, raises HTTP 422.
4. Calls `run_resume_screening(resume_text, jd_text, [], thread_id)` — question types always `[]` for file upload.
5. Cleans up temp file in `finally`.

#### Endpoint: `POST /screen/upload/batch`

1. Saves all uploaded files to temp files first.
2. Loops through them sequentially — extracts text, runs pipeline, collects results.
3. Returns summary dict with `total`, `successful`, `failed`, `total_time_s`, and `results` list.
4. Cleans up all temp files in `finally`.

#### Endpoint: `GET /screen/stream`

1. Accepts `resume_text` and `jd_text` as query params.
2. Calls `stream_resume_screening()` and wraps each chunk as a Server-Sent Event.
3. Returns `StreamingResponse` with `media_type="text/event-stream"`.
4. Final event: `{"agent": "PIPELINE", "status": "complete"}`.
5. Error event: `{"agent": "PIPELINE", "status": "error", "error": "..."}`.

---

### `ui/resume_dashboard.py`

**Status:** Modified (major)  
**Purpose:** Streamlit-based interactive dashboard. Dark-themed. Supports paste-text and batch file upload with per-candidate HITL review.

#### Session State Initialisation (top of file)

All session state keys initialised on first load:
- `results`, `batch_results`, `settings_show_key`
- `hitl_pending`, `hitl_questions`, `hitl_thread_id`, `hitl_candidate`, `hitl_mod_count`, `hitl_partial_state`

#### UI Color / HTML Utilities

**`_sc(score) → (text_color, bg_color, bar_color)`**  
Returns a dark-theme color triple for a numeric score: green (≥70), amber (40–69), red (<40).

**`_score_color(score) → str`**  
Returns just the text color (wrapper around `_sc` for backward compat).

**`_rec_color(rec: str) → str`**  
Returns color for a recommendation string: green (Strong Hire), blue (Hire), amber (Consider), red (Reject).

**`_score_card_html(label, score, sublabel) → str`**  
Builds an HTML score card with colored value, progress bar, and label.

#### Pipeline Helper Functions

**`_reload_pipeline_modules()`**  
Runs `importlib.reload()` for all pipeline modules in dependency order:
`core.config → core.resume_config → core.question_config → agents.* (6 modules) → graph.resume_pipeline`

Must only be called once per Run click — never per file in a batch loop. Reloading `graph.resume_pipeline` creates a new `MemorySaver()` instance, destroying all HITL checkpoints from earlier files in the batch.

**`_screen_single(resume_txt, jd, question_types, thread_id) → (state, elapsed_seconds)`**  
Plain wrapper around `run_resume_screening`. Returns the state dict and wall-clock seconds.

**`_extract_text_from_upload(uploaded) → str`**  
Saves the Streamlit `UploadedFile` to a temp file, calls `parse_resume_text.invoke({"file_path": tmp_path})`, cleans up the temp file, and returns the extracted text.

#### Section Renderers (display agent output)

**`_show_skill_match(sm: dict)`**  
Renders the Skill Match tab:
- Score banner with progress bar
- Three columns: Matched (green pills), Partial Match (amber pills with `"JD → Candidate"` labels), Missing (red pills)
- Expandable "All JD Required Skills" list

**`_show_project_assessment(pa: dict)`**  
Renders the Project Assessment tab:
- Score banner + complexity badge (purple/amber/gray)
- Score Justification block
- Three metrics: Resume Projects / Verified on GitHub / Verification Ratio
- Verified and Unverified project pill lists
- Expandable GitHub Activity Notes and Profile Summary

**`_show_experience_validation(ev: dict)`**  
Renders the Experience Validation tab:
- Score banner with relevant years badge
- Assessment text block
- Warnings (if any) or "No concerns" success message

**`_show_final_ranking(fr, key, state)`**  
Renders the Final Ranking tab:
- Score + recommendation banner (color-coded by recommendation)
- Score breakdown table (Skill 35%, Project 40%, Experience 25%, Final)
- Hiring Summary
- Strengths and Concerns columns
- Downloadable markdown report button (uses `st.download_button`)

`key` parameter prevents duplicate widget IDs in batch mode.

**`_show_questions_preview(questions, question_types)`**  
Renders an expandable preview of all generated questions:
- Aptitude: MCQ with 4 options, correct answer highlighted in green
- Coding: difficulty badge (blue/amber/red), problem in code block, example
- Interview: question + collapsible "Listen For" guide

**`_build_questions_markdown(questions, question_types, candidate_name) → str`**  
Builds a downloadable Markdown string of all questions for a candidate. Used by the Questions tab download button.

**`_show_questions_tab(state, result_key="")`**  
The main Questions tab renderer. Handles two modes:

*Batch mode* (`result_key` non-empty):
- Checks `st.session_state["hitl_pending_map"].get(result_key)`

*Single paste-text mode* (`result_key` empty):
- Checks `st.session_state["hitl_pending"]`

When HITL is pending: renders inline panel with:
- Accept button → calls `resume_question_generation("accept", "", thread_id)` → `_apply_result(final_state)`
- Reject button → calls `resume_question_generation("reject", "", thread_id)` → `_apply_result(final_state)`
- Modify path: text area for instruction → calls `resume_question_generation("modify", instruction, thread_id)` → if `__interrupt__` again, updates pending state; else `_apply_result(final_state)`

All buttons use `_rk = result_key or candidate_name` as widget key suffix to prevent `DuplicateWidgetID` errors across multiple candidates.

When HITL is not pending: shows questions preview and download button.

**`_show_parsed_result(parsed, state, result_key="")`**  
Top-level result renderer for a single candidate. Creates 8 tabs:
1. **Parsed Resume** — candidate card with name, experience, education; skills list; GitHub + portfolio links
2. **Skill Match** — calls `_show_skill_match`
3. **Project Assessment** — calls `_show_project_assessment`
4. **Experience** — calls `_show_experience_validation`
5. **Final Ranking** — calls `_show_final_ranking`
6. **Questions** (or "Questions — HITL Pending") — calls `_show_questions_tab`
7. **Agent Steps** — ordered list of all `agent_steps`
8. **Errors & Debug** — error list + full state JSON in expander

#### Run Button Logic

**Paste-text flow** (when `input_mode == "Paste text"`):
1. `_reload_pipeline_modules()` — once
2. Generate `thread_id`
3. Call `_screen_single(resume_text, jd_text, _selected_question_types, thread_id)` inside `st.spinner`
4. If `final_state.get("__interrupt__")`:
   - Set `hitl_pending=True`, `hitl_thread_id`, `hitl_questions`, `hitl_candidate`, `hitl_mod_count` in session state
   - Set `results = final_state` (so all agent tabs visible during HITL)
5. Else: `results = final_state`
6. `_show_parsed_result(parsed, results)`

**Batch file upload flow** (when `input_mode == "Upload file(s)"`):
1. `_reload_pipeline_modules()` — once before loop
2. `st.session_state["hitl_pending_map"] = {}` — fresh map per Run
3. Loop over uploaded files with progress tracker:
   - Extract text → `_screen_single(text, jd, question_types, thread_id)` → get `(state, elapsed)`
   - If `state.get("__interrupt__")`:
     - `interrupt_value = state["__interrupt__"][0].value`
     - `hitl_pending_map[f"{idx}_{uf.name}"] = {"thread_id": _tid, "questions": ..., "candidate": ..., "mod_count": ..., "result_idx": len(batch_results)}`
     - Append to `batch_results` with the interrupted state (all agent results are still there)
     - Continue loop — do NOT call `st.rerun()` here
   - Else: append to `batch_results` normally
4. After loop: render ranking table + per-candidate expanders with `_show_parsed_result(..., result_key=f"{idx}_{filename}")`

---

## Shared State Reference

All fields in `ResumeScreeningState` — see [core/resume_config.py](#coreresume_configpy) for full definitions.

Quick cheat sheet for reading the final state dict from `run_resume_screening()`:

```python
state["parsed_resume"]          # dict — ParsedResume fields
state["skill_match"]            # dict — SkillMatch fields
state["project_assessment"]     # dict — ProjectAssessment fields
state["experience_validation"]  # dict — ExperienceValidation fields
state["final_ranking"]          # dict — FinalRanking fields (includes "report" markdown)
state["questions"]              # dict — GeneratedQuestions fields (empty {} if not generated)
state["hitl_action"]            # "accept" | "reject" | "modify" | ""
state["modification_count"]     # int
state["agent_steps"]            # list[str] — full ordered audit trail
state["errors"]                 # list[str] — non-fatal errors
state.get("__interrupt__")      # list of Interrupt objects if graph paused for HITL
```

Accessing nested data:
```python
name       = state["parsed_resume"]["name"]
score      = state["final_ranking"]["final_score"]
rec        = state["final_ranking"]["recommendation"]
report_md  = state["final_ranking"]["report"]
aptitude   = state["questions"]["aptitude"]  # list of {"question", "options", "answer"}
```

---

## Streamlit Session State Keys

| Key | Type | Set by | Purpose |
|---|---|---|---|
| `results` | `dict` | Run button | State from the most recent single-resume pipeline run |
| `batch_results` | `list[dict]` | Run button | One entry per uploaded file: `{filename, status, state, elapsed}` |
| `hitl_pending` | `bool` | Run button | `True` when paste-text resume is paused at interrupt |
| `hitl_thread_id` | `str` | Run button | LangGraph thread ID for the paused single-resume run |
| `hitl_questions` | `dict` | Run button | Questions waiting for review (single mode) |
| `hitl_candidate` | `str` | Run button | Candidate name for display during HITL |
| `hitl_mod_count` | `int` | Run button | Modify loop counter (max 3) |
| `hitl_partial_state` | `dict` | Run button | Full graph state at interrupt point |
| `hitl_pending_map` | `dict[str, dict]` | Run button | Per-candidate HITL state for batch mode, keyed by `"{idx}_{filename}"` |
| `settings_show_key` | `bool` | Settings popover | Whether to show API key in plaintext |

`hitl_pending_map` entry structure:
```python
{
  "thread_id": "uuid-string",
  "questions": {"aptitude": [...], "coding": [...], "interview": [...]},
  "candidate": "Candidate Name",
  "mod_count": 0,
  "result_idx": 2,  # index into batch_results list
}
```

---

## Environment Variables

Create `pipeline/.env`:

```
OPENAI_API_KEY=sk-...
GITHUB_TOKEN=ghp_...       # optional — used by Project Assessment for GitHub API calls
```

**`OPENAI_API_KEY`** — required. Used by every agent that calls `ChatOpenAI`. Can also be set via the ⚙️ settings popover in the UI (writes to `os.environ` for the current session only).

**`GITHUB_TOKEN`** — optional. Increases GitHub API rate limit from 60 req/hr (unauthenticated) to 5000 req/hr. Without it, the Project Assessment agent may hit rate limits on large batches.

**Security:** The `.env` file contains real credentials and must never be committed to git. The `.gitignore` must include `.env` and `__pycache__/`.

---

## Known Limitations

- **HITL is interactive only.** The REST API auto-accepts questions. Only the Streamlit UI supports Accept/Reject/Modify review.
- **In-memory checkpoints.** `MemorySaver` stores checkpoints in the Python process. Restarting the Streamlit server clears all HITL state — any paused pipelines are lost.
- **Question generation skipped for Reject.** The Supervisor always routes Reject candidates to END regardless of which question types are selected.
- **Maximum 3 Modify loops per candidate.** After 3 modifications, the Supervisor forces END and keeps the last generated questions.
- **Sequential batch processing.** Both the UI and API process batch files one at a time. There is no parallelism.
- **Streaming mode has no HITL and no questions.** `GET /screen/stream` always passes `question_types=[]`.
- **OCR quality depends on scan resolution.** Low-resolution scanned PDFs (< 200 DPI) may produce garbled text. The 2× zoom in `_render_page_to_array` mitigates this for most cases.
- **GitHub API rate limits.** Without a `GITHUB_TOKEN`, the unauthenticated rate limit (60 req/hr) can be exhausted in large batch runs. The agent detects API errors and returns default verification values rather than crashing.
