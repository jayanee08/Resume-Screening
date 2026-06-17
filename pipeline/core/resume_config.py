"""
core/resume_config.py — State Schema, Config, and Question Schemas for Resume Screening Pipeline

State fields:
    resume_text   → input: raw text from a resume file
    jd_text       → input: job description text
    parsed_resume → Agent 2 output: structured candidate data
    next_agent    → Supervisor control: name of next node to run
    agent_steps   → Audit: append-only log of every agent action
    errors        → Audit: append-only non-fatal error log
"""

import operator
from typing import Annotated, Any
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field


# -----------------------------------------------------------------------------
# ParsedResume — structured output schema for the LLM
# Used with ChatOpenAI.with_structured_output(ParsedResume)
# -----------------------------------------------------------------------------

class ParsedResume(BaseModel):
    """Structured data extracted from a resume by the parser agent."""

    name: str = Field(description="Full name of the candidate")
    skills: list[str] = Field(description="Technical and soft skills listed in the resume")
    experience_years: float = Field(description="Total years of professional experience; 0 if unclear")
    projects: list[str] = Field(description="Project names or titles mentioned in the resume")
    github_url: str = Field(
        default="",
        description=(
            "GitHub profile or repository URL — ONLY if the URL contains 'github.com'. "
            "Empty string otherwise. Never put Netlify, Vercel, or personal sites here."
        ),
    )
    portfolio_urls: list[str] = Field(
        default=[],
        description=(
            "All non-GitHub links found in the resume: personal websites, portfolio sites, "
            "Netlify/Vercel/Heroku deployments, project demos, LinkedIn, etc. "
            "Do NOT include github.com URLs here — those go in github_url."
        ),
    )
    education: list[str] = Field(default=[], description="Degrees and institutions, e.g. ['B.Tech CS, IIT 2022']")
    graduation_year: int = Field(default=0, description="Most recent graduation year; 0 if not found")


class ProjectAssessment(BaseModel):
    """Project depth and GitHub verification result from Agent 4."""

    project_score: int = Field(
        description=(
            "Project quality score 0–100 based SOLELY on technical depth, architecture, "
            "technologies used, problem complexity, and JD alignment. "
            "GitHub verification, commit activity, and repository health have NO influence on this score."
        )
    )
    complexity: str = Field(
        description=(
            "'High' (ML systems, distributed architectures, production APIs, RAG pipelines), "
            "'Medium' (full-stack web apps, REST APIs, data pipelines), "
            "'Low' (tutorial clones, simple CRUD, hello-world scripts). "
            "Assessed from project descriptions and JD relevance — not from GitHub."
        )
    )
    score_justification: str = Field(
        default="",
        description=(
            "Detailed explanation of the project_score: technical strengths and weaknesses, "
            "depth of engineering, architectural decisions observed, and relevance to the target JD."
        )
    )
    verified_count: int = Field(
        default=0,
        description="Number of resume projects confirmed to exist in the candidate's GitHub repositories"
    )
    total_projects: int = Field(
        default=0,
        description="Total projects listed in the resume"
    )
    verification_ratio: float = Field(
        default=0.0,
        description="verified_count / total_projects; 0.0 if no GitHub URL was provided or API unavailable"
    )
    matched_projects: list[str] = Field(
        default=[],
        description="Verified matches formatted as 'Resume Project → github_repo_name'"
    )
    unverified_projects: list[str] = Field(
        default=[],
        description="Resume projects with no matching GitHub repository found"
    )
    git_feedback: str = Field(
        default="",
        description=(
            "Observations about the GitHub profile: commit activity, README quality, repo completeness. "
            "Independent of project_score — purely an authenticity and activity signal."
        )
    )
    github_summary: str = Field(
        default="",
        description="Overall GitHub profile assessment: languages, activity level, profile health"
    )


class ExperienceValidation(BaseModel):
    """Experience relevance assessment produced by Agent 5."""

    summary: str = Field(
        description=(
            "Write your assessment first: which parts of the candidate's experience "
            "are relevant to the JD role, how many years that accounts for, and how well "
            "it aligns with what the JD requires."
        )
    )
    relevant_years: float = Field(
        description=(
            "Total years of experience directly relevant to the JD role. "
            "Irrelevant roles are excluded. 0 for freshers with no work experience."
        )
    )
    consistency_score: int = Field(
        description=(
            "Score 0–100 based ONLY on how relevant the candidate's experience is to the JD. "
            "80–100: strong relevant experience. "
            "50–79: moderate relevant experience. "
            "30–49: fresher or very little relevant experience. "
            "0–29: no relevant experience at all."
        )
    )
    warnings: list[str] = Field(
        default=[],
        description=(
            "Flag ONLY if the candidate's work experience is entirely unrelated to the JD domain. "
            "Empty list for freshers or candidates with relevant experience."
        )
    )


class FinalRanking(BaseModel):
    """Final candidate evaluation produced by Agent 6."""

    final_score: int = Field(
        description="Holistic weighted score 0–100 across all agents"
    )
    recommendation: str = Field(
        description="One of: 'Strong Hire', 'Hire', 'Consider', 'Reject'"
    )
    hiring_summary: str = Field(
        description="2–3 sentence hiring recommendation explaining the verdict"
    )
    strengths: list[str] = Field(
        default=[],
        description="3–5 key candidate strengths drawn from all agent outputs"
    )
    concerns: list[str] = Field(
        default=[],
        description="Key gaps or concerns (empty list if none)"
    )
    report: str = Field(
        default="",
        description="Full markdown evaluation report for download"
    )


class SkillMatch(BaseModel):
    """Semantic skill matching result produced by the Skill Intelligence Agent."""

    match_score: int = Field(
        description="Overall skill match score 0–100. matched=1.00 weight, partial=0.60 weight, missing=0.00 weight"
    )
    matched_skills: list[str] = Field(
        description="JD required skills where the candidate has the EXACT same technology (is_exact_match=True)"
    )
    partial_skills: list[str] = Field(
        description="JD required skills covered by a RELATED technology in the same domain (is_exact_match=False, score >= 0.60)"
    )
    partial_details: list[str] = Field(
        description="Human-readable mapping for each partial match, e.g. ['PostgreSQL → MySQL', 'AWS → Azure']"
    )
    missing_skills: list[str] = Field(
        description="JD required skills with no relevant knowledge in the resume (score < 0.60)"
    )
    jd_skills_extracted: list[str] = Field(
        description="All required skills extracted from the job description"
    )


# -----------------------------------------------------------------------------
# ResumeScreeningState — shared baton passed between all agents
# -----------------------------------------------------------------------------

class ResumeScreeningState(MessagesState):
    """
    Shared state for the resume screening pipeline.

    Who fills what:
        (pipeline runner)       → resume_text, jd_text
        resume_supervisor       → next_agent
        resume_parser_agent     → parsed_resume
    """

    # --- Inputs (set before graph.invoke()) ---
    resume_text: str        # raw text extracted from resume file
    jd_text:     str        # job description text

    # --- Agent 2 output ---
    parsed_resume: dict[str, Any]   # ParsedResume serialised to dict

    # --- Agent 3 output ---
    skill_match: dict[str, Any]     # SkillMatch serialised to dict

    # --- Agent 4 output ---
    project_assessment: dict[str, Any]   # ProjectAssessment serialised to dict

    # --- Agent 5 output ---
    experience_validation: dict[str, Any]  # ExperienceValidation serialised to dict

    # --- Agent 6 output ---
    final_ranking: dict[str, Any]          # FinalRanking serialised to dict

    # --- Agent 7 output + HITL control ---
    question_types:            list[str]        # ["aptitude", "coding", "interview"] — set before graph.invoke()
    questions:                 dict[str, Any]   # GeneratedQuestions serialised to dict; {} until generated
    hitl_action:               str              # "accept" | "reject" | "modify" | "" — set by agent after interrupt
    modification_instruction:  str              # user's feedback when hitl_action == "modify"
    modification_count:        int              # how many modify loops have run (max 3)

    # --- Supervisor control ---
    next_agent:         str    # which node runs next
    screening_complete: bool   # True when all agents are done

    # --- Audit trail ---
    agent_steps: Annotated[list[str], operator.add]   # appended, never overwritten
    errors:      Annotated[list[str], operator.add]


# -----------------------------------------------------------------------------
# ResumeAgentNames — string constants; avoids typo bugs in routing
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Question schemas — merged from question_config.py
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# ResumeAgentNames — string constants; avoids typo bugs in routing
# -----------------------------------------------------------------------------

class ResumeAgentNames:
    SUPERVISOR            = "resume_supervisor"
    RESUME_PARSER         = "resume_parser_agent"
    SKILL_INTELLIGENCE    = "skill_intelligence_agent"
    PROJECT_ASSESSMENT    = "project_assessment_agent"
    EXPERIENCE_VALIDATOR  = "experience_validation_agent"
    FINAL_RANKER          = "ranking_agent"
    QUESTION_GENERATOR    = "question_generator_agent"
    END                   = "END"
