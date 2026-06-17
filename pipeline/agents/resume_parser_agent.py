"""
agents/resume_parser_agent.py — Resume Parser Agent (Agent 2)

Execution order in the resume pipeline:
    1. resume_supervisor     → routes here first (no parsed_resume yet)
    2. resume_parser_agent   → THIS FILE — ReAct loop + structured extraction
    3. resume_supervisor     → sees parsed_resume filled → routes to END (for now)

Internal pattern — ReAct (Reason → Act → Observe):
    1. Build messages: [SystemMessage, HumanMessage(resume only — JD excluded to prevent hallucination)]
    2. llm.bind_tools([parse_resume_text]) — LLM can call tools if needed
    3. Loop up to MAX_ITERATIONS:
          response = llm_with_tools.invoke(messages)
          if response.tool_calls → execute each tool → append ToolMessage → continue
          if no tool_calls       → break (reasoning complete)
    4. Final structured extraction: llm.with_structured_output(ParsedResume).invoke(messages)
"""

import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from core.resume_config import ParsedResume, ResumeScreeningState
from core.config import settings
from tools.resume_tools import parse_resume_text

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 5

# Tools this agent can call during the ReAct loop.
# parse_resume_text is available if the LLM needs to re-extract from a file path.
# Add more tools here as the agent's capabilities grow.
_TOOLS    = [parse_resume_text]
_TOOL_MAP = {t.name: t for t in _TOOLS}

_SYSTEM_PROMPT = """You are a precise resume parser. Extract structured information ONLY from the resume text provided.

You have access to a parse_resume_text tool in case you need to extract text from a file path.
If the resume content is already provided as plain text, analyze it directly — no tool call needed.

CRITICAL GROUNDING RULES — read carefully before extracting:
1. ONLY extract information that is EXPLICITLY written in the resume text.
2. NEVER infer, assume, or add skills based on the person's profession, job title, or your general knowledge.
3. NEVER extract skills from the job description — the JD is shown only so you know the context; it is NOT a source of candidate skills.
4. A doctor's resume → extract only what is literally listed (e.g. medical software, Excel, SPSS). Do NOT add Java, SQL, or any tech just because doctors "sometimes use" those tools.
5. If a skill is not clearly stated in the resume text, DO NOT include it. When in doubt, leave it out.
6. skills must come word-for-word (or obvious abbreviation) from the resume. No inference.

Extraction rules:
- skills: technical skills, tools, frameworks, software, and programming languages EXPLICITLY listed in the resume — nothing else
- experience_years: total professional work experience in years stated in the resume; use 0 if not mentioned
- projects: list project titles only — no descriptions; only projects explicitly named in the resume
- education: each entry as "Degree, Institution Year" format, only from the resume text
- graduation_year: most recent graduation year stated in the resume; 0 if not found

URL CLASSIFICATION — read every link in the resume and sort it into exactly one bucket:

  github_url:
    • Set ONLY if the URL contains "github.com" — e.g. https://github.com/username
    • One URL at most. If there are multiple github.com links, pick the profile URL.
    • Leave as empty string "" if no github.com link exists in the resume.
    • NEVER put a Netlify, Vercel, Heroku, personal site, or any other URL here.

  portfolio_urls:
    • ALL other links found in the resume that are NOT github.com.
    • Includes: personal websites, Netlify (*.netlify.app), Vercel (*.vercel.app),
      Heroku (*.herokuapp.com), project demos, LinkedIn, Behance, Dribbble, etc.
    • Example: https://mellifluous-dragon-fba241.netlify.app → portfolio_urls, NOT github_url.
    • Empty list [] if no such links exist.

WRONG:  github_url = "https://mellifluous-dragon-fba241.netlify.app"
RIGHT:  github_url = ""
        portfolio_urls = ["https://mellifluous-dragon-fba241.netlify.app"]
"""


# =============================================================================
# AGENT NODE
# =============================================================================

def resume_parser_agent_node(state: ResumeScreeningState) -> dict:
    """
    ReAct-pattern resume parser.

    Reason → Act (tool calls) → Observe (ToolMessage) → repeat → structured output.

    Args:
        state: full shared pipeline state

    Returns:
        Partial state update with parsed_resume, agent_steps, and any errors.
    """
    logger.info("[RESUME PARSER] Starting ReAct extraction loop...")

    resume_text = state.get("resume_text", "")

    if not resume_text.strip():
        logger.warning("[RESUME PARSER] resume_text is empty — skipping LLM call")
        return {
            "parsed_resume": {},
            "agent_steps":   ["RESUME PARSER → skipped: empty resume_text"],
            "errors":        ["Resume Parser: resume_text was empty"],
        }

    try:
        llm            = ChatOpenAI(model=settings.llm_model, temperature=0.0)
        llm_with_tools = llm.bind_tools(_TOOLS)

        # ── Initial message list ──────────────────────────────────────────────
        # NOTE: jd_text is intentionally excluded here. The parser reads ONLY
        # the resume. Sending the JD causes the LLM to confuse JD requirements
        # with actual candidate skills (hallucination). Skill matching against
        # the JD is Agent 3's responsibility, not the parser's.
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Resume text to parse:\n\n{resume_text}"),
        ]

        tools_called = []

        # ── ReAct loop: Reason → Act → Observe ───────────────────────────────
        for i in range(MAX_ITERATIONS):
            logger.info(f"[RESUME PARSER] Iteration {i + 1}/{MAX_ITERATIONS}")

            response = llm_with_tools.invoke(messages)
            messages.append(response)   # AIMessage — may contain tool_calls

            if not response.tool_calls:
                logger.info("[RESUME PARSER] No tool calls — reasoning complete")
                break

            # Act: execute every tool the LLM requested
            for tool_call in response.tool_calls:
                name = tool_call["name"]
                args = tool_call["args"]
                logger.info(f"[RESUME PARSER] → calling tool '{name}' with args={args}")

                tool_result = _TOOL_MAP[name].invoke(args)
                tools_called.append(name)

                # Observe: feed result back as ToolMessage
                messages.append(ToolMessage(
                    content      = str(tool_result),
                    tool_call_id = tool_call["id"],
                ))
                logger.info(f"[RESUME PARSER] ← tool '{name}' returned {len(str(tool_result))} chars")

        # ── Final structured extraction ───────────────────────────────────────
        # Accumulated messages (including any ToolMessages) give the LLM full context.
        parser = llm.with_structured_output(ParsedResume)
        parsed: ParsedResume = parser.invoke(messages)

        logger.info(
            f"[RESUME PARSER] Done: name={parsed.name!r} | "
            f"skills={len(parsed.skills)} | experience={parsed.experience_years}y"
        )

        step = (
            f"RESUME PARSER → extracted: name={parsed.name!r}, "
            f"{len(parsed.skills)} skills, {parsed.experience_years}y experience"
        )
        if tools_called:
            step += f" (tools used: {', '.join(tools_called)})"

        return {
            "parsed_resume": parsed.model_dump(),
            "agent_steps":   [step],
        }

    except Exception as e:
        logger.error(f"[RESUME PARSER] Failed: {e}", exc_info=True)
        return {
            "parsed_resume": {},
            "agent_steps":   [f"RESUME PARSER → failed: {e}"],
            "errors":        [f"Resume Parser error: {e}"],
        }