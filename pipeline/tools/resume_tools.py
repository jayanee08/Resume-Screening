"""
tools/resume_tools.py — Resume File Parsing Tools

parse_resume_text: Extracts plain text from a resume file.

Supported inputs:
    .pdf        — PyMuPDF embedded text extraction (fast, no OCR needed for
                  Word/Google Docs/LibreOffice-generated PDFs); OCR fallback
                  only when a page has no embedded text (scanned PDFs).
    .docx/.doc  — text extracted via python-docx (no OCR needed)
    .jpg/.jpeg/.png/.bmp/.tiff — direct image OCR via PaddleOCR
    .txt/.md    — plain UTF-8 read

Strategy for PDFs:
    Most resumes are exported from Word/Google Docs and have a full text layer.
    PyMuPDF's page.get_text() extracts that layer directly — no model needed.
    For pages with fewer than 50 chars (i.e. purely scanned/image pages),
    we render the page at 2× zoom and run PaddleOCR as a fallback.
"""

import json
import logging
import re
import numpy as np
from pathlib import Path

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy OCR singleton — only initialised when a page actually needs OCR
# ---------------------------------------------------------------------------

_ocr_instance = None
_ocr_init_failed = False   # set True once so we don't retry a broken install


def _get_ocr():
    """Return a cached PaddleOCR instance, trying multiple constructor signatures."""
    global _ocr_instance, _ocr_init_failed

    if _ocr_init_failed:
        return None

    if _ocr_instance is None:
        try:
            from paddleocr import PaddleOCR
            logger.info("[OCR] Initialising PaddleOCR...")

            # Try newest API first (no show_log), then older APIs in order.
            # PaddleOCR 3.x removed show_log; 2.x accepted it.
            # Catch Exception broadly — different versions raise different types.
            for kwargs in [
                {"use_angle_cls": True, "lang": "en"},
                {"use_angle_cls": True, "lang": "en", "show_log": False},
                {"lang": "en"},
                {},
            ]:
                try:
                    _ocr_instance = PaddleOCR(**kwargs)
                    logger.info(f"[OCR] PaddleOCR ready (kwargs={kwargs})")
                    break
                except Exception as e:
                    logger.warning(f"[OCR] Attempt failed with {kwargs}: {e}")

            if _ocr_instance is None:
                logger.error("[OCR] All PaddleOCR init attempts failed — OCR disabled")
                _ocr_init_failed = True

        except ImportError:
            logger.error("[OCR] paddleocr not installed — OCR disabled")
            _ocr_init_failed = True

    return _ocr_instance


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ocr_image_array(img_array: np.ndarray) -> str:
    """Run PaddleOCR on a numpy H×W×3 uint8 array; return plain text."""
    ocr = _get_ocr()
    if ocr is None:
        return ""

    try:
        result = ocr.ocr(img_array, cls=True)
    except Exception as e:
        logger.warning(f"[OCR] ocr() call failed: {e}")
        return ""

    if not result:
        return ""

    lines = []
    for block in result:
        if not block:
            continue
        for detection in block:
            try:
                text, confidence = detection[1]
                if confidence > 0.5 and text.strip():
                    lines.append(text.strip())
            except (IndexError, TypeError, ValueError):
                continue

    return "\n".join(lines)


def _render_page_to_array(page) -> np.ndarray:
    """Render a PyMuPDF page at 2× zoom into a numpy image array."""
    import fitz
    mat = fitz.Matrix(2.0, 2.0)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def _extract_pdf(path: Path) -> str:
    """
    Extract text from a PDF.

    Strategy per page:
      1. Use PyMuPDF page.get_text() — instant, no model needed.
      2. If the page yields < 50 chars (image-only page), fall back to PaddleOCR.
    """
    import fitz

    doc   = fitz.open(str(path))
    pages = []

    for page_num, page in enumerate(doc):
        embedded = page.get_text().strip()

        if len(embedded) >= 50:
            # Good embedded text — use it directly
            pages.append(embedded)
            logger.info(f"[PDF] Page {page_num+1}/{len(doc)} — {len(embedded)} chars (embedded text)")
        else:
            # Likely a scanned/image page — try OCR
            logger.info(f"[PDF] Page {page_num+1}/{len(doc)} — sparse text, attempting OCR...")
            img_array = _render_page_to_array(page)
            ocr_text  = _ocr_image_array(img_array)
            result    = ocr_text or embedded   # keep what we have if OCR also fails
            if result:
                pages.append(result)
            logger.info(f"[PDF] Page {page_num+1}/{len(doc)} — {len(result)} chars (OCR)")

    doc.close()
    return "\n\n".join(pages)


def _extract_image(path: Path) -> str:
    """OCR a standalone image file (JPEG, PNG, etc.)."""
    try:
        import cv2
        img_array = cv2.imread(str(path))
        if img_array is None:
            raise ValueError(f"cv2 could not read: {path}")
        return _ocr_image_array(img_array)
    except ImportError:
        # cv2 not available — read via PIL if present
        try:
            from PIL import Image
            img = Image.open(str(path)).convert("RGB")
            img_array = np.array(img)
            return _ocr_image_array(img_array)
        except ImportError:
            raise RuntimeError("Neither opencv-python nor Pillow is installed; cannot OCR images")


def _extract_docx(path: Path) -> str:
    """Extract text from an editable Word document via python-docx."""
    from docx import Document
    doc = Document(str(path))
    return "\n".join(para.text for para in doc.paragraphs).strip()


# =============================================================================
# TOOL — fetch_github_repos  (Agent 4 — Project Assessment)
# =============================================================================

@tool
def fetch_github_repos(github_url: str) -> dict:
    """
    Fetch public repositories for a GitHub user from their profile URL.

    Calls the GitHub REST API (respects GITHUB_TOKEN env var for higher rate limits).
    Returns up to 30 most-recently-updated repos with name, description, language,
    stars, topics, and last-updated timestamp.
    """
    import os
    import urllib.request
    import urllib.error

    match = re.search(r"github\.com/([^/?\s#]+)", github_url)
    if not match:
        return {"error": f"Cannot extract GitHub username from URL: {github_url!r}"}

    username = match.group(1)
    token    = os.getenv("GITHUB_TOKEN", "")
    headers  = {
        "Accept":     "application/vnd.github.v3+json",
        "User-Agent": "resume-screener/1.0",
    }
    if token:
        headers["Authorization"] = f"token {token}"

    api_url = f"https://api.github.com/users/{username}/repos?sort=updated&per_page=30"
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            repos = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return {"error": f"GitHub API returned HTTP {e.code}: {e.reason}"}
    except Exception as e:
        return {"error": f"GitHub request failed: {e}"}

    return {
        "username":   username,
        "repo_count": len(repos),
        "repos": [
            {
                "name":        r["name"],
                "full_name":   r.get("full_name", ""),
                "description": r.get("description") or "",
                "language":    r.get("language") or "Unknown",
                "stars":       r.get("stargazers_count", 0),
                "forks":       r.get("forks_count", 0),
                "topics":      r.get("topics", []),
                "updated_at":  r.get("updated_at", ""),
                "html_url":    r.get("html_url", ""),
            }
            for r in repos
        ],
    }


# =============================================================================
# TOOL — score_git_repository  (Agent 4 — Project Assessment)
# =============================================================================

@tool
def score_git_repository(repo_full_name: str) -> dict:
    """
    Fetch quality signals for a specific GitHub repository.

    repo_full_name: "username/repo-name" (e.g. "johndoe/rag-chatbot")

    Returns: README presence and size, recent commit count, language breakdown,
    stars, forks, open issues, topics, and repo size.
    Useful for assessing whether a project is actively maintained and well-documented.
    """
    import os
    import base64
    import urllib.request
    import urllib.error

    token   = os.getenv("GITHUB_TOKEN", "")
    headers = {
        "Accept":     "application/vnd.github.v3+json",
        "User-Agent": "resume-screener/1.0",
    }
    if token:
        headers["Authorization"] = f"token {token}"

    def _get(path: str):
        url = f"https://api.github.com/repos/{repo_full_name}{path}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read()), None
        except urllib.error.HTTPError as e:
            return None, f"HTTP {e.code}"
        except Exception as e:
            return None, str(e)

    repo, err = _get("")
    if err:
        return {"error": f"Could not fetch repo '{repo_full_name}': {err}"}

    # Fetch README (may not exist)
    readme_data, _  = _get("/readme")
    has_readme      = readme_data is not None
    readme_length   = 0
    if has_readme and readme_data and readme_data.get("content"):
        try:
            readme_length = len(
                base64.b64decode(readme_data["content"]).decode("utf-8", errors="ignore")
            )
        except Exception:
            pass

    # Recent commits — fetch last 10 to gauge activity
    commits, _    = _get("/commits?per_page=10")
    recent_commits = len(commits) if commits else 0

    # Language breakdown
    languages, _ = _get("/languages")

    return {
        "name":                 repo.get("name"),
        "description":          repo.get("description") or "",
        "stars":                repo.get("stargazers_count", 0),
        "forks":                repo.get("forks_count", 0),
        "open_issues":          repo.get("open_issues_count", 0),
        "size_kb":              repo.get("size", 0),
        "has_readme":           has_readme,
        "readme_length_chars":  readme_length,
        "recent_commits_count": recent_commits,
        "languages":            languages or {},
        "topics":               repo.get("topics", []),
        "created_at":           repo.get("created_at", ""),
        "updated_at":           repo.get("updated_at", ""),
    }


# =============================================================================
# TOOL — assess_skill_compatibility  (Agent 3 — Skill Intelligence)
# =============================================================================

@tool
def assess_skill_compatibility(
    candidate_skills: list[str],
    jd_skills:        list[str],
) -> dict:
    """
    Use LLM domain knowledge to assess compatibility between candidate skills and JD requirements.

    No hardcoded rules — the LLM applies real-world technology knowledge to classify
    each JD skill against the candidate's skill set.

    Returns a dict keyed by each JD skill with:
        best_candidate_match: str | null  — the closest candidate skill
        is_exact_match:       bool        — True ONLY for the same technology
        similarity_tier:      str         — "exact" | "related" | "partial" | "none"
        weight:               float       — 1.00 | 0.65 | 0.45 | 0.00
        reasoning:            str         — one-sentence explanation
    """
    if not candidate_skills or not jd_skills:
        return {"error": "Empty skill list — provide both candidate_skills and jd_skills"}

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

    prompt = f"""You are an expert technical recruiter assessing skill compatibility.

JD Required Skills: {jd_skills}
Candidate's Skills: {candidate_skills}

For EACH JD skill, find the best matching candidate skill and classify the relationship.

CLASSIFICATION TIERS:
- "exact"   (weight=1.00): SAME technology. Spelling/capitalisation variations are exact.
                           e.g. PostgreSQL→PostgreSQL, Java→Java, Postgres→PostgreSQL, JS→JavaScript
- "related" (weight=0.65): Closely related technology in the SAME specific domain, easy to transfer.
                           e.g. MySQL for PostgreSQL (both SQL RDBMS)
                              Azure for AWS (both major cloud platforms)
                              MariaDB for MySQL (same codebase fork)
                              React for Vue (both JS component frameworks)
- "partial" (weight=0.45): Same broad category but meaningfully different paradigm or ecosystem.
                           e.g. Python for Java (both OOP languages, different runtime)
                              MongoDB for PostgreSQL (both databases, SQL vs NoSQL)
                              GCP for AWS (cloud, but larger re-learning curve)
- "none"    (weight=0.00): No relevant skill in that domain at all.
                           e.g. Excel for Java, Word for PostgreSQL, Photoshop for Docker

Return ONLY valid JSON — no markdown fences, no text outside the JSON object:
{{
  "<jd_skill_name>": {{
    "best_candidate_match": "<candidate skill name, or null if none>",
    "is_exact_match": <true if tier is "exact", false otherwise>,
    "similarity_tier": "<exact|related|partial|none>",
    "weight": <1.00|0.65|0.45|0.00>,
    "reasoning": "<one sentence explanation>"
  }}
}}"""

    response = llm.invoke(prompt)
    text = response.content.strip()

    # Strip markdown code fences if the LLM wraps the JSON
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try extracting the JSON object from mixed content
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        return {"error": f"Failed to parse LLM assessment: {text[:300]}"}


# =============================================================================
# TOOL — parse_resume_text  (Agent 2 — Resume Parser)
# =============================================================================

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
_TEXT_EXTS  = {".txt", ".md", ".rtf", ""}


@tool
def parse_resume_text(file_path: str) -> str:
    """
    Extract plain text from a resume file.

    Supports:
        .pdf          — PyMuPDF embedded text (+ PaddleOCR fallback for scanned pages)
        .docx / .doc  — python-docx
        .jpg / .png / .bmp / .tiff — PaddleOCR image OCR
        .txt / .md    — plain UTF-8 read

    Returns extracted text, or a string starting with 'Error:' on failure.
    Never raises — callers check for the 'Error:' prefix.
    """
    logger.info(f"[TOOL] parse_resume_text → {file_path}")

    try:
        path   = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            text = _extract_pdf(path)
            logger.info(f"[TOOL] PDF done — {len(text)} chars from {path.name}")
            return text or "Error: PDF contained no extractable text"

        elif suffix in (".docx", ".doc"):
            text = _extract_docx(path)
            logger.info(f"[TOOL] DOCX done — {len(text)} chars")
            return text or "Error: DOCX contained no text"

        elif suffix in _IMAGE_EXTS:
            text = _extract_image(path)
            logger.info(f"[TOOL] Image OCR done — {len(text)} chars")
            return text or "Error: image contained no recognisable text"

        elif suffix in _TEXT_EXTS:
            text = path.read_text(encoding="utf-8").strip()
            logger.info(f"[TOOL] Plain text read — {len(text)} chars")
            return text

        else:
            msg = f"Unsupported file type '{suffix}'. Supported: .pdf, .docx, .jpg, .png, .txt"
            logger.warning(f"[TOOL] {msg}")
            return msg

    except FileNotFoundError:
        msg = f"Error: file not found at '{file_path}'"
        logger.error(f"[TOOL] {msg}")
        return msg

    except Exception as e:
        msg = f"Error: failed to parse resume — {e}"
        logger.error(f"[TOOL] {msg}", exc_info=True)
        return msg
