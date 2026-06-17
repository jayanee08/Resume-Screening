"""
ui/resume_dashboard.py — Resume Screening Dashboard

Run with:
    streamlit run ui/resume_dashboard.py
"""

import os
import sys
import time
import tempfile
import shutil
import logging
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

import streamlit as st

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title            = "Resume Screener",
    page_icon             = "📋",
    layout                = "wide",
    initial_sidebar_state = "collapsed",
)

if "results"            not in st.session_state: st.session_state["results"]            = {}
if "batch_results"      not in st.session_state: st.session_state["batch_results"]      = []
if "settings_show_key"  not in st.session_state: st.session_state["settings_show_key"]  = False
if "hitl_pending"       not in st.session_state: st.session_state["hitl_pending"]        = False
if "hitl_questions"     not in st.session_state: st.session_state["hitl_questions"]      = {}
if "hitl_thread_id"     not in st.session_state: st.session_state["hitl_thread_id"]      = ""
if "hitl_candidate"     not in st.session_state: st.session_state["hitl_candidate"]      = ""
if "hitl_mod_count"     not in st.session_state: st.session_state["hitl_mod_count"]      = 0
if "hitl_partial_state" not in st.session_state: st.session_state["hitl_partial_state"]  = {}

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS  — dark theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── global dark background ── */
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMainBlockContainer"],
.main .block-container,
body { background: #0F172A !important; color: #E2E8F0 !important; }

[data-testid="stHeader"] { background: #0F172A !important; }

/* ── scrollbar ── */
* { scrollbar-color: #334155 #0F172A; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0F172A; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }

/* ── candidate full-name card ── */
.cand-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-left: 4px solid #3B82F6;
    border-radius: 8px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
}
.cand-name {
    font-size: 1.6rem;
    font-weight: 700;
    color: #F1F5F9;
    line-height: 1.3;
    word-break: break-word;
    overflow-wrap: anywhere;
    margin-bottom: 0.6rem;
}
.cand-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
}
.meta-chip {
    background: #0F172A;
    color: #94A3B8;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.8rem;
    font-weight: 500;
    white-space: nowrap;
}

/* ── score card ── */
.sc-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 1.1rem 1rem;
    text-align: center;
    height: 100%;
}
.sc-label {
    font-size: 0.68rem;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.45rem;
}
.sc-value {
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 0.4rem;
}
.sc-bar-wrap {
    background: #334155;
    border-radius: 999px;
    height: 5px;
    margin: 0 auto 0.4rem;
    max-width: 90px;
}
.sc-bar-fill {
    height: 5px;
    border-radius: 999px;
}
.sc-sub {
    font-size: 0.7rem;
    color: #475569;
}

/* ── skill pills ── */
.pill {
    display: inline-block;
    padding: 2px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 2px 2px;
    white-space: nowrap;
}
.pill-blue   { background:#1E3A5F; color:#93C5FD; border:1px solid #2563EB; }
.pill-green  { background:#052E16; color:#4ADE80; border:1px solid #166534; }
.pill-amber  { background:#451A03; color:#FCD34D; border:1px solid #92400E; }
.pill-red    { background:#450A0A; color:#F87171; border:1px solid #991B1B; }
.pill-slate  { background:#1E293B; color:#94A3B8; border:1px solid #334155; }

/* ── section label ── */
.slabel {
    font-size: 0.68rem;
    font-weight: 700;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin: 1.2rem 0 0.45rem;
}

/* ── info block ── */
.iblock {
    background: #0F172A;
    border: 1px solid #334155;
    border-left: 3px solid #3B82F6;
    border-radius: 6px;
    padding: 0.9rem 1.1rem;
    font-size: 0.91rem;
    line-height: 1.65;
    color: #CBD5E1;
    margin-bottom: 0.9rem;
}

/* ── agent step log ── */
.step-log {
    background: #020617;
    color: #94A3B8;
    padding: 1.1rem 1.3rem;
    border-radius: 8px;
    font-family: "Fira Code", "Courier New", monospace;
    font-size: 0.8rem;
    line-height: 1.75;
    white-space: pre-wrap;
    border: 1px solid #1E293B;
}

/* ── ranking table ── */
.rtable {
    width: 100%;
    border-collapse: collapse;
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    overflow: hidden;
    font-size: 0.88rem;
}
.rtable thead tr { background: #0F172A; }
.rtable thead th {
    padding: 11px 14px;
    color: #64748B;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    text-align: left;
    white-space: nowrap;
}
.rtable tbody tr { border-bottom: 1px solid #334155; }
.rtable tbody tr:last-child { border-bottom: none; }
.rtable tbody tr:hover { background: #293548; }
.rtable td {
    padding: 11px 14px;
    vertical-align: middle;
    color: #CBD5E1;
}
.rt-name {
    font-weight: 600;
    color: #F1F5F9;
    word-break: break-word;
    overflow-wrap: anywhere;
    white-space: normal;
    min-width: 160px;
    max-width: 240px;
    line-height: 1.35;
}
.rt-file {
    font-size: 0.72rem;
    color: #475569;
    margin-top: 2px;
    word-break: break-all;
}
.rt-score { font-weight: 700; }
.rec-pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    color: white;
    white-space: nowrap;
}

/* ── breakdown table ── */
.bdtable {
    width: 100%;
    border-collapse: collapse;
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    overflow: hidden;
    font-size: 0.88rem;
    margin-bottom: 1rem;
}
.bdtable thead tr { background: #0F172A; }
.bdtable thead th {
    padding: 9px 14px;
    color: #64748B;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-bottom: 1px solid #334155;
    text-align: left;
}
.bdtable tbody td {
    padding: 10px 14px;
    border-bottom: 1px solid #334155;
    color: #CBD5E1;
}
.bdtable tbody tr:last-child td {
    border-bottom: none;
    background: #0F172A;
    font-weight: 700;
}
.bbar { background:#334155; border-radius:999px; height:5px; width:90px; display:inline-block; vertical-align:middle; }
.bfill { height:5px; border-radius:999px; }

/* ── final score banner ── */
.fs-banner {
    border-radius: 8px;
    padding: 1.1rem 1.4rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 0.5rem;
    border: 1px solid;
}

/* ── page content padding ── */
[data-testid="stAppViewContainer"] > .main .block-container {
    padding-top: 1.2rem !important;
}

/* ── header card ── */
.hdr-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-top: 3px solid #3B82F6;
    border-radius: 10px;
    padding: 1.4rem 2rem;
    margin-bottom: 1.25rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}
.hdr-logo {
    width: 46px; height: 46px;
    background: linear-gradient(135deg, #2563EB 0%, #4338CA 100%);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.35rem; flex-shrink: 0;
}
.hdr-title { font-size: 1.35rem; font-weight: 800; color: #F1F5F9; line-height: 1.2; }
.hdr-sub   { font-size: 0.8rem; color: #94A3B8; margin-top: 4px; }
.hdr-chips { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.hdr-chip {
    background: #0F172A; color: #94A3B8;
    border: 1px solid #334155; border-radius: 999px;
    padding: 4px 13px; font-size: 0.74rem; font-weight: 600; white-space: nowrap;
}
.hdr-chip-blue  { background: #1E3A5F; color: #93C5FD; border-color: #2563EB; }
.hdr-chip-green { background: #052E16; color: #4ADE80; border-color: #166534; }

/* ── input section: panel labels ── */
.panel-hdr {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.6rem;
}
.panel-icon {
    width: 26px; height: 26px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; flex-shrink: 0;
}
.panel-icon-blue   { background: #1E3A5F; }
.panel-icon-indigo { background: #1E1B4B; }
.panel-title  { font-size: 0.85rem; font-weight: 700; color: #F1F5F9; }
.panel-badge  {
    margin-left: auto;
    font-size: 0.68rem; font-weight: 600; color: #94A3B8;
    background: #0F172A; border: 1px solid #334155;
    border-radius: 999px; padding: 2px 9px;
    white-space: nowrap;
}
.panel-sep {
    border: none; border-top: 1px solid #334155; margin: 0 0 0.75rem;
}

/* ── styled native text area ── */
.stTextArea textarea {
    border: 1.5px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 0.88rem !important;
    line-height: 1.65 !important;
    color: #E2E8F0 !important;
    background: #0F172A !important;
    padding: 10px 12px !important;
}
.stTextArea textarea:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
}
.stTextArea textarea::placeholder { color: #475569 !important; }

/* ── styled file uploader drop zone ── */
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #334155 !important;
    border-radius: 10px !important;
    background: #0F172A !important;
    transition: all 0.15s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #3B82F6 !important;
    background: #1E293B !important;
}
[data-testid="stFileUploaderDropzone"] * { color: #94A3B8 !important; }

/* ── file card (rendered after upload) ── */
.file-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 9px 13px;
    margin-top: 6px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.file-card:first-child { margin-top: 10px; }
.file-type-icon {
    width: 32px; height: 32px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem; flex-shrink: 0;
    background: #1E3A5F;
}
.file-name  { font-size: 0.84rem; font-weight: 600; color: #F1F5F9; word-break: break-word; overflow-wrap: anywhere; }
.file-meta  { font-size: 0.72rem; color: #475569; margin-top: 1px; }
.file-ready { margin-left: auto; font-size: 0.78rem; font-weight: 600; color: #4ADE80; flex-shrink: 0; }

/* ── styled radio group ── */
.stRadio > div { flex-direction: row; gap: 6px !important; }
.stRadio > div > label {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 6px !important;
    padding: 4px 14px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    cursor: pointer !important;
    color: #CBD5E1 !important;
}
.stRadio > div > label:hover { background: #1E3A5F !important; border-color: #3B82F6 !important; }

/* ── run panel ── */
.run-panel {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 1rem 1.4rem;
    margin-top: 1rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}

/* ── primary button override (larger, gradient) ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB, #4338CA) !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.65rem 1.8rem !important;
    letter-spacing: 0.03em !important;
    box-shadow: 0 2px 10px rgba(37,99,235,0.35) !important;
    transition: box-shadow 0.15s ease, transform 0.15s ease !important;
    min-width: 150px !important;
}
.stButton > button[kind="primary"]:hover:not(:disabled) {
    transform: translateY(-1px) !important;
    box-shadow: 0 5px 20px rgba(37,99,235,0.5) !important;
}
.stButton > button[kind="primary"]:disabled {
    opacity: 0.35 !important;
    cursor: not-allowed !important;
    transform: none !important;
}

/* ── status notification bar ── */
.notif {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.65rem 1.1rem;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 500;
    flex: 1;
    min-width: 0;
    line-height: 1.4;
}
.notif-warn  { background: #451A03; color: #FCD34D; border: 1px solid #92400E; }
.notif-info  { background: #1E3A5F; color: #93C5FD; border: 1px solid #2563EB; }
.notif-ready { background: #052E16; color: #4ADE80; border: 1px solid #166534; }
.notif-icon  { font-size: 1.1rem; flex-shrink: 0; }

/* ── hide sidebar & collapse arrow completely ── */
[data-testid="stSidebar"]               { display: none !important; }
[data-testid="stSidebarContent"]         { display: none !important; }
[data-testid="stSidebarCollapsedControl"]{ display: none !important; }
[data-testid="collapsedControl"]         { display: none !important; }
section[data-testid="stSidebar"] + div  { display: none !important; }

/* ── settings ⚙ popover trigger button ── */
[data-testid="stPopover"] > button {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #94A3B8 !important;
    font-size: 1.15rem !important;
    padding: 0 !important;
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.3) !important;
}
[data-testid="stPopover"] > button:hover {
    background: #1E3A5F !important;
    border-color: #3B82F6 !important;
    color: #60A5FA !important;
}

/* ── settings popover body ── */
[data-testid="stPopoverBody"] {
    min-width: 310px !important;
    background: #1E293B !important;
    border: 1px solid #334155 !important;
}
[data-testid="stPopoverBody"] > div {
    padding: 0.25rem 0.5rem !important;
    background: #1E293B !important;
}

/* ── Streamlit tabs (dark) ── */
.stTabs [data-baseweb="tab-list"] {
    background: #1E293B !important;
    border-bottom: 2px solid #334155 !important;
    gap: 2px !important;
    border-radius: 8px 8px 0 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #64748B !important;
    border-radius: 6px 6px 0 0 !important;
    padding: 8px 16px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: #334155 !important;
    color: #F1F5F9 !important;
    border-bottom: 2px solid #3B82F6 !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: transparent !important;
    padding-top: 1rem !important;
}

/* ── expanders (dark) ── */
[data-testid="stExpander"] {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
    color: #CBD5E1 !important;
    background: #1E293B !important;
}
[data-testid="stExpanderDetails"] {
    background: #1E293B !important;
    border-top: 1px solid #334155 !important;
}

/* ── metrics (dark) ── */
[data-testid="stMetricValue"]   { color: #F1F5F9 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"]   { color: #64748B !important; font-size: 0.78rem !important; }
[data-testid="metric-container"] {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    padding: 0.9rem 1rem !important;
}

/* ── alerts / st.success / st.error / st.warning / st.info (dark) ── */
[data-testid="stAlert"] {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #CBD5E1 !important;
}

/* ── progress bar (dark) ── */
.stProgress > div > div {
    background: #1E293B !important;
    border-radius: 999px !important;
    border: 1px solid #334155 !important;
}
.stProgress > div > div > div {
    background: linear-gradient(90deg, #3B82F6, #6366F1) !important;
    border-radius: 999px !important;
}

/* ── text inputs inside popovers (dark) ── */
.stTextInput input {
    background: #0F172A !important;
    border: 1px solid #334155 !important;
    color: #E2E8F0 !important;
    border-radius: 6px !important;
}
.stTextInput input:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
}
.stTextInput label { color: #94A3B8 !important; }

/* ── checkboxes ── */
.stCheckbox label { color: #CBD5E1 !important; }

/* ── dividers ── */
hr { border-color: #334155 !important; }

/* ── code blocks ── */
.stCode, pre { background: #020617 !important; border: 1px solid #1E293B !important; border-radius: 6px !important; }
code { color: #94A3B8 !important; }

/* ── download button ── */
.stDownloadButton > button {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    color: #E2E8F0 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
}
.stDownloadButton > button:hover {
    background: #293548 !important;
    border-color: #3B82F6 !important;
    color: #93C5FD !important;
}

/* ── processing section CSS ── */
.proc-banner {
    background: #1E293B;
    border: 1px solid #334155;
    border-left: 4px solid #3B82F6;
    border-radius: 10px;
    padding: 1rem 1.4rem;
    margin: 0.75rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.proc-file-card {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 0.8rem 1.1rem;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.9rem;
    transition: border-color 0.2s ease;
}
.proc-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.proc-dot-loading { background: #3B82F6; animation: proc-pulse 1.2s ease-in-out infinite; }
.proc-dot-done    { background: #4ADE80; }
.proc-dot-warn    { background: #FCD34D; }
.proc-dot-error   { background: #F87171; }
@keyframes proc-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.35; transform: scale(0.85); }
}
.proc-filename { font-weight: 600; color: #F1F5F9; font-size: 0.9rem; }
.proc-meta     { font-size: 0.74rem; color: #64748B; margin-top: 2px; }
.proc-badge {
    margin-left: auto;
    font-size: 0.74rem; font-weight: 700;
    padding: 3px 11px;
    border-radius: 999px;
    flex-shrink: 0;
    white-space: nowrap;
}
.proc-badge-loading { background: rgba(59,130,246,0.12); color: #60A5FA; border: 1px solid #2563EB; }
.proc-badge-done    { background: #052E16; color: #4ADE80; border: 1px solid #166534; }
.proc-badge-warn    { background: #451A03; color: #FCD34D; border: 1px solid #92400E; }
.proc-badge-error   { background: #450A0A; color: #F87171; border: 1px solid #991B1B; }
.proc-done-card {
    background: #052E16;
    border: 1px solid #166534;
    border-radius: 10px;
    padding: 1rem 1.4rem;
    margin: 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# UI UTILITY FUNCTIONS  (color + HTML builders — no data logic)
# ─────────────────────────────────────────────────────────────────────────────

def _sc(score):
    """(text_color, bg_color, bar_color) for a numeric score — dark-theme palette."""
    if not isinstance(score, (int, float)):
        return "#64748B", "#1E293B", "#475569"
    if score >= 70:
        return "#4ADE80", "#052E16", "#4ADE80"
    elif score >= 40:
        return "#FCD34D", "#451A03", "#FCD34D"
    else:
        return "#F87171", "#450A0A", "#F87171"


def _score_color(score) -> str:          # kept for backward compat
    return _sc(score)[0]


def _rec_color(rec: str) -> str:
    return {
        "Strong Hire": "#22C55E",
        "Hire":        "#3B82F6",
        "Consider":    "#F59E0B",
        "Reject":      "#EF4444",
    }.get(rec, "#64748B")


def _score_card_html(label: str, score, sublabel: str = "") -> str:
    tc, bg, bar = _sc(score)
    pct = max(0, min(100, int(score))) if isinstance(score, (int, float)) else 0
    val = f"{score}/100" if isinstance(score, (int, float)) else "—"
    return (
        f"<div class='sc-card'>"
        f"<div class='sc-label'>{label}</div>"
        f"<div class='sc-value' style='color:{tc}'>{val}</div>"
        f"<div class='sc-bar-wrap'>"
        f"<div class='sc-bar-fill' style='width:{pct}%;background:{bar}'></div>"
        f"</div>"
        f"<div class='sc-sub'>{sublabel}</div>"
        f"</div>"
    )


# ─────────────────────────────────────────────────────────────────────────────
# HEADER  (settings gear popover lives here — sidebar removed)
# ─────────────────────────────────────────────────────────────────────────────

_hdr_col, _gear_col = st.columns([11, 1])

with _hdr_col:
    st.markdown(
        "<div class='hdr-card'>"
        "  <div style='display:flex;align-items:center;gap:14px;flex-wrap:wrap'>"
        "    <div class='hdr-logo'>📋</div>"
        "    <div>"
        "      <div class='hdr-title'>Resume Screening System</div>"
        "      <div class='hdr-sub'>AI-powered multi-agent pipeline for intelligent candidate evaluation</div>"
        "    </div>"
        "  </div>"
        "  <div class='hdr-chips'>"
        "    <span class='hdr-chip hdr-chip-green'>⚡ 7 Agents Active</span>"
        "    <span class='hdr-chip'>LangGraph</span>"
        "    <span class='hdr-chip'>OpenAI</span>"
        "    <span class='hdr-chip hdr-chip-blue'>Semantic Matching</span>"
        "  </div>"
        "</div>",
        unsafe_allow_html=True,
    )

with _gear_col:
    st.markdown("<div style='padding-top:22px'>", unsafe_allow_html=True)
    with st.popover("⚙️", use_container_width=False):

        st.markdown(
            "<div style='font-size:1.05rem;font-weight:700;color:#F1F5F9;"
            "margin-bottom:3px'>Settings</div>"
            "<div style='font-size:0.76rem;color:#64748B;margin-bottom:0.9rem'>"
            "Configure your OpenAI API key</div>",
            unsafe_allow_html=True,
        )

        st.divider()

        _show = st.checkbox("Show API key", key="settings_show_key")

        api_key = st.text_input(
            "OpenAI API Key",
            value       = os.getenv("OPENAI_API_KEY", ""),
            type        = "default" if _show else "password",
            placeholder = "sk-...",
            help        = "Required for all AI agents. Also readable from your .env file.",
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        st.divider()

        if os.getenv("OPENAI_API_KEY"):
            st.markdown(
                "<div style='background:#052E16;color:#4ADE80;"
                "border:1px solid #166534;border-radius:7px;"
                "padding:8px 12px;font-size:0.82rem;font-weight:600'>"
                "✓ API key configured</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='background:#451A03;color:#FCD34D;"
                "border:1px solid #92400E;border-radius:7px;"
                "padding:8px 12px;font-size:0.82rem;font-weight:600'>"
                "⚠ API key not set</div>",
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────────────────────────────────────────

col_resume, col_jd = st.columns(2, gap="medium")

with col_resume:
    st.markdown(
        "<div class='panel-hdr'>"
        "  <div class='panel-icon panel-icon-blue'>📄</div>"
        "  <span class='panel-title'>Resume</span>"
        "  <span class='panel-badge'>PDF · DOCX · TXT</span>"
        "</div>"
        "<hr class='panel-sep'>",
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "input_mode",
        ["Paste text", "Upload file(s)"],
        horizontal       = True,
        label_visibility = "collapsed",
    )

    resume_text    = ""
    uploaded_files = []

    if input_mode == "Paste text":
        resume_text = st.text_area(
            "resume_text",
            height           = 280,
            placeholder      = "Paste resume content here…",
            label_visibility = "collapsed",
        )
    else:
        uploaded_files = st.file_uploader(
            "Upload resume file(s)",
            type                  = ["pdf", "docx", "txt"],
            accept_multiple_files = True,
            help                  = "PDF, DOCX, or plain text. Hold Ctrl/Cmd for multiple.",
            label_visibility      = "collapsed",
        )
        if uploaded_files:
            _ext_icons = {"pdf": "📄", "docx": "📝", "doc": "📝", "txt": "📃"}
            cards_html = ""
            for _f in uploaded_files:
                _ext  = Path(_f.name).suffix.lower().lstrip(".")
                _icon = _ext_icons.get(_ext, "📁")
                _size = f"{round(_f.size / 1024, 1)} KB" if hasattr(_f, "size") and _f.size else ""
                _meta = f"{_ext.upper()}{' · ' + _size if _size else ''}"
                cards_html += (
                    f"<div class='file-card'>"
                    f"  <div class='file-type-icon'>{_icon}</div>"
                    f"  <div><div class='file-name'>{_f.name}</div>"
                    f"  <div class='file-meta'>{_meta}</div></div>"
                    f"  <span class='file-ready'>✓ Ready</span>"
                    f"</div>"
                )
            st.markdown(cards_html, unsafe_allow_html=True)

with col_jd:
    st.markdown(
        "<div class='panel-hdr'>"
        "  <div class='panel-icon panel-icon-indigo'>💼</div>"
        "  <span class='panel-title'>Job Description</span>"
        "  <span class='panel-badge'>Required</span>"
        "</div>"
        "<hr class='panel-sep'>",
        unsafe_allow_html=True,
    )
    jd_text = st.text_area(
        "jd_text",
        height           = 310,
        placeholder      = "Paste the job description here — required skills, responsibilities, and qualifications…",
        label_visibility = "collapsed",
    )


# ─────────────────────────────────────────────────────────────────────────────
# QUESTION GENERATION OPTIONS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<div style='background:#1E293B;border:1px solid #334155;border-radius:10px;"
    "padding:0.85rem 1.4rem;margin-top:0.8rem;margin-bottom:0.5rem'>"
    "<div style='font-size:0.8rem;font-weight:700;color:#94A3B8;text-transform:uppercase;"
    "letter-spacing:0.08em;margin-bottom:0.45rem'>Generate Questions For (optional)</div>"
    "<div style='font-size:0.75rem;color:#475569'>"
    "Only for shortlisted candidates (Hire / Consider / Strong Hire). "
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


# ─────────────────────────────────────────────────────────────────────────────
# RUN BUTTON
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

is_ready = (
    bool(os.getenv("OPENAI_API_KEY"))
    and bool(jd_text.strip())
    and (bool(resume_text.strip()) or bool(uploaded_files))
)

btn_col, info_col = st.columns([1, 3], gap="medium")

with btn_col:
    run_btn = st.button(
        "▶  Run Screening",
        type                = "primary",
        use_container_width = True,
        disabled            = not is_ready,
    )

with info_col:
    if not os.getenv("OPENAI_API_KEY"):
        st.markdown(
            "<div class='notif notif-warn'>"
            "<span class='notif-icon'>⚠️</span>"
            "<span>OpenAI API key is missing — configure it via the ⚙️ settings button.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif not jd_text.strip():
        st.markdown(
            "<div class='notif notif-info'>"
            "<span class='notif-icon'>💼</span>"
            "<span>Paste the job description in the right panel to continue.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    elif not resume_text.strip() and not uploaded_files:
        st.markdown(
            "<div class='notif notif-info'>"
            "<span class='notif-icon'>📄</span>"
            "<span>Add a resume — paste text or upload a file to continue.</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        n = len(uploaded_files) if uploaded_files else 1
        st.markdown(
            f"<div class='notif notif-ready'>"
            f"<span class='notif-icon'>✅</span>"
            f"<span><b>{n} resume(s) ready.</b> Click <b>Run Screening</b> to start the pipeline.</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE HELPERS  (data logic — untouched)
# ─────────────────────────────────────────────────────────────────────────────

def _reload_pipeline_modules():
    """Reload all pipeline modules once per Run click to flush stale cached code.
    Must NOT be called per-file in a batch loop — reloading graph.resume_pipeline
    resets the MemorySaver checkpointer, which destroys in-flight HITL thread state."""
    import sys as _sys, importlib as _il
    for _m in [
        'core.config', 'core.resume_config',
        'agents.resume_supervisor', 'agents.resume_parser_agent',
        'agents.skill_intelligence_agent', 'agents.project_assessment_agent',
        'agents.experience_validation_agent', 'agents.ranking_agent',
        'agents.question_generator_agent',
        'graph.resume_pipeline',
    ]:
        if _m in _sys.modules:
            try:
                _il.reload(_sys.modules[_m])
            except Exception:
                pass


def _screen_single(resume_txt: str, jd: str, question_types: list = None, thread_id: str = None):
    from graph.resume_pipeline import run_resume_screening
    start = time.time()
    state = run_resume_screening(resume_txt.strip(), jd.strip(), question_types or [], thread_id)
    return state, round(time.time() - start, 2)


def _extract_text_from_upload(uploaded) -> str:
    from tools.resume_tools import parse_resume_text
    suffix = Path(uploaded.name).suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(uploaded, tmp)
        tmp_path = tmp.name
    text = parse_resume_text.invoke({"file_path": tmp_path})
    Path(tmp_path).unlink(missing_ok=True)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# SECTION RENDERERS  (same data reads — dark-theme HTML)
# ─────────────────────────────────────────────────────────────────────────────

def _show_skill_match(sm: dict):
    if not sm:
        st.info("Skill matching has not run yet.")
        return

    score    = sm.get("match_score", 0)
    tc, bg, _ = _sc(score)

    st.markdown(
        f"<div style='background:{bg};border:1px solid {tc}55;"
        f"border-left:4px solid {tc};border-radius:8px;"
        f"padding:0.9rem 1.2rem;margin-bottom:0.8rem;"
        f"display:flex;align-items:center;gap:0.8rem'>"
        f"<span style='font-size:1.6rem;font-weight:800;color:{tc}'>{score}/100</span>"
        f"<span style='color:#94A3B8;font-size:0.88rem'>Overall Skill Match</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(score / 100)
    st.markdown("")

    c1, c2, c3 = st.columns(3)

    with c1:
        matched = sm.get("matched_skills", [])
        st.markdown(f"<div class='slabel'>Matched &nbsp;({len(matched)})</div>",
                    unsafe_allow_html=True)
        if matched:
            st.markdown(" ".join(f'<span class="pill pill-green">{s}</span>'
                                 for s in matched), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>None</span>",
                        unsafe_allow_html=True)

    with c2:
        partial_skills  = sm.get("partial_skills", [])
        partial_details = sm.get("partial_details", [])
        detail_map: dict[str, str] = {}
        for d in partial_details:
            if "→" in d:
                detail_map[d.split("→")[0].strip()] = d
        st.markdown(f"<div class='slabel'>Partial Match &nbsp;({len(partial_skills)})</div>",
                    unsafe_allow_html=True)
        if partial_skills:
            st.markdown(" ".join(
                f'<span class="pill pill-amber">{detail_map.get(s, s)}</span>'
                for s in partial_skills), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>None</span>",
                        unsafe_allow_html=True)

    with c3:
        missing = sm.get("missing_skills", [])
        st.markdown(f"<div class='slabel'>Missing &nbsp;({len(missing)})</div>",
                    unsafe_allow_html=True)
        if missing:
            st.markdown(" ".join(f'<span class="pill pill-red">{s}</span>'
                                 for s in missing), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>None</span>",
                        unsafe_allow_html=True)

    jd_skills = sm.get("jd_skills_extracted", [])
    if jd_skills:
        with st.expander(f"All JD Required Skills  ({len(jd_skills)})"):
            st.write(", ".join(jd_skills))


def _show_project_assessment(pa: dict):
    if not pa:
        st.info("Project assessment has not run yet.")
        return

    score      = pa.get("project_score", 0)
    complexity = pa.get("complexity", "Unknown")
    tc, bg, _  = _sc(score)
    cx_c = {"High": "#A78BFA", "Medium": "#FCD34D", "Low": "#94A3B8"}.get(complexity, "#94A3B8")

    st.markdown(
        f"<div style='background:{bg};border:1px solid {tc}55;"
        f"border-left:4px solid {tc};border-radius:8px;"
        f"padding:0.9rem 1.2rem;margin-bottom:0.8rem;"
        f"display:flex;align-items:center;gap:0.8rem;flex-wrap:wrap'>"
        f"<span style='font-size:1.6rem;font-weight:800;color:{tc}'>{score}/100</span>"
        f"<span style='color:#94A3B8;font-size:0.88rem'>Project Score</span>"
        f"<span style='background:{cx_c}22;color:{cx_c};border:1px solid {cx_c}66;"
        f"border-radius:999px;padding:2px 12px;font-size:0.78rem;font-weight:700'>"
        f"{complexity} Complexity</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(score / 100)

    just = pa.get("score_justification", "")
    if just:
        st.markdown("<div class='slabel'>Score Justification</div>", unsafe_allow_html=True)
        st.markdown(f'<div class="iblock">{just}</div>', unsafe_allow_html=True)

    st.markdown("<div class='slabel'>GitHub Verification"
                "&nbsp;<span style='font-weight:400;text-transform:none;font-size:0.7rem'>"
                "(authenticity check — does not affect score)</span></div>",
                unsafe_allow_html=True)

    verified = pa.get("verified_count", 0)
    total    = pa.get("total_projects", 0)
    ratio    = pa.get("verification_ratio", 0.0)
    m1, m2, m3 = st.columns(3)
    m1.metric("Resume Projects",    total)
    m2.metric("Verified on GitHub", f"{verified}/{total}")
    m3.metric("Verification Ratio", f"{ratio * 100:.0f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='slabel'>Verified on GitHub</div>", unsafe_allow_html=True)
        matched = pa.get("matched_projects", [])
        if matched:
            st.markdown(" ".join(f'<span class="pill pill-green">{m}</span>'
                                 for m in matched), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>None</span>",
                        unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='slabel'>Not Verified</div>", unsafe_allow_html=True)
        unverified = pa.get("unverified_projects", [])
        if unverified:
            st.markdown(" ".join(f'<span class="pill pill-amber">{u}</span>'
                                 for u in unverified), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>None</span>",
                        unsafe_allow_html=True)

    feedback = pa.get("git_feedback", "")
    if feedback:
        with st.expander("GitHub Activity Notes"):
            st.write(feedback)

    summary = pa.get("github_summary", "")
    if summary and summary not in ("No GitHub URL provided", ""):
        with st.expander("GitHub Profile Summary"):
            st.write(summary)


def _show_experience_validation(ev: dict):
    if not ev:
        st.info("Experience validation has not run yet.")
        return

    score        = ev.get("consistency_score", 0)
    relevant_yrs = ev.get("relevant_years", 0)
    warnings     = ev.get("warnings", [])
    summary      = ev.get("summary", "")
    tc, bg, _    = _sc(score)

    st.markdown(
        f"<div style='background:{bg};border:1px solid {tc}55;"
        f"border-left:4px solid {tc};border-radius:8px;"
        f"padding:0.9rem 1.2rem;margin-bottom:0.8rem;"
        f"display:flex;align-items:center;gap:0.8rem;flex-wrap:wrap'>"
        f"<span style='font-size:1.6rem;font-weight:800;color:{tc}'>{score}/100</span>"
        f"<span style='color:#94A3B8;font-size:0.88rem'>Experience Relevance</span>"
        f"<span style='background:#1E1B4B;color:#A78BFA;border:1px solid #7C3AED;"
        f"border-radius:999px;padding:2px 12px;font-size:0.78rem;font-weight:700'>"
        f"{relevant_yrs} relevant yr(s)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(score / 100)

    if summary:
        st.markdown("<div class='slabel'>Assessment</div>", unsafe_allow_html=True)
        st.markdown(f'<div class="iblock">{summary}</div>', unsafe_allow_html=True)

    if warnings:
        st.markdown("<div class='slabel'>Warnings</div>", unsafe_allow_html=True)
        for w in warnings:
            st.warning(w)
    else:
        st.success("No experience-related concerns detected.")


def _show_final_ranking(fr: dict, key: str = "", state: dict = None):
    """
    Render Final Ranking output.
    key   — unique per candidate to avoid duplicate widget IDs in batch mode.
    state — parent state; used to pull actual agent scores for the breakdown table.
    """
    if not fr:
        st.info("Final ranking has not run yet.")
        return

    if state is None:
        state = {}

    score          = fr.get("final_score", 0)
    recommendation = fr.get("recommendation", "—")
    hiring_summary = fr.get("hiring_summary", "")
    strengths      = fr.get("strengths", [])
    concerns       = fr.get("concerns", [])
    report         = fr.get("report", "")
    rc             = _rec_color(recommendation)
    tc, bg, _      = _sc(score)

    bg_map = {
        "Strong Hire": "#052E16", "Hire": "#1E3A5F",
        "Consider": "#451A03",   "Reject": "#450A0A",
    }
    banner_bg = bg_map.get(recommendation, "#1E293B")

    st.markdown(
        f"<div style='background:{banner_bg};border:1px solid {rc}55;"
        f"border-left:4px solid {rc};border-radius:8px;"
        f"padding:1rem 1.4rem;margin-bottom:0.6rem;"
        f"display:flex;align-items:center;gap:1rem;flex-wrap:wrap'>"
        f"<span style='font-size:2rem;font-weight:900;color:{tc}'>{score}/100</span>"
        f"<span style='background:{rc};color:white;padding:4px 18px;"
        f"border-radius:999px;font-size:0.88rem;font-weight:700'>{recommendation}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(score / 100)

    sm_score = state.get("skill_match", {}).get("match_score", None)
    pa_score = state.get("project_assessment", {}).get("project_score", None)
    ev_score = state.get("experience_validation", {}).get("consistency_score", None)

    def _td(val):
        if not isinstance(val, (int, float)):
            return "<td style='color:#475569'>—</td>"
        c, _, _ = _sc(val)
        pct = max(0, min(100, val))
        return (
            f"<td><span class='rt-score' style='color:{c}'>{val}/100</span>"
            f"&nbsp;&nbsp;<span class='bbar'><span class='bfill' "
            f"style='display:block;width:{pct}%;background:{c}'></span></span></td>"
        )

    ftc, _, _ = _sc(score)
    fpct = max(0, min(100, score))

    st.markdown("<div class='slabel'>Score Breakdown</div>", unsafe_allow_html=True)
    st.markdown(
        f"<table class='bdtable'>"
        f"<thead><tr><th>Category</th><th>Score</th><th>Weight</th></tr></thead>"
        f"<tbody>"
        f"<tr><td>Skill Match</td>{_td(sm_score)}<td style='color:#475569'>35%</td></tr>"
        f"<tr><td>Project Assessment</td>{_td(pa_score)}<td style='color:#475569'>40%</td></tr>"
        f"<tr><td>Experience</td>{_td(ev_score)}<td style='color:#475569'>25%</td></tr>"
        f"<tr><td>Final Score</td>"
        f"<td><span class='rt-score' style='color:{ftc}'>{score}/100</span>"
        f"&nbsp;&nbsp;<span class='bbar'><span class='bfill' "
        f"style='display:block;width:{fpct}%;background:{ftc}'></span></span></td>"
        f"<td></td></tr>"
        f"</tbody></table>",
        unsafe_allow_html=True,
    )

    if hiring_summary:
        st.markdown("<div class='slabel'>Hiring Summary</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='iblock' style='border-left-color:{rc}'>{hiring_summary}</div>",
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='slabel'>Key Strengths</div>", unsafe_allow_html=True)
        if strengths:
            for s in strengths:
                st.markdown(
                    f"<div style='padding:4px 0;font-size:0.89rem;color:#CBD5E1;"
                    f"border-bottom:1px solid #334155'>"
                    f"<span style='color:#4ADE80;font-weight:700;margin-right:6px'>✓</span>{s}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown("<span style='color:#475569;font-size:0.85rem'>Not identified</span>",
                        unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='slabel'>Areas for Development</div>", unsafe_allow_html=True)
        if concerns:
            for c in concerns:
                st.markdown(
                    f"<div style='padding:4px 0;font-size:0.89rem;color:#CBD5E1;"
                    f"border-bottom:1px solid #334155'>"
                    f"<span style='color:#FCD34D;font-weight:700;margin-right:6px'>△</span>{c}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.success("No major concerns identified.")

    if report:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown("<div class='slabel'>Evaluation Report</div>", unsafe_allow_html=True)
        slug = key.replace(" ", "_").replace("/", "_") or "candidate"
        st.download_button(
            label     = "Download Report (.md)",
            data      = report,
            file_name = f"evaluation_{slug}.md",
            mime      = "text/markdown",
            key       = f"dl_{slug}_{score}",
        )
        with st.expander("Preview report"):
            st.markdown(report)


def _show_questions_preview(questions: dict, question_types: list):
    """Expandable preview of generated questions for HITL review and the Questions tab."""
    if "aptitude" in question_types and questions.get("aptitude"):
        with st.expander(f"Aptitude Questions  ({len(questions['aptitude'])})"):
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
        with st.expander(f"Coding Questions  ({len(questions['coding'])})"):
            diff_colors = {"Easy": "#4ADE80", "Medium": "#FCD34D", "Hard": "#F87171"}
            for i, q in enumerate(questions["coding"], 1):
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
        with st.expander(f"Interview Questions  ({len(questions['interview'])})"):
            for i, q in enumerate(questions["interview"], 1):
                st.markdown(f"**Q{i}.** {q.get('question', '')}")
                st.markdown(
                    f"<div class='iblock' style='margin-top:4px'>"
                    f"<span style='color:#64748B;font-size:0.75rem'>LISTEN FOR: </span>"
                    f"{q.get('listen_for', '')}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")


def _build_questions_markdown(questions: dict, question_types: list, candidate_name: str) -> str:
    """Build a Markdown file containing all selected question types for download."""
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
                f"### {i}. {q.get('title', '')} [{q.get('difficulty', 'Medium')}]\n"
            )
            lines.append(f"{q.get('problem', '')}\n")
            lines.append(f"**Example:**\n```\n{q.get('example', '')}\n```\n\n")

    if "interview" in question_types and questions.get("interview"):
        lines.append("## Interview Questions\n")
        for i, q in enumerate(questions["interview"], 1):
            lines.append(f"### Q{i}. {q.get('question', '')}\n")
            lines.append(f"**Listen For:** {q.get('listen_for', '')}\n\n")

    return "\n".join(lines)


def _show_questions_tab(state: dict, result_key: str = ""):
    """Render the Questions tab content inside a candidate's result panel."""
    questions      = state.get("questions", {})
    hitl_action    = state.get("hitl_action", "")
    question_types = state.get("question_types", [])
    candidate_name = state.get("parsed_resume", {}).get("name", "candidate")
    _rk            = result_key or candidate_name  # unique suffix for widget keys

    if hitl_action == "reject":
        st.info("Questions were not generated for this run — they were rejected during review.")
        return

    if not question_types:
        st.info("No question types were selected for this run.")
        return

    # ── Resolve which HITL state applies to this candidate ────────────────────
    # Batch mode: keyed by result_key in hitl_pending_map.
    # Single-resume mode: uses legacy hitl_pending session state variables.
    _hitl_info = None
    _hitl_mode = None
    if result_key:
        _hmap = st.session_state.get("hitl_pending_map", {})
        if result_key in _hmap:
            _hitl_info = _hmap[result_key]
            _hitl_mode = "batch"
    elif st.session_state.get("hitl_pending"):
        _hitl_info = {
            "thread_id":  st.session_state["hitl_thread_id"],
            "questions":  st.session_state["hitl_questions"],
            "candidate":  st.session_state["hitl_candidate"],
            "mod_count":  st.session_state["hitl_mod_count"],
            "result_idx": None,
        }
        _hitl_mode = "single"

    if _hitl_info:
        from graph.resume_pipeline import resume_question_generation
        _hq       = _hitl_info["questions"]
        _ht_id    = _hitl_info["thread_id"]
        _hcand    = _hitl_info["candidate"]
        _hmod     = _hitl_info["mod_count"]
        _hq_types = [k for k in ["aptitude", "coding", "interview"] if _hq.get(k)]

        st.markdown(
            f"<div style='font-size:0.82rem;color:#64748B;margin-bottom:1rem'>"
            f"Review questions for <b style='color:#94A3B8'>{_hcand}</b>"
            f" &nbsp;·&nbsp; Modification loop: {_hmod}/3 &nbsp;·&nbsp; "
            "Accept to finalise, Reject to discard, or describe changes to Modify.</div>",
            unsafe_allow_html=True,
        )
        _show_questions_preview(_hq, _hq_types)
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

        def _apply_result(final_state):
            if _hitl_mode == "single":
                st.session_state["results"]      = final_state
                st.session_state["hitl_pending"] = False
                st.session_state["batch_results"] = []
            else:
                ridx = _hitl_info["result_idx"]
                st.session_state["batch_results"][ridx]["state"] = final_state
                hmap = st.session_state.get("hitl_pending_map", {})
                hmap.pop(result_key, None)
                st.session_state["hitl_pending_map"] = hmap

        _ha_col, _hr_col, _hm_col = st.columns([1, 1, 2])
        with _ha_col:
            if st.button("✓  Accept", key=f"hitl_accept_{_rk}", type="primary", use_container_width=True):
                with st.spinner("Finalising questions…"):
                    _final = resume_question_generation("accept", "", _ht_id)
                _apply_result(_final)
                st.rerun()
        with _hr_col:
            if st.button("✗  Reject", key=f"hitl_reject_{_rk}", use_container_width=True):
                with st.spinner("Rejecting questions…"):
                    _final = resume_question_generation("reject", "", _ht_id)
                _apply_result(_final)
                st.rerun()
        with _hm_col:
            _mod_instr = st.text_input(
                "mod_instruction",
                key              = f"hitl_modify_input_{_rk}",
                label_visibility = "collapsed",
                placeholder      = "Describe changes (e.g. 'Add 2 harder system design questions')…",
            )
            if st.button(
                "✎  Modify", key=f"hitl_modify_btn_{_rk}",
                use_container_width=True,
                disabled=(not _mod_instr.strip()),
            ):
                with st.spinner("Regenerating questions…"):
                    _new = resume_question_generation("modify", _mod_instr.strip(), _ht_id)
                if _new.get("__interrupt__"):
                    _iv = _new["__interrupt__"][0].value
                    if _hitl_mode == "single":
                        st.session_state["hitl_questions"] = _iv.get("questions", {})
                        st.session_state["hitl_mod_count"] = _iv.get("modification_count", 0)
                        st.session_state["hitl_candidate"] = _iv.get("candidate", _hcand)
                        st.session_state["results"]        = _new
                    else:
                        hmap = st.session_state.get("hitl_pending_map", {})
                        hmap[result_key] = {
                            **_hitl_info,
                            "questions": _iv.get("questions", {}),
                            "mod_count": _iv.get("modification_count", 0),
                            "candidate": _iv.get("candidate", _hcand),
                        }
                        st.session_state["hitl_pending_map"] = hmap
                        st.session_state["batch_results"][_hitl_info["result_idx"]]["state"] = _new
                    st.rerun()
                else:
                    _apply_result(_new)
                    st.rerun()
        return

    if not questions or questions.get("message"):
        st.warning(questions.get("message", "Questions were not generated."))
        return

    _show_questions_preview(questions, question_types)

    md_content = _build_questions_markdown(questions, question_types, candidate_name)
    safe_name  = candidate_name.replace(" ", "_").replace("/", "_")
    st.download_button(
        label     = "Download Questions (.md)",
        data      = md_content,
        file_name = f"questions_{safe_name}.md",
        mime      = "text/markdown",
        key       = f"dl_questions_{safe_name}",
    )


def _show_parsed_result(parsed: dict, state: dict, result_key: str = ""):
    """Render full candidate results — candidate card, score grid, 7 tabs."""

    parse_failed          = not parsed or not parsed.get("name")
    skill_match           = state.get("skill_match", {})
    project_assessment    = state.get("project_assessment", {})
    experience_validation = state.get("experience_validation", {})
    final_ranking         = state.get("final_ranking", {})

    if parse_failed:
        st.error("Resume parser returned no structured data — check the **Errors & Debug** tab.")
    else:
        name          = parsed.get("name", "—")
        exp_years     = parsed.get("experience_years", 0)
        n_skills      = len(parsed.get("skills", []))
        n_projects    = len(parsed.get("projects", []))
        github_url    = parsed.get("github_url", "")
        graduation_yr = parsed.get("graduation_year", 0)

        skill_score    = skill_match.get("match_score", None)           if skill_match           else None
        project_score  = project_assessment.get("project_score", None)  if project_assessment    else None
        exp_score      = experience_validation.get("consistency_score", None) if experience_validation else None
        final_score    = final_ranking.get("final_score", None)          if final_ranking          else None
        recommendation = final_ranking.get("recommendation", "")         if final_ranking          else ""

        gh_chip = (f"<a href='{github_url}' target='_blank' "
                   f"style='color:#60A5FA;text-decoration:none;font-size:0.8rem'>"
                   f"🔗 GitHub</a>") if github_url else ""
        gy_chip = (f"<span class='meta-chip'>Class of {graduation_yr}</span>"
                   ) if graduation_yr else ""
        rec_chip = ""
        if recommendation:
            rc = _rec_color(recommendation)
            rec_chip = (f"<span style='background:{rc};color:white;padding:3px 14px;"
                        f"border-radius:999px;font-size:0.78rem;font-weight:700'>"
                        f"{recommendation}</span>")

        st.markdown(
            f"<div class='cand-card'>"
            f"<div class='cand-name' title='{name}'>{name}</div>"
            f"<div class='cand-meta'>"
            f"<span class='meta-chip'>⏱ {exp_years} yrs experience</span>"
            f"<span class='meta-chip'>🛠 {n_skills} skills</span>"
            f"<span class='meta-chip'>💡 {n_projects} projects</span>"
            f"{gy_chip}{gh_chip}{rec_chip}"
            f"</div></div>",
            unsafe_allow_html=True,
        )

        g1, g2, g3, g4 = st.columns(4)
        g1.markdown(_score_card_html("Skill Match",   skill_score,   "35% weight"), unsafe_allow_html=True)
        g2.markdown(_score_card_html("Project Score", project_score, "40% weight"), unsafe_allow_html=True)
        g3.markdown(_score_card_html("Experience",    exp_score,     "25% weight"), unsafe_allow_html=True)
        g4.markdown(_score_card_html("Final Score",   final_score,   "Weighted avg"), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    _rec        = state.get("final_ranking", {}).get("recommendation", "")
    _show_q_tab = bool(state.get("question_types")) and _rec not in ("Reject", "")
    _q_label    = "Questions" if _show_q_tab else "Questions (N/A)"

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Parsed Resume",
        "Skill Match",
        "Project Assessment",
        "Experience",
        "Final Ranking",
        _q_label,
        "Agent Steps",
        "Errors & Debug",
    ])

    with tab1:
        if parse_failed:
            st.warning("No structured data was extracted. Check the Errors & Debug tab.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("<div class='slabel'>Skills</div>", unsafe_allow_html=True)
                skills = parsed.get("skills", [])
                if skills:
                    st.markdown(
                        " ".join(f'<span class="pill pill-blue">{s}</span>' for s in skills),
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown("<span style='color:#475569'>No skills found</span>",
                                unsafe_allow_html=True)

                st.markdown("<div class='slabel'>Projects</div>", unsafe_allow_html=True)
                for p in parsed.get("projects", []) or ["No projects found"]:
                    st.markdown(
                        f"<div style='padding:4px 0;font-size:0.89rem;color:#CBD5E1;"
                        f"border-bottom:1px solid #334155'>• {p}</div>",
                        unsafe_allow_html=True,
                    )

            with c2:
                st.markdown("<div class='slabel'>Education</div>", unsafe_allow_html=True)
                for e in parsed.get("education", []) or ["Not found"]:
                    st.markdown(
                        f"<div style='padding:4px 0;font-size:0.89rem;color:#CBD5E1;"
                        f"border-bottom:1px solid #334155'>• {e}</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown("<div class='slabel'>GitHub</div>", unsafe_allow_html=True)
                gh = parsed.get("github_url", "")
                st.markdown(
                    f"<a href='{gh}' target='_blank' style='color:#60A5FA;font-size:0.9rem'>{gh}</a>"
                    if gh else "<span style='color:#475569;font-size:0.88rem'>Not provided</span>",
                    unsafe_allow_html=True,
                )

                portfolio = parsed.get("portfolio_urls", [])
                if portfolio:
                    st.markdown("<div class='slabel'>Portfolio / Links</div>",
                                unsafe_allow_html=True)
                    for url in portfolio:
                        st.markdown(
                            f"<a href='{url}' target='_blank' style='color:#60A5FA;"
                            f"font-size:0.88rem'>{url}</a>",
                            unsafe_allow_html=True,
                        )

                st.markdown("<div class='slabel'>Graduation Year</div>", unsafe_allow_html=True)
                gy = parsed.get("graduation_year", 0)
                st.markdown(
                    f"<span style='font-weight:600;color:#F1F5F9'>{gy if gy else '—'}</span>",
                    unsafe_allow_html=True,
                )

    with tab2:
        _show_skill_match(skill_match)

    with tab3:
        _show_project_assessment(project_assessment)

    with tab4:
        _show_experience_validation(experience_validation)

    with tab5:
        ckey = result_key or (parsed.get("name", "candidate") if not parse_failed else result_key)
        _show_final_ranking(final_ranking, key=ckey, state=state)

    with tab6:
        if not _show_q_tab:
            st.info("Question generation was not requested, or this candidate was rejected.")
        else:
            _show_questions_tab(state, result_key=result_key)

    with tab7:
        steps = state.get("agent_steps", [])
        if steps:
            text = "\n".join(f"[{i+1:02d}]  {s}" for i, s in enumerate(steps))
            st.markdown(f'<div class="step-log">{text}</div>', unsafe_allow_html=True)
        else:
            st.info("No agent steps recorded.")

    with tab8:
        errors = state.get("errors", [])
        if errors:
            st.markdown("<div class='slabel'>Pipeline Errors</div>", unsafe_allow_html=True)
            for err in errors:
                st.error(err)
        else:
            st.success("No pipeline errors recorded.")

        extracted = state.get("_extracted_text", "")
        if extracted:
            with st.expander(f"Extracted resume text ({len(extracted)} chars)"):
                st.text(extracted[:3000] + ("…" if len(extracted) > 3000 else ""))

        with st.expander("Raw state (JSON)"):
            st.json({k: v for k, v in state.items()
                     if k not in ("messages", "_extracted_text")})


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

if run_btn and os.getenv("OPENAI_API_KEY"):

    # ── Paste text mode ──────────────────────────────────────────────────────
    if input_mode == "Paste text" and resume_text.strip() and jd_text.strip():

        st.markdown(
            "<div class='proc-banner'>"
            "  <div class='proc-dot proc-dot-loading'></div>"
            "  <div>"
            "    <div style='font-weight:700;color:#F1F5F9;font-size:0.95rem'>Running AI Pipeline</div>"
            "    <div style='font-size:0.78rem;color:#64748B;margin-top:2px'>"
            "      6 agents active — this takes ~30–60 seconds</div>"
            "  </div>"
            "  <span class='proc-badge proc-badge-loading' style='margin-left:auto'>Processing</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        progress = st.progress(0, text="Initialising…")

        with st.expander("Live Agent Logs", expanded=True):
            log_box   = st.empty()
            log_lines = []

        try:
            _reload_pipeline_modules()
            from graph.resume_pipeline import run_resume_screening
            progress.progress(20, text="Agents running — this takes ~30–60 seconds…")
            start     = time.time()
            thread_id = str(uuid.uuid4())
            final_state = run_resume_screening(
                resume_text.strip(), jd_text.strip(),
                _selected_question_types, thread_id,
            )
            elapsed = time.time() - start

            for step in final_state.get("agent_steps", []):
                log_lines.append(f"  {step}")
            if log_lines:
                log_box.code("\n".join(log_lines), language="")

            progress.progress(100, text=f"Done — {elapsed:.1f}s")

            st.markdown(
                f"<div class='proc-done-card'>"
                f"  <div class='proc-dot proc-dot-done'></div>"
                f"  <div>"
                f"    <div style='font-weight:700;color:#4ADE80;font-size:0.92rem'>Pipeline Complete</div>"
                f"    <div style='font-size:0.76rem;color:#166534;margin-top:2px'>"
                f"      Finished in {elapsed:.1f}s · Results below</div>"
                f"  </div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if final_state.get("__interrupt__"):
                iv = final_state["__interrupt__"][0].value
                st.session_state["hitl_pending"]      = True
                st.session_state["hitl_questions"]    = iv.get("questions", {})
                st.session_state["hitl_thread_id"]    = thread_id
                st.session_state["hitl_candidate"]    = iv.get("candidate", "")
                st.session_state["hitl_mod_count"]    = iv.get("modification_count", 0)
                st.session_state["hitl_partial_state"] = final_state
                st.session_state["results"]           = final_state
                st.session_state["batch_results"]     = []
            else:
                st.session_state["hitl_pending"]  = False
                st.session_state["results"]       = final_state
                st.session_state["batch_results"] = []

        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.exception(e)

    # ── Upload mode ──────────────────────────────────────────────────────────
    elif input_mode == "Upload file(s)" and uploaded_files and jd_text.strip():

        st.markdown(
            f"<div class='proc-banner'>"
            f"  <div style='font-size:1.3rem'>📂</div>"
            f"  <div>"
            f"    <div style='font-weight:700;color:#F1F5F9;font-size:0.95rem'>"
            f"      Processing {len(uploaded_files)} Resume(s)</div>"
            f"    <div style='font-size:0.78rem;color:#64748B;margin-top:2px'>"
            f"      Full AI pipeline for each candidate — ~30–60s per resume</div>"
            f"  </div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        _reload_pipeline_modules()
        overall_bar   = st.progress(0, text="Starting…")
        batch_results = []
        st.session_state["hitl_pending_map"] = {}

        for idx, uf in enumerate(uploaded_files):
            file_status = st.empty()

            file_status.markdown(
                f"<div class='proc-file-card'>"
                f"  <div class='proc-dot proc-dot-loading'></div>"
                f"  <div style='flex:1;min-width:0'>"
                f"    <div class='proc-filename'>{uf.name}</div>"
                f"    <div class='proc-meta'>Extracting text…</div>"
                f"  </div>"
                f"  <span class='proc-badge proc-badge-loading'>Extracting</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            try:
                text = _extract_text_from_upload(uf)
                if text.lower().startswith("error"):
                    file_status.markdown(
                        f"<div class='proc-file-card'>"
                        f"  <div class='proc-dot proc-dot-error'></div>"
                        f"  <div style='flex:1;min-width:0'>"
                        f"    <div class='proc-filename'>{uf.name}</div>"
                        f"    <div class='proc-meta'>Extraction failed</div>"
                        f"  </div>"
                        f"  <span class='proc-badge proc-badge-error'>Error</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    batch_results.append({"filename": uf.name, "status": "error",
                                          "error": text, "state": {}, "elapsed": 0})
                else:
                    file_status.markdown(
                        f"<div class='proc-file-card'>"
                        f"  <div class='proc-dot proc-dot-loading'></div>"
                        f"  <div style='flex:1;min-width:0'>"
                        f"    <div class='proc-filename'>{uf.name}</div>"
                        f"    <div class='proc-meta'>AI agents screening…</div>"
                        f"  </div>"
                        f"  <span class='proc-badge proc-badge-loading'>Screening</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    _tid   = str(uuid.uuid4())
                    _rk_b  = f"{idx}_{uf.name}"  # unique result key for this candidate
                    state, elapsed = _screen_single(text, jd_text, _selected_question_types, _tid)

                    # Batch mode: store HITL state per-candidate so the loop keeps going
                    if state.get("__interrupt__"):
                        iv    = state["__interrupt__"][0].value
                        _hmap = st.session_state.setdefault("hitl_pending_map", {})
                        _hmap[_rk_b] = {
                            "thread_id":  _tid,
                            "questions":  iv.get("questions", {}),
                            "candidate":  iv.get("candidate", ""),
                            "mod_count":  iv.get("modification_count", 0),
                            "result_idx": len(batch_results),
                        }

                    state["_extracted_text"] = text
                    candidate = state.get("parsed_resume", {}).get("name") or "?"
                    has_data  = bool(state.get("parsed_resume", {}).get("name"))
                    if has_data:
                        file_status.markdown(
                            f"<div class='proc-file-card'>"
                            f"  <div class='proc-dot proc-dot-done'></div>"
                            f"  <div style='flex:1;min-width:0'>"
                            f"    <div class='proc-filename'>{uf.name}</div>"
                            f"    <div class='proc-meta'>{candidate} &nbsp;·&nbsp; {elapsed}s</div>"
                            f"  </div>"
                            f"  <span class='proc-badge proc-badge-done'>Done</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        file_status.markdown(
                            f"<div class='proc-file-card'>"
                            f"  <div class='proc-dot proc-dot-warn'></div>"
                            f"  <div style='flex:1;min-width:0'>"
                            f"    <div class='proc-filename'>{uf.name}</div>"
                            f"    <div class='proc-meta'>Parse failed &nbsp;·&nbsp; {elapsed}s</div>"
                            f"  </div>"
                            f"  <span class='proc-badge proc-badge-warn'>Warning</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    batch_results.append({"filename": uf.name, "status": "success",
                                          "state": state, "elapsed": elapsed})

            except Exception as e:
                file_status.markdown(
                    f"<div class='proc-file-card'>"
                    f"  <div class='proc-dot proc-dot-error'></div>"
                    f"  <div style='flex:1;min-width:0'>"
                    f"    <div class='proc-filename'>{uf.name}</div>"
                    f"    <div class='proc-meta'>Failed: {e}</div>"
                    f"  </div>"
                    f"  <span class='proc-badge proc-badge-error'>Failed</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                batch_results.append({"filename": uf.name, "status": "error",
                                      "error": str(e), "state": {}, "elapsed": 0})

            overall_bar.progress(
                int((idx + 1) / len(uploaded_files) * 100),
                text=f"Processed {idx+1}/{len(uploaded_files)}",
            )

        done_count = sum(1 for r in batch_results if r["status"] == "success")
        err_count  = len(batch_results) - done_count
        st.markdown(
            f"<div class='proc-done-card'>"
            f"  <div class='proc-dot proc-dot-done'></div>"
            f"  <div>"
            f"    <div style='font-weight:700;color:#4ADE80;font-size:0.92rem'>"
            f"      Batch Complete — {done_count}/{len(batch_results)} screened</div>"
            f"    <div style='font-size:0.76rem;color:#166534;margin-top:2px'>"
            f"      {err_count} error(s) &nbsp;·&nbsp; Results ranked below</div>"
            f"  </div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.session_state["batch_results"] = batch_results
        st.session_state["results"]       = {}


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS — SINGLE RESUME
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.get("results"):
    state  = st.session_state["results"]
    parsed = state.get("parsed_resume", {})
    st.markdown(
        "<div style='border-top:1px solid #334155;margin:1.2rem 0'></div>"
        "<div style='font-size:1.1rem;font-weight:700;color:#F1F5F9;margin-bottom:1rem'>"
        "Screening Results</div>",
        unsafe_allow_html=True,
    )
    _show_parsed_result(parsed, state)


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS — BATCH RESUMES
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.get("batch_results"):
    batch = st.session_state["batch_results"]
    st.markdown(
        "<div style='border-top:1px solid #334155;margin:1.2rem 0'></div>"
        f"<div style='font-size:1.1rem;font-weight:700;color:#F1F5F9;margin-bottom:1rem'>"
        f"Batch Results &nbsp;·&nbsp; {len(batch)} Candidate(s)</div>",
        unsafe_allow_html=True,
    )

    parsed_ok = [r for r in batch if r.get("state", {}).get("parsed_resume", {}).get("name")]
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Total Submitted",       len(batch))
    sc2.metric("Successfully Screened", len(parsed_ok))
    sc3.metric("Failed / No Data",      len(batch) - len(parsed_ok))

    ranked_rows = []
    for r in batch:
        if r["status"] != "success":
            continue
        s   = r["state"]
        pr  = s.get("parsed_resume", {})
        sm  = s.get("skill_match", {})
        pa  = s.get("project_assessment", {})
        ev  = s.get("experience_validation", {})
        fr  = s.get("final_ranking", {})

        name    = pr.get("name", r["filename"])
        skill_s = sm.get("match_score",       None) if sm else None
        proj_s  = pa.get("project_score",     None) if pa else None
        exp_s   = ev.get("consistency_score", None) if ev else None
        final_s = fr.get("final_score",       None) if fr else None
        rec     = fr.get("recommendation",    "—")  if fr else "—"

        ranked_rows.append({
            "name":    name,
            "file":    r["filename"],
            "skill":   skill_s,
            "project": proj_s,
            "exp":     exp_s,
            "final":   final_s if isinstance(final_s, int) else -1,
            "rec":     rec,
        })

    if ranked_rows:
        ranked_rows.sort(key=lambda x: x["final"], reverse=True)
        rank_icons = ["🥇", "🥈", "🥉"]

        st.markdown(
            "<div style='font-size:0.88rem;font-weight:600;color:#F1F5F9;"
            "margin:1.2rem 0 0.5rem'>Candidate Ranking</div>"
            "<div style='font-size:0.75rem;color:#475569;margin-bottom:0.8rem'>"
            "Sorted by Final Score — highest first</div>",
            unsafe_allow_html=True,
        )

        def _rtd(val):
            if not isinstance(val, (int, float)):
                return "<td style='text-align:center;color:#475569'>—</td>"
            c, _, _ = _sc(val)
            return (f"<td style='text-align:center;"
                    f"font-weight:700;color:{c}'>{val}/100</td>")

        rows_html = ""
        for i, row in enumerate(ranked_rows):
            ri   = rank_icons[i] if i < 3 else f"#{i+1}"
            rc   = _rec_color(row["rec"])
            fd   = row["final"]
            fc, _, _ = _sc(fd if fd >= 0 else None)
            fd_html = (
                f"<td style='text-align:center;font-weight:800;color:{fc}'>{fd}/100</td>"
                if fd >= 0 else
                "<td style='text-align:center;color:#475569'>—</td>"
            )
            rows_html += (
                f"<tr>"
                f"<td style='text-align:center;font-size:1.15rem'>{ri}</td>"
                f"<td>"
                f"<div class='rt-name' title='{row['name']}'>{row['name']}</div>"
                f"<div class='rt-file'>{row['file']}</div>"
                f"</td>"
                f"{_rtd(row['skill'])}"
                f"{_rtd(row['project'])}"
                f"{_rtd(row['exp'])}"
                f"{fd_html}"
                f"<td><span class='rec-pill' style='background:{rc}'>{row['rec']}</span></td>"
                f"</tr>"
            )

        st.markdown(
            f"<table class='rtable'>"
            f"<thead><tr>"
            f"<th style='width:50px'>Rank</th>"
            f"<th>Candidate</th>"
            f"<th style='text-align:center'>Skill</th>"
            f"<th style='text-align:center'>Projects</th>"
            f"<th style='text-align:center'>Experience</th>"
            f"<th style='text-align:center'>Final Score</th>"
            f"<th>Recommendation</th>"
            f"</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            f"</table>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:0.88rem;font-weight:600;color:#F1F5F9;"
        "margin-bottom:0.6rem'>Individual Details</div>",
        unsafe_allow_html=True,
    )
    for idx, r in enumerate(batch):
        has_name = bool(r.get("state", {}).get("parsed_resume", {}).get("name"))
        icon     = "✅" if has_name else ("❌" if r["status"] == "error" else "⚠️")
        cname    = (r["state"].get("parsed_resume", {}).get("name", "")
                    if r["status"] == "success" else "")
        rec      = (r["state"].get("final_ranking", {}).get("recommendation", "")
                    if r["status"] == "success" else "")

        label = f"{icon}  {r['filename']}"
        if cname:
            label += f"  ·  {cname}"
        if rec:
            label += f"  [{rec}]"
        label += f"  —  {r.get('elapsed', 0)}s"

        with st.expander(label, expanded=(len(batch) == 1)):
            if r["status"] == "error":
                st.error(r.get("error", "Unknown error"))
            else:
                _show_parsed_result(
                    r["state"].get("parsed_resume", {}),
                    r["state"],
                    result_key=f"{idx}_{r['filename']}",
                )


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    "<div style='text-align:center;color:#334155;font-size:0.76rem;"
    "padding:1.5rem 0 0.5rem;border-top:1px solid #1E293B;margin-top:1rem'>"
    "Resume Screening System &nbsp;·&nbsp; LangGraph + OpenAI + Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
