"""
StartAssist — AI-Powered Government Scheme Discovery Assistant for Indian Startups
Streamlit UI — app.py
"""

import sys
import os
import time
from datetime import datetime

# ── Path setup & env loading (MUST happen before any src imports) ──────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "src", ".env"))

# ── Streamlit import ───────────────────────────────────────────────────────────
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="StartAssist | AI Government Scheme Discovery",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── RAG pipeline import ────────────────────────────────────────────────────────
from rag_pipeline import create_llm, generate_answer  # noqa: E402

# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
/* ─── Global resets & base ─────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0e1a !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stApp"] {
    background-color: #0a0e1a !important;
}

/* ─── Hide Streamlit default header & footer ────────────────────────────────── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ─── Sidebar ───────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #0d1117 !important;
    border-right: 1px solid #1e2d4a !important;
}
[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}
[data-testid="stSidebarContent"] {
    padding: 1rem !important;
}

/* ─── Main content padding ──────────────────────────────────────────────────── */
[data-testid="stMainBlockContainer"] {
    padding-top: 0 !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}

/* ─── Scrollbar ─────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e40af; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #3b82f6; }

/* ─── Header banner ─────────────────────────────────────────────────────────── */
.header-banner {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 40%, #1e1b4b 70%, #0a0e1a 100%);
    border: 1px solid #1e2d4a;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.header-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 40%, rgba(30,64,175,0.15) 0%, transparent 50%),
                radial-gradient(circle at 80% 60%, rgba(59,130,246,0.08) 0%, transparent 40%);
    pointer-events: none;
}
.header-logo {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #3b82f6, #1e40af);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    line-height: 1.1;
    margin: 0;
}
.header-tagline {
    color: #94a3b8;
    font-size: 1rem;
    font-weight: 400;
    margin-top: 0.4rem;
    letter-spacing: 0.02em;
}
.header-accents {
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    display: flex;
    flex-direction: column;
    gap: 3px;
    opacity: 0.7;
}
.accent-saffron { height: 5px; width: 60px; background: #FF9933; border-radius: 2px; }
.accent-white   { height: 5px; width: 60px; background: rgba(255,255,255,0.6); border-radius: 2px; }
.accent-green   { height: 5px; width: 60px; background: #138808; border-radius: 2px; }
.header-chakra {
    position: absolute;
    right: 3rem;
    bottom: 0.8rem;
    font-size: 2rem;
    opacity: 0.12;
}

/* ─── Buttons ────────────────────────────────────────────────────────────────── */
/* Primary action button */
[data-testid="stButton"] > button[kind="primary"],
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.6rem 1.6rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 0 0 0 rgba(59,130,246,0) !important;
    letter-spacing: 0.02em !important;
}
[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #2563eb 0%, #60a5fa 100%) !important;
    box-shadow: 0 0 20px rgba(59,130,246,0.45), 0 4px 15px rgba(30,64,175,0.4) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stButton"] > button:active {
    transform: translateY(0px) !important;
}

/* ─── Text area / input ──────────────────────────────────────────────────────── */
[data-testid="stTextArea"] textarea {
    background-color: #111827 !important;
    border: 1.5px solid #1e2d4a !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    font-size: 0.95rem !important;
    padding: 0.9rem 1rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    resize: vertical !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.2) !important;
    outline: none !important;
}
[data-testid="stTextArea"] textarea::placeholder {
    color: #4b5563 !important;
}

/* ─── Expanders ──────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background-color: #111827 !important;
    border: 1px solid #1e2d4a !important;
    border-radius: 10px !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stExpander"] summary {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
}

/* ─── Dividers ───────────────────────────────────────────────────────────────── */
hr {
    border-color: #1e2d4a !important;
    margin: 1rem 0 !important;
}

/* ─── Answer card ────────────────────────────────────────────────────────────── */
.answer-card {
    background: linear-gradient(145deg, #111827 0%, #0f172a 100%);
    border: 1px solid #1e40af;
    border-left: 4px solid #3b82f6;
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    margin-top: 1rem;
    animation: fadeInUp 0.4s ease;
    box-shadow: 0 4px 24px rgba(30,64,175,0.15), 0 1px 3px rgba(0,0,0,0.3);
}
.answer-card p, .answer-card li, .answer-card span {
    color: #e2e8f0 !important;
    line-height: 1.75 !important;
    font-size: 0.95rem !important;
}
.answer-card strong { color: #60a5fa !important; }
.answer-card h1, .answer-card h2, .answer-card h3 {
    color: #f1f5f9 !important;
}
.answer-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #1e2d4a;
}
.answer-header-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #60a5fa;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.answer-timestamp {
    font-size: 0.75rem;
    color: #4b5563;
    margin-left: auto;
}

/* ─── Source card ────────────────────────────────────────────────────────────── */
.source-card {
    background-color: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s ease;
    animation: fadeInUp 0.35s ease;
}
.source-card:hover {
    border-color: #3b82f6;
}
.source-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: #93c5fd;
    margin-bottom: 0.3rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.source-snippet {
    font-size: 0.78rem;
    color: #64748b;
    line-height: 1.5;
    margin-top: 0.25rem;
}

/* ─── Badge ──────────────────────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-blue {
    background: rgba(30,64,175,0.3);
    color: #93c5fd;
    border: 1px solid #1e40af;
}
.badge-green {
    background: rgba(16,185,129,0.15);
    color: #6ee7b7;
    border: 1px solid #10b981;
}
.badge-amber {
    background: rgba(245,158,11,0.15);
    color: #fcd34d;
    border: 1px solid #f59e0b;
}
.badge-version {
    background: linear-gradient(90deg, #1e40af, #3b82f6);
    color: #ffffff;
    border: none;
}

/* ─── Stat card ──────────────────────────────────────────────────────────────── */
.stat-card {
    background-color: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
}
.stat-card-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: #4b5563;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.3rem 0;
    border-bottom: 1px solid #1e2d4a;
}
.stat-row:last-child { border-bottom: none; }
.stat-label { font-size: 0.8rem; color: #64748b; }
.stat-value { font-size: 0.82rem; font-weight: 600; color: #93c5fd; }

/* ─── Disclaimer card ────────────────────────────────────────────────────────── */
.disclaimer-card {
    background: rgba(245,158,11,0.05);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-top: 0.6rem;
}
.disclaimer-card p {
    font-size: 0.75rem;
    color: #92400e;
    color: #fbbf24;
    line-height: 1.6;
    margin: 0;
}

/* ─── History item ───────────────────────────────────────────────────────────── */
.history-item {
    background-color: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s ease;
    animation: fadeInUp 0.3s ease;
}
.history-item:hover { border-color: #3b82f6; }
.history-question {
    font-size: 0.85rem;
    font-weight: 600;
    color: #93c5fd;
    margin-bottom: 0.35rem;
}
.history-answer {
    font-size: 0.78rem;
    color: #64748b;
    line-height: 1.5;
}
.history-time {
    font-size: 0.7rem;
    color: #374151;
    margin-top: 0.4rem;
}

/* ─── Suggested question chips ───────────────────────────────────────────────── */
.sq-chip-container {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    margin-top: 0.5rem;
}
/* Override sidebar buttons to look like chips */
[data-testid="stSidebar"] [data-testid="stButton"] > button {
    background: rgba(30,64,175,0.15) !important;
    color: #93c5fd !important;
    border: 1px solid #1e40af !important;
    border-radius: 8px !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 0.4rem 0.75rem !important;
    text-align: left !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    box-shadow: none !important;
    white-space: normal !important;
    height: auto !important;
    line-height: 1.4 !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background: rgba(59,130,246,0.25) !important;
    border-color: #3b82f6 !important;
    box-shadow: 0 0 10px rgba(59,130,246,0.2) !important;
    transform: translateX(3px) !important;
    color: #bfdbfe !important;
}

/* ─── Knowledge base items ────────────────────────────────────────────────────── */
.kb-item {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    padding: 0.45rem 0.5rem;
    border-radius: 8px;
    margin-bottom: 0.3rem;
    transition: background 0.2s ease;
}
.kb-item:hover { background: rgba(30,64,175,0.1); }
.kb-icon { font-size: 0.85rem; flex-shrink: 0; margin-top: 0.05rem; }
.kb-label { font-size: 0.78rem; color: #94a3b8; line-height: 1.4; }

/* ─── Section header ─────────────────────────────────────────────────────────── */
.section-header {
    font-size: 0.72rem;
    font-weight: 700;
    color: #4b5563;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.6rem;
    margin-top: 1.2rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #1e2d4a;
}

/* ─── How-to steps ────────────────────────────────────────────────────────────── */
.step-item {
    display: flex;
    gap: 0.6rem;
    align-items: flex-start;
    margin-bottom: 0.55rem;
}
.step-num {
    background: linear-gradient(135deg, #1e40af, #3b82f6);
    color: #fff;
    border-radius: 50%;
    width: 20px;
    height: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.65rem;
    font-weight: 700;
    flex-shrink: 0;
    margin-top: 0.05rem;
}
.step-text { font-size: 0.8rem; color: #94a3b8; line-height: 1.45; }

/* ─── Sidebar app name ───────────────────────────────────────────────────────── */
.sidebar-app-name {
    font-size: 1.25rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #3b82f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.sidebar-footer {
    margin-top: 1.5rem;
    padding: 0.75rem;
    border: 1px solid #1e2d4a;
    border-radius: 10px;
    text-align: center;
    background: rgba(30,64,175,0.05);
}
.sidebar-footer p {
    font-size: 0.72rem;
    color: #374151;
    margin: 0;
    line-height: 1.6;
}
.sidebar-footer strong { color: #3b82f6; }

/* ─── Query input label ──────────────────────────────────────────────────────── */
.query-label {
    font-size: 0.88rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 0.4rem;
}

/* ─── Ask button wrapper ─────────────────────────────────────────────────────── */
.ask-button-wrapper [data-testid="stButton"] > button {
    width: 100%;
    padding: 0.75rem 1rem !important;
    font-size: 1.05rem !important;
    border-radius: 12px !important;
    background: linear-gradient(135deg, #1e40af 0%, #3b82f6 60%, #60a5fa 100%) !important;
    box-shadow: 0 0 0 0 rgba(59,130,246,0) !important;
}
.ask-button-wrapper [data-testid="stButton"] > button:hover {
    box-shadow: 0 0 30px rgba(59,130,246,0.5), 0 4px 20px rgba(30,64,175,0.5) !important;
    transform: translateY(-2px) !important;
}

/* ─── Spinner override ───────────────────────────────────────────────────────── */
[data-testid="stSpinner"] {
    color: #3b82f6 !important;
}

/* ─── Animations ─────────────────────────────────────────────────────────────── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.5; }
}
.pulse { animation: pulse 1.5s infinite ease-in-out; }

/* ─── Info/warning boxes ──────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
    background-color: rgba(30,64,175,0.1) !important;
    border: 1px solid #1e40af !important;
    border-radius: 10px !important;
    color: #93c5fd !important;
}

/* ─── Metric styling ─────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background-color: #111827 !important;
    border: 1px solid #1e2d4a !important;
    border-radius: 10px !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.75rem !important; }
[data-testid="stMetricValue"] { color: #93c5fd !important; }
</style>
"""

# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "trigger_query" not in st.session_state:
    st.session_state.trigger_query = False
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
if "last_stats" not in st.session_state:
    st.session_state.last_stats = {}

# ══════════════════════════════════════════════════════════════════════════════
#  LLM (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_llm():
    """Initialise and cache the Gemini LLM instance."""
    return create_llm()


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_BASE_DOCS = [
    (
        "📄",
        "credit-guarantee-scheme-for-startup.pdf",
        "Credit Guarantee Scheme for Startups",
    ),
    (
        "📄",
        "Guidelines for Startup India Seed Fund Scheme.pdf",
        "Startup India Seed Fund Scheme",
    ),
    (
        "📄",
        "MahaAgri AI Policy 2025 - 2029 English.pdf",
        "MahaAgri AI Policy 2025–2029",
    ),
    (
        "📄",
        "Maharashtra-Startup-Entrepreneurship-_-Innovation-Policy-2025.pdf",
        "Maharashtra Startup, Entrepreneurship & Innovation Policy 2025",
    ),
    (
        "📄",
        "MudraLoan-SalientFeatures-English.pdf",
        "MUDRA Loan Scheme",
    ),
    (
        "📄",
        "NIDHI-Seed-Support-Program-Guidelines.pdf",
        "NIDHI Seed Support Program",
    ),
    (
        "📄",
        "NIDHI_PRAYAS_2.0_Program_Guidelines_March_2026.pdf",
        "NIDHI PRAYAS 2.0",
    ),
    (
        "📄",
        "RKVY-RAFTAAR_Ent.pdf",
        "RKVY-RAFTAAR",
    ),
    (
        "📄",
        "Startup-Schemes-Playbook-June-2026.pdf",
        "Startup Schemes Playbook",
    ),
]

SUGGESTED_QUESTIONS = [
    "What is the Startup India Seed Fund Scheme and who is eligible?",
    "How can I apply for MUDRA loan as a new startup?",
    "What funding support does Maharashtra offer to startups?",
    "What is NIDHI PRAYAS 2.0 and what support does it provide?",
    "Which schemes are available for agri-tech startups?",
    "What is the Credit Guarantee Scheme for Startups?",
    "How does RKVY-RAFTAAR support agri-startups?",
]


# ══════════════════════════════════════════════════════════════════════════════
#  INJECT CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # App name + version badge
    st.markdown(
        """
        <div style="margin-bottom:0.2rem;">
            <span class="sidebar-app-name">🚀 StartAssist</span>
        </div>
        <div style="margin-bottom:1rem;">
            <span class="badge badge-version">v1.0</span>
            &nbsp;
            <span class="badge badge-green">● Live</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── How to use ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📌 How to use</div>', unsafe_allow_html=True)
    steps = [
        "Type your question about any Indian startup scheme.",
        "Click <strong>Ask StartAssist</strong> or choose a suggested query.",
        "Review the AI-generated answer with cited sources.",
        "Expand sources to read the original document excerpts.",
        "Always verify details on official government portals.",
    ]
    for i, step in enumerate(steps, 1):
        st.markdown(
            f"""<div class="step-item">
                    <div class="step-num">{i}</div>
                    <div class="step-text">{step}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    # ── Knowledge base ─────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📚 Knowledge Base</div>', unsafe_allow_html=True)
    for icon, _filename, label in KNOWLEDGE_BASE_DOCS:
        st.markdown(
            f"""<div class="kb-item">
                    <span class="kb-icon">{icon}</span>
                    <span class="kb-label">{label}</span>
                </div>""",
            unsafe_allow_html=True,
        )

    # ── Suggested questions ────────────────────────────────────────────────
    st.markdown('<div class="section-header">💡 Suggested Questions</div>', unsafe_allow_html=True)
    for q in SUGGESTED_QUESTIONS:
        if st.button(q, key=f"sq_{q[:30]}"):
            st.session_state.current_question = q
            st.session_state.trigger_query = True
            st.rerun()

    # ── Footer ─────────────────────────────────────────────────────────────
    st.markdown(
        """<div class="sidebar-footer">
            <p>Powered by<br>
            <strong>Gemini AI</strong> + <strong>FAISS</strong><br>
            <span style="color:#374151;font-size:0.65rem;">
                LangChain · Streamlit · Python
            </span></p>
        </div>""",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER BANNER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="header-banner">
        <div class="header-accents">
            <div class="accent-saffron"></div>
            <div class="accent-white"></div>
            <div class="accent-green"></div>
        </div>
        <p class="header-logo">🚀 StartAssist</p>
        <p class="header-tagline">
            AI-Powered Government Scheme Discovery for Indian Startups
            &nbsp;·&nbsp; 9 Knowledge Documents &nbsp;·&nbsp; FAISS Vector Search &nbsp;·&nbsp; Gemini AI
        </p>
        <div class="header-chakra">⚙️</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LAYOUT  (left 65% | right 35%)
# ══════════════════════════════════════════════════════════════════════════════
col_main, col_side = st.columns([0.65, 0.35], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
#  LEFT COLUMN — Query & Answer
# ─────────────────────────────────────────────────────────────────────────────
with col_main:
    st.markdown('<p class="query-label">🔎 Ask about any Indian government startup scheme</p>',
                unsafe_allow_html=True)

    # Text area — value driven by session state
    user_question = st.text_area(
        label="",
        value=st.session_state.current_question,
        placeholder=(
            "e.g. What is the Startup India Seed Fund Scheme and who is eligible?\n"
            "e.g. What funding does Maharashtra offer to agri-tech startups?"
        ),
        height=120,
        key="query_input",
        label_visibility="collapsed",
    )

    # Ask button
    st.markdown('<div class="ask-button-wrapper">', unsafe_allow_html=True)
    ask_clicked = st.button("🚀  Ask StartAssist", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Decide whether to run a query
    run_query = False
    query_text = user_question.strip()

    if ask_clicked and query_text:
        run_query = True

    if st.session_state.trigger_query and st.session_state.current_question.strip():
        query_text = st.session_state.current_question.strip()
        run_query = True
        st.session_state.trigger_query = False

    # ── Query execution ─────────────────────────────────────────────────────
    if run_query:
        # Reset current question after use
        st.session_state.current_question = ""

        answer_placeholder = st.empty()
        with answer_placeholder:
            with st.spinner("🔍 Searching knowledge base..."):
                llm = get_llm()

            with st.spinner("🤖 Generating answer with Gemini AI..."):
                t_start = time.time()
                try:
                    answer_text, retrieved_docs = generate_answer(query_text, llm)
                    elapsed = round(time.time() - t_start, 2)
                    success = True
                except Exception as exc:
                    answer_text = (
                        f"⚠️ An error occurred while generating the answer:\n\n`{exc}`\n\n"
                        "Please check your API key and vector store, then try again."
                    )
                    retrieved_docs = []
                    elapsed = round(time.time() - t_start, 2)
                    success = False

        # Store results in session state
        st.session_state.last_answer = answer_text
        st.session_state.last_sources = retrieved_docs
        st.session_state.last_stats = {
            "sources": len(retrieved_docs),
            "time": elapsed,
            "success": success,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

        # Append to history
        st.session_state.chat_history.insert(0, {
            "question": query_text,
            "answer": answer_text,
            "timestamp": datetime.now().strftime("%d %b %Y, %H:%M"),
        })

        # Rerun to refresh the page with new state
        st.rerun()

    # ── Display current answer ──────────────────────────────────────────────
    if st.session_state.last_answer:
        ts = st.session_state.last_stats.get("timestamp", "")
        st.markdown(
            f"""<div class="answer-card">
                <div class="answer-header">
                    <span style="font-size:1rem;">✨</span>
                    <span class="answer-header-title">StartAssist Answer</span>
                    <span class="answer-timestamp">🕐 {ts}</span>
                </div>""",
            unsafe_allow_html=True,
        )
        st.markdown(st.session_state.last_answer)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<p style="font-size:0.72rem;color:#374151;margin-top:0.25rem;">'
            '💡 Tip: You can copy the answer text above.</p>',
            unsafe_allow_html=True,
        )

    # ── Chat History ────────────────────────────────────────────────────────
    if len(st.session_state.chat_history) > 1:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-header">🕑 Recent Query History</div>',
            unsafe_allow_html=True,
        )
        # Show history items after the first (which is current)
        for item in st.session_state.chat_history[1:6]:  # max 5 history items
            short_answer = (
                item["answer"][:200].replace("\n", " ") + "…"
                if len(item["answer"]) > 200
                else item["answer"].replace("\n", " ")
            )
            st.markdown(
                f"""<div class="history-item">
                        <div class="history-question">❓ {item['question']}</div>
                        <div class="history-answer">{short_answer}</div>
                        <div class="history-time">🕐 {item['timestamp']}</div>
                    </div>""",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
#  RIGHT COLUMN — Sources & Info
# ─────────────────────────────────────────────────────────────────────────────
with col_side:
    # ── Retrieved Sources ───────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📎 Retrieved Sources</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.last_sources:
        for idx, doc in enumerate(st.session_state.last_sources, 1):
            source_file = doc.metadata.get("source_file", "Unknown document")
            page_num = doc.metadata.get("page", 0) + 1  # 0-based → display 1-based
            snippet = doc.page_content[:200].replace("\n", " ")
            if len(doc.page_content) > 200:
                snippet += "…"

            # Map filename to friendly label
            friendly_name = source_file
            for _icon, fname, label in KNOWLEDGE_BASE_DOCS:
                if fname.lower() in source_file.lower() or source_file.lower() in fname.lower():
                    friendly_name = label
                    break

            st.markdown(
                f"""<div class="source-card">
                        <div style="display:flex;align-items:center;gap:0.4rem;margin-bottom:0.35rem;">
                            <span style="font-size:0.9rem;">📄</span>
                            <span class="source-name" title="{source_file}">{friendly_name}</span>
                            <span class="badge badge-blue" style="margin-left:auto;flex-shrink:0;">
                                pg {page_num}
                            </span>
                        </div>""",
                unsafe_allow_html=True,
            )
            with st.expander(f"Excerpt #{idx}", expanded=False):
                st.markdown(
                    f'<p style="font-size:0.78rem;color:#64748b;line-height:1.6;">{snippet}</p>',
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """<div class="source-card" style="text-align:center;padding:1.5rem;">
                <p style="color:#374151;font-size:0.82rem;margin:0;">
                    Source documents will appear here after you ask a question.
                </p>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Query Stats ─────────────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">📊 Query Stats</div>',
        unsafe_allow_html=True,
    )
    stats = st.session_state.last_stats
    sources_count = stats.get("sources", "—")
    response_time = f"{stats.get('time', '—')} s" if stats.get("time") else "—"
    status_badge = (
        '<span class="badge badge-green">✓ Success</span>'
        if stats.get("success")
        else ('<span class="badge badge-amber">⚠ Error</span>' if "success" in stats else "—")
    )

    st.markdown(
        f"""<div class="stat-card">
                <div class="stat-card-title">Performance</div>
                <div class="stat-row">
                    <span class="stat-label">Sources Retrieved</span>
                    <span class="stat-value">{sources_count}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Response Time</span>
                    <span class="stat-value">{response_time}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">AI Model</span>
                    <span class="stat-value">Gemini</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Search Engine</span>
                    <span class="stat-value">FAISS</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Status</span>
                    <span class="stat-value">{status_badge}</span>
                </div>
            </div>""",
        unsafe_allow_html=True,
    )

    # ── Disclaimer ──────────────────────────────────────────────────────────
    st.markdown(
        """<div class="disclaimer-card">
            <p>⚠️ <strong>Disclaimer:</strong> The information provided by StartAssist is
            generated by AI from official government documents. Always verify scheme details,
            eligibility criteria, and application procedures on the respective official
            government portals before taking any action.</p>
        </div>""",
        unsafe_allow_html=True,
    )
