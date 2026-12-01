"""
app.py — "Who Said It?" Dunder Mifflin Scranton Documentary Studio
100% Pure Trained Machine Learning + Course-Aligned Diagnostics & Recommender
"""

from __future__ import annotations

import csv
import html
import io
import os
import random
import subprocess
import sys
import threading
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import (
    BASE_DIR,
    artifacts_ready,
    load_artifacts,
    predict,
    predict_script,
)
from ui_data import (
    COURSE_CONCEPTS,
    DIAGNOSTIC_PLOTS,
    DUNDIE_AWARDS,
    PRESET_SCENES,
    QUIZ_BANK,
    SAMPLE_QUOTES,
    VIBE_PROFILES,
    compute_token_contributions,
    get_character_svg,
    get_character_top_terms,
    get_head_to_head_terms,
    get_profile,
    summarize_prediction,
)

# ---------------------------------------------------------------------------
# Page Config & Bespoke "The Office" Documentary Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Who Said It? — Dunder Mifflin Scranton NLP",
    page_icon="📎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --dm-paper: #F5F1E6;
    --dm-surface: #FFFDF8;
    --dm-manila: #EAE3D2;
    --dm-navy: #0F2A44;
    --dm-navy-deep: #091B2D;
    --dm-ink: #161E27;
    --dm-muted: #525E6B;
    --dm-border: #D6CEBC;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--dm-ink);
}

.block-container {
    max-width: 1220px;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: rgba(245, 241, 230, 0.88);
    backdrop-filter: blur(8px);
}
div[data-testid="stDecoration"] {
    display: none;
}

section[data-testid="stSidebar"] {
    background-color: #EAE3D2;
    border-right: 1px solid var(--dm-border);
}

/* Iconic Dunder Mifflin Masthead */
.dm-masthead {
    background: linear-gradient(135deg, #0F2A44 0%, #091B2D 100%);
    color: #F5F1E6;
    padding: 1.35rem 1.65rem;
    border-radius: 16px;
    border: 2px solid #081523;
    box-shadow: 0 12px 28px rgba(9, 27, 45, 0.18);
    margin-bottom: 1.15rem;
}
.dm-masthead-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
}
.dm-brand-wrap {
    display: flex;
    align-items: center;
    gap: 1rem;
}
.dm-logo-box {
    background: #0B1117;
    border: 2px solid #F5F1E6;
    padding: 0.45rem 0.72rem;
    border-radius: 6px;
    text-align: left;
    line-height: 0.95;
    box-shadow: 0 4px 10px rgba(0,0,0,0.35);
    flex-shrink: 0;
}
.dm-logo-main {
    font-weight: 800;
    font-size: 1.08rem;
    letter-spacing: 0.06em;
    color: #FFFFFF;
    text-transform: uppercase;
}
.dm-logo-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.52rem;
    letter-spacing: 0.13em;
    color: #CBD5E1;
    margin-top: 0.22rem;
    text-transform: uppercase;
}
.dm-title {
    margin: 0;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    line-height: 1.1;
}
.dm-subtitle {
    margin: 0.28rem 0 0 0;
    font-size: 0.95rem;
    color: #D2E0ED;
}
@keyframes dmPulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}
.dm-rec-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #F8FAFC;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
}
.dm-rec-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #EF4444;
    display: inline-block;
    animation: dmPulse 1.4s infinite ease-in-out;
}
.dm-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.95rem;
}
.dm-meta-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.73rem;
    background: rgba(245, 241, 230, 0.11);
    border: 1px solid rgba(245, 241, 230, 0.22);
    color: #F5F1E6;
    padding: 0.26rem 0.65rem;
    border-radius: 8px;
}

/* Documentary Talking-Head Frame */
.dm-confessional {
    position: relative;
    background: repeating-linear-gradient(
        180deg,
        #FFFDF8 0px,
        #FFFDF8 14px,
        #F7F3E9 14px,
        #F7F3E9 17px
    );
    border: 1px solid var(--dm-border);
    border-radius: 16px;
    padding: 1.25rem 1.45rem;
    margin: 0.75rem 0 1rem 0;
    box-shadow: 0 8px 22px rgba(15, 42, 68, 0.08);
}
.dm-vf-corner {
    position: absolute;
    width: 16px;
    height: 16px;
    border-color: #0F2A44;
    border-style: solid;
    opacity: 0.55;
}
.dm-vf-tl { top: 8px; left: 8px; border-width: 2.5px 0 0 2.5px; }
.dm-vf-tr { top: 8px; right: 8px; border-width: 2.5px 2.5px 0 0; }
.dm-vf-bl { bottom: 8px; left: 8px; border-width: 0 0 2.5px 2.5px; }
.dm-vf-br { bottom: 8px; right: 8px; border-width: 0 2.5px 2.5px 0; }

.dm-confessional-inner {
    display: flex;
    align-items: center;
    gap: 1.15rem;
    flex-wrap: wrap;
}
.dm-verdict-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    display: inline-block;
    margin-bottom: 0.3rem;
}

/* Cards */
.dm-card {
    background: var(--dm-surface);
    border: 1px solid var(--dm-border);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    box-shadow: 0 3px 12px rgba(22, 30, 39, 0.04);
    height: 100%;
}
.dm-card-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--dm-muted);
    margin-bottom: 0.55rem;
}
.dm-card-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}
.dm-card-name {
    font-size: 1.16rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
}
.dm-card-role {
    font-size: 0.78rem;
    color: var(--dm-muted);
    margin: 0.1rem 0 0 0;
}
.dm-progress-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: #E5DFD0;
    overflow: hidden;
    margin: 0.4rem 0 0.5rem 0;
}
.dm-progress-fill {
    height: 100%;
    border-radius: 999px;
}
.dm-card-foot {
    font-size: 0.78rem;
    color: var(--dm-muted);
}

/* Vote tally list */
.dm-vote-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.79rem;
    padding: 0.2rem 0;
    border-bottom: 1px dashed #E6DFCF;
}
.dm-vote-row:last-child {
    border-bottom: none;
}

/* Token attribution pills */
.dm-token-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.5rem 0 0.75rem 0;
}
.dm-token {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    padding: 0.28rem 0.62rem;
    border-radius: 8px;
    border: 1px solid;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.dm-token-pos {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
}
.dm-token-neg {
    background: #FEF2F2;
    border-color: #FECACA;
    color: #991B1B;
}
.dm-token-neutral {
    background: #F3F1EC;
    border-color: #D6CEBC;
    color: #4B5563;
}

/* Recommender Card */
.dm-rec-card {
    background: #FFFDF8;
    border: 1px solid var(--dm-border);
    border-left: 5px solid #0F766E;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
}

/* Inter-Office Memo & Fax Styling */
.dm-memo {
    background: #FFFDF8;
    border: 1px solid var(--dm-border);
    border-top: 6px solid var(--dm-navy);
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 6px 18px rgba(22, 30, 39, 0.05);
    margin: 0.75rem 0 1rem 0;
}
.dm-memo-quote {
    font-size: 1.28rem;
    font-weight: 700;
    line-height: 1.45;
    color: var(--dm-ink);
    margin: 0.4rem 0 0 0;
}
.dm-fax-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    background: #EFECE4;
    border: 1px dashed #B5AA92;
    border-radius: 10px;
    padding: 0.65rem 0.95rem;
    color: #334155;
    margin-bottom: 0.75rem;
}
.dm-script-row {
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    background: var(--dm-surface);
    border: 1px solid var(--dm-border);
    border-radius: 12px;
    padding: 0.78rem 1rem;
    margin-bottom: 0.55rem;
}
.dm-script-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.25rem;
}
.dm-badge-soft {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.71rem;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    font-weight: 600;
}

/* Pill-style horizontal radio groups */
div[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 0.45rem;
    flex-wrap: wrap;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label {
    background: #FFFDF8;
    border: 1px solid var(--dm-border);
    border-radius: 999px;
    padding: 0.24rem 0.78rem;
    transition: all 0.15s ease;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
    border-color: var(--dm-navy);
    background: #EFF4F8;
}

.dm-bulletin-banner {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #525E6B;
    margin-bottom: 0.35rem;
}

/* Sidebar stats & Dundie shelf */
.dm-stat-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.5rem;
    margin-bottom: 0.75rem;
}
.dm-stat-box {
    background: #FFFDF8;
    border: 1px solid var(--dm-border);
    border-radius: 10px;
    padding: 0.58rem 0.72rem;
}
.dm-stat-label {
    font-size: 0.68rem;
    color: var(--dm-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.dm-stat-val {
    font-size: 1.12rem;
    font-weight: 800;
    color: var(--dm-navy);
}
.dm-dundie-pill {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    background: #FEF3C7;
    border: 1px solid #F59E0B;
    color: #92400E;
    padding: 0.22rem 0.55rem;
    border-radius: 999px;
    margin: 0.15rem 0.2rem 0.15rem 0;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Artifacts & Session State
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_train_lock() -> threading.Lock:
    return threading.Lock()


@st.cache_resource
def get_artifacts():
    try:
        return load_artifacts()
    except FileNotFoundError:
        return None


def ensure_artifacts() -> bool:
    """Ensure trained ML artifacts exist; auto-bootstrap once on fresh cloud deploy."""
    if artifacts_ready():
        return True

    lock = _get_train_lock()
    with lock:
        if artifacts_ready():
            return True

        plots_present = all(
            os.path.exists(os.path.join(BASE_DIR, p["file"]))
            for p in DIAGNOSTIC_PLOTS
        )
        cmd = [sys.executable, os.path.join(BASE_DIR, "backend.py"), "--single-thread"]
        if plots_present:
            cmd.append("--no-plots")

        with st.status(
            "📎 First-time setup: Training Dunder Mifflin pure-ML models (~60s)...",
            expanded=True,
        ) as status:
            log_box = st.empty()
            tail_lines: list[str] = []
            try:
                with subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=BASE_DIR,
                ) as proc:
                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            line = raw_line.strip()
                            if line:
                                tail_lines.append(line)
                                tail_lines = tail_lines[-25:]
                                log_box.markdown(f"**Status:** `{line}`")
                    rc = proc.wait()

                if rc == 0 and artifacts_ready():
                    status.update(
                        label="✅ All pure-ML models trained and ready!",
                        state="complete",
                        expanded=False,
                    )
                    get_artifacts.clear()
                    return True

                status.update(
                    label="⚠️ Automatic model setup failed.",
                    state="error",
                    expanded=True,
                )
                st.error(f"Training subprocess exited with code {rc}.")
                if tail_lines:
                    with st.expander("Setup logs", expanded=True):
                        st.code("\n".join(tail_lines))
                if st.button("🔄 Retry Setup", key="retry_setup_btn"):
                    st.rerun()
                return False
            except Exception as exc:
                status.update(
                    label="⚠️ Automatic model setup failed.",
                    state="error",
                    expanded=True,
                )
                st.error(f"Could not train ML artifacts automatically: {exc}")
                if tail_lines:
                    with st.expander("Setup logs", expanded=True):
                        st.code("\n".join(tail_lines))
                if st.button("🔄 Retry Setup", key="retry_setup_btn"):
                    st.rerun()
                return False


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "quote_input": "",
        "current_quote": "",
        "current_result": None,
        "history": [],
        "quiz_order": random.sample(range(len(QUIZ_BANK)), len(QUIZ_BANK)),
        "quiz_pos": 0,
        "quiz_answered": False,
        "quiz_user_guess": None,
        "quiz_ai_result": None,
        "quiz_scores": {
            "you": 0,
            "lr": 0,
            "xgb": 0,
            "rounds": 0,
            "streak": 0,
            "best_streak": 0,
            "schrute_bucks": 0,
        },
        "scene_input": PRESET_SCENES["Explain Like I'm Five (S5E09)"],
        "scene_results": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Prediction & Callback Helpers
# ---------------------------------------------------------------------------

def record_prediction(text: str, result: dict[str, Any]) -> None:
    """Store latest pure-ML prediction in session state and case-file history."""
    st.session_state["current_quote"] = text
    st.session_state["current_result"] = result
    if "error" in result:
        return

    summary = summarize_prediction(result)
    entry = {
        "quote": text.strip(),
        "consensus": summary["consensus_speaker"],
        "consensus_conf": round(summary["consensus_conf"] * 100, 1),
        "lr_prediction": result["lr_prediction"],
        "lr_conf": round(summary["lr_conf"] * 100, 1),
        "xgb_prediction": result["xgb_prediction"],
        "xgb_conf": round(summary["xgb_conf"] * 100, 1),
        "agree": summary["agree"],
        "vibe": result.get("vibe") or "Unknown",
        "result": result,
    }
    history: list[dict[str, Any]] = st.session_state["history"]
    if history and history[0]["quote"] == entry["quote"]:
        history[0] = entry
    else:
        history.insert(0, entry)
    st.session_state["history"] = history[:25]


def run_quote_callback(text: str, artifacts: Any) -> None:
    st.session_state["quote_input"] = text
    res = predict(text, artifacts)
    record_prediction(text, res)


def surprise_me_callback(artifacts: Any) -> None:
    current = st.session_state.get("quote_input", "").strip()
    candidates = [q["text"] for q in SAMPLE_QUOTES if q["text"] != current]
    chosen = random.choice(candidates or [q["text"] for q in SAMPLE_QUOTES])
    run_quote_callback(chosen, artifacts)


def clear_quote_callback() -> None:
    st.session_state["quote_input"] = ""
    st.session_state["current_quote"] = ""
    st.session_state["current_result"] = None


def load_history_callback(idx: int) -> None:
    history = st.session_state.get("history", [])
    if 0 <= idx < len(history):
        item = history[idx]
        st.session_state["quote_input"] = item["quote"]
        st.session_state["current_quote"] = item["quote"]
        st.session_state["current_result"] = item["result"]


def load_scene_callback(scene_text: str) -> None:
    st.session_state["scene_input"] = scene_text
    st.session_state["scene_results"] = None


def reset_quiz_callback() -> None:
    st.session_state["quiz_order"] = random.sample(range(len(QUIZ_BANK)), len(QUIZ_BANK))
    st.session_state["quiz_pos"] = 0
    st.session_state["quiz_answered"] = False
    st.session_state["quiz_user_guess"] = None
    st.session_state["quiz_ai_result"] = None
    st.session_state["quiz_scores"] = {
        "you": 0,
        "lr": 0,
        "xgb": 0,
        "rounds": 0,
        "streak": 0,
        "best_streak": 0,
        "schrute_bucks": 0,
    }


def next_quiz_callback() -> None:
    next_pos = st.session_state["quiz_pos"] + 1
    if next_pos >= len(st.session_state["quiz_order"]):
        st.session_state["quiz_order"] = random.sample(range(len(QUIZ_BANK)), len(QUIZ_BANK))
        next_pos = 0
    st.session_state["quiz_pos"] = next_pos
    st.session_state["quiz_answered"] = False
    st.session_state["quiz_user_guess"] = None
    st.session_state["quiz_ai_result"] = None


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------

def _apply_paper_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#161E27", family="Plus Jakarta Sans, sans-serif")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#161E27", family="Plus Jakarta Sans, sans-serif", size=12),
        height=height,
        margin=dict(l=16, r=24, t=48, b=24),
        hoverlabel=dict(bgcolor="#0F2A44", font_color="#F5F1E6"),
    )
    return fig


def build_comparison_bar(result: dict[str, Any], ordered_chars: list[str]) -> go.Figure:
    chars_rev = list(reversed(ordered_chars))
    xgb_vals  = [round((result.get("xgb_probs") or {}).get(c, 0.0) * 100, 1) for c in chars_rev]
    soft_vals = [round((result.get("soft_voting_probs") or result["lr_probs"]).get(c, 0.0) * 100, 1) for c in chars_rev]
    lr_vals   = [round((result.get("lr_probs") or {}).get(c, 0.0) * 100, 1) for c in chars_rev]
    knn_vals  = [round((result.get("knn_probs") or result["lr_probs"]).get(c, 0.0) * 100, 1) for c in chars_rev]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Stacked XGBoost", y=chars_rev, x=xgb_vals, orientation="h",
        marker=dict(color="#0F2A44"), text=[f"{v:.1f}%" for v in xgb_vals], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Soft Voting", y=chars_rev, x=soft_vals, orientation="h",
        marker=dict(color="#D97706"), text=[f"{v:.1f}%" for v in soft_vals], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Logistic Regression", y=chars_rev, x=lr_vals, orientation="h",
        marker=dict(color="#0F766E"), text=[f"{v:.1f}%" for v in lr_vals], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="KNN (Cosine)", y=chars_rev, x=knn_vals, orientation="h",
        marker=dict(color="#6D28D9"), text=[f"{v:.1f}%" for v in knn_vals], textposition="outside",
    ))
    max_val = max(xgb_vals + soft_vals + lr_vals + knn_vals + [10.0])
    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Probability (%)", range=[0, min(116, max_val * 1.24)], gridcolor="#DFD7C5"),
        yaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_paper_layout(fig, "Pure ML Probability Comparison Across Models", height=440)


def build_radar_chart(result: dict[str, Any], classes: list[str]) -> go.Figure:
    theta = classes + [classes[0]]
    xgb_p = result.get("xgb_probs") or {}
    soft_p = result.get("soft_voting_probs") or result["lr_probs"]
    lr_p = result.get("lr_probs") or {}

    xgb_r  = [round(xgb_p.get(c, 0.0) * 100, 1) for c in classes] + [round(xgb_p.get(classes[0], 0.0) * 100, 1)]
    soft_r = [round(soft_p.get(c, 0.0) * 100, 1) for c in classes] + [round(soft_p.get(classes[0], 0.0) * 100, 1)]
    lr_r   = [round(lr_p.get(c, 0.0) * 100, 1) for c in classes] + [round(lr_p.get(classes[0], 0.0) * 100, 1)]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=xgb_r, theta=theta, fill="toself", name="Stacked XGBoost",
        line=dict(color="#0F2A44", width=2.5), fillcolor="rgba(15, 42, 68, 0.16)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=soft_r, theta=theta, fill="toself", name="Soft Voting",
        line=dict(color="#D97706", width=2), fillcolor="rgba(217, 119, 6, 0.13)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=lr_r, theta=theta, fill="toself", name="Logistic Regression",
        line=dict(color="#0F766E", width=2), fillcolor="rgba(15, 118, 110, 0.10)",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(255,253,248,0.7)",
            radialaxis=dict(visible=True, gridcolor="#D6CEBC", ticksuffix="%"),
            angularaxis=dict(gridcolor="#D6CEBC"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    )
    return _apply_paper_layout(fig, "Character Probability Radar Footprint", height=420)


def build_single_model_bar(probs: dict[str, float], model_label: str) -> go.Figure:
    sorted_items = sorted(probs.items(), key=lambda kv: kv[1])
    chars = [c for c, _ in sorted_items]
    vals = [round(v * 100, 1) for _, v in sorted_items]
    colors = [get_profile(c)["color"] for c in chars]

    fig = go.Figure(go.Bar(
        y=chars, x=vals, orientation="h",
        marker=dict(color=colors),
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
    ))
    max_val = max(vals + [10.0])
    fig.update_layout(
        xaxis=dict(title="Probability (%)", range=[0, min(116, max_val * 1.2)], gridcolor="#DFD7C5"),
        yaxis=dict(title=""),
    )
    return _apply_paper_layout(fig, f"{model_label} — Speaker Confidence", height=370)


def build_contribution_chart(contribs: list[dict[str, float | str]], character: str) -> go.Figure:
    ordered = list(reversed(contribs[:12]))
    terms = [str(item["term"]) for item in ordered]
    vals = [float(item["contribution"]) for item in ordered]
    colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in vals]

    fig = go.Figure(go.Bar(
        y=terms, x=vals, orientation="h",
        marker=dict(color=colors),
        text=[f"{v:+.3f}" for v in vals], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Log-Odds Contribution: %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=1.5, line_color="#525E6B")
    fig.update_layout(
        xaxis=dict(title="Word Log-Odds Contribution (TF-IDF × LR Weight)", gridcolor="#DFD7C5"),
        yaxis=dict(title=""),
    )
    return _apply_paper_layout(fig, f"Top Word Signals for {character}", height=max(260, 40 * len(terms) + 95))


# ---------------------------------------------------------------------------
# HTML Card Renderers
# ---------------------------------------------------------------------------

def render_masthead(artifacts: Any) -> None:
    metrics = artifacts.metrics or {}
    ds_info = metrics.get("dataset", {})
    raw_lines = ds_info.get("total_raw_lines", 63968)
    models_info = metrics.get("models", {})
    xgb_long_acc = models_info.get("Stacked XGBoost (Early Stop)", {}).get("long_accuracy", 0.49)

    html_block = (
        '<div class="dm-masthead">'
        '<div class="dm-masthead-top">'
        '<div class="dm-brand-wrap">'
        '<div class="dm-logo-box">'
        '<div class="dm-logo-main">DUNDER<br>MIFFLIN</div>'
        '<div class="dm-logo-sub">PAPER CO. • SCRANTON</div>'
        '</div>'
        '<div>'
        '<h1 class="dm-title">Who Said It? — Confessional NLP Studio</h1>'
        '<p class="dm-subtitle">'
        '100% Pure Trained Machine Learning: LR, SVM, NB, KNN, Random Forest, Voting, Stacked XGBoost, SVD+K-Means & Cosine Recommender.'
        '</p>'
        '</div>'
        '</div>'
        '<div class="dm-rec-badge"><span class="dm-rec-dot"></span>REC • CAM 01 — PURE ML</div>'
        '</div>'
        '<div class="dm-pill-row">'
        f'<span class="dm-meta-pill">{len(artifacts.classes_)} Scranton Speakers</span>'
        f'<span class="dm-meta-pill">{raw_lines:,} Corpus Lines (2 Datasets)</span>'
        '<span class="dm-meta-pill">100% Pure ML Guessing (Zero Lookup)</span>'
        f'<span class="dm-meta-pill">{xgb_long_acc:.1%} Pure ML Quote Acc (≥6 words)</span>'
        '</div>'
        '</div>'
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_confessional_verdict(summary: dict[str, Any]) -> None:
    speaker = summary["consensus_speaker"]
    prof = get_profile(speaker)
    svg = get_character_svg(speaker, size=68)
    agree_n = summary["agree_count"]
    total_n = summary["total_base_models"]

    if agree_n >= max(3, total_n - 1):
        badge_style = "background:#DCFCE7;color:#166534;"
    elif agree_n >= 2:
        badge_style = "background:#DBEAFE;color:#1E40AF;"
    else:
        badge_style = "background:#FEF3C7;color:#92400E;"

    badge_text = (
        f"Pure ML Verdict (Stacked XGBoost) • {summary['consensus_conf']:.1%} Confidence "
        f"• {agree_n}/{total_n} Base Models Agree"
    )

    html_block = (
        '<div class="dm-confessional">'
        '<span class="dm-vf-corner dm-vf-tl"></span>'
        '<span class="dm-vf-corner dm-vf-tr"></span>'
        '<span class="dm-vf-corner dm-vf-bl"></span>'
        '<span class="dm-vf-corner dm-vf-br"></span>'
        '<div class="dm-confessional-inner">'
        f'{svg}'
        '<div style="flex:1;min-width:220px;">'
        f'<span class="dm-verdict-badge" style="{badge_style}">{html.escape(badge_text)}</span>'
        f'<div style="font-size:1.3rem;font-weight:800;color:{prof["color"]};">'
        f'{html.escape(prof["full_name"])} '
        f'<span style="font-size:0.9rem;font-weight:600;color:#525E6B;">— {html.escape(prof["role"])}</span>'
        '</div>'
        f'<div style="font-size:0.86rem;color:#3F4A54;margin-top:0.22rem;font-style:italic;">'
        f'“{html.escape(prof["tagline"])}”'
        '</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_model_card(kicker: str, character: str, conf: float, runner_up: tuple[str | None, float]) -> None:
    prof = get_profile(character)
    svg = get_character_svg(character, size=44)
    pct = max(0.0, min(100.0, conf * 100.0))
    ru_name, ru_prob = runner_up
    ru_text = f"Runner-up: {html.escape(str(ru_name))} ({ru_prob * 100:.1f}%)" if ru_name else ""
    st.markdown(
        f'<div class="dm-card" style="border-top:4px solid {prof["color"]};">'
        f'<div class="dm-card-kicker">{html.escape(kicker)}</div>'
        '<div class="dm-card-header">'
        f'{svg}'
        '<div>'
        f'<p class="dm-card-name">{html.escape(prof["full_name"])}</p>'
        f'<p class="dm-card-role">{html.escape(prof["role"])}</p>'
        '</div>'
        '</div>'
        '<div style="display:flex;justify-content:space-between;font-size:0.83rem;font-weight:700;">'
        f'<span>Confidence</span><span style="color:{prof["color"]};">{pct:.1f}%</span>'
        '</div>'
        '<div class="dm-progress-track">'
        f'<div class="dm-progress-fill" style="width:{pct:.1f}%;background:{prof["color"]};"></div>'
        '</div>'
        f'<div class="dm-card-foot">{ru_text}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_vote_tally_card(result: dict[str, Any], summary: dict[str, Any]) -> None:
    rows_html = []
    pairs = [
        ("Logistic Reg", result.get("lr_prediction"), summary["lr_conf"]),
        ("Calib. SVM", result.get("svc_prediction"), summary["svc_conf"]),
        ("Complement NB", result.get("cnb_prediction"), summary["cnb_conf"]),
        ("KNN (Cosine)", result.get("knn_prediction"), summary["knn_conf"]),
        ("Random Forest", result.get("rf_prediction"), summary["rf_conf"]),
    ]
    for label, pred, conf in pairs:
        if pred:
            prof = get_profile(pred)
            rows_html.append(
                '<div class="dm-vote-row">'
                f'<span style="color:#525E6B;">{label}</span>'
                f'<span style="font-weight:700;color:{prof["color"]};">{html.escape(pred)} ({conf*100:.0f}%)</span>'
                '</div>'
            )

    hard_pred = summary.get("hard_pred") or "—"
    st.markdown(
        '<div class="dm-card" style="border-top:4px solid #0F2A44;">'
        '<div class="dm-card-kicker">Base Learners & Hard Voting</div>'
        + "".join(rows_html)
        + f'<div class="dm-card-foot" style="margin-top:0.55rem;"><b>Hard Vote Winner:</b> {html.escape(str(hard_pred))}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_vibe_card(cluster_id: int | None, vibe_name: str | None) -> None:
    v_info = VIBE_PROFILES.get(
        cluster_id if cluster_id is not None else -1,
        {
            "name": vibe_name or "Unassigned Vibe",
            "icon": "🎭",
            "color": "#0F2A44",
            "soft_bg": "#E6EEF5",
            "description": "K-Means unsupervised cluster derived from 50-component SVD embeddings.",
        },
    )
    cluster_badge = f"Cluster #{cluster_id}" if cluster_id is not None else "No Cluster"
    st.markdown(
        f'<div class="dm-card" style="border-top:4px solid {v_info["color"]};">'
        '<div class="dm-card-kicker">Unsupervised Vibe (SVD + K-Means)</div>'
        '<div class="dm-card-header">'
        f'<div style="width:44px;height:44px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:{v_info["soft_bg"]};border:1px solid {v_info["color"]}40;font-size:1.3rem;flex-shrink:0;">{v_info["icon"]}</div>'
        '<div>'
        f'<p class="dm-card-name">{html.escape(vibe_name or v_info["name"])}</p>'
        f'<p class="dm-card-role">{html.escape(cluster_badge)} • k=5</p>'
        '</div>'
        '</div>'
        f'<div style="font-size:0.83rem;line-height:1.42;color:#3F4A54;">{html.escape(v_info["description"])}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar — Manila Filing Cabinet
# ---------------------------------------------------------------------------

def render_sidebar(artifacts: Any) -> None:
    with st.sidebar:
        st.markdown("### 🗂️ Scranton Filing Cabinet")
        history: list[dict[str, Any]] = st.session_state["history"]
        total = len(history)
        if total > 0:
            agree_rate = sum(1 for h in history if h["agree"]) / total * 100.0
            counts: dict[str, int] = {}
            for h in history:
                counts[h["consensus"]] = counts.get(h["consensus"], 0) + 1
            top_char = max(counts.items(), key=lambda kv: kv[1])[0]
        else:
            agree_rate = 0.0
            top_char = "—"

        sbucks = st.session_state["quiz_scores"].get("schrute_bucks", 0)
        unlocked = [d for d in DUNDIE_AWARDS if sbucks >= d["threshold"]]

        st.markdown(
            '<div class="dm-stat-grid">'
            '<div class="dm-stat-box">'
            '<div class="dm-stat-label">Quotes Logged</div>'
            f'<div class="dm-stat-val">{total}</div>'
            '</div>'
            '<div class="dm-stat-box">'
            '<div class="dm-stat-label">Schrute Bucks</div>'
            f'<div class="dm-stat-val">{sbucks} SB</div>'
            '</div>'
            '<div class="dm-stat-box">'
            '<div class="dm-stat-label">LR/XGB Agree</div>'
            f'<div class="dm-stat-val">{agree_rate:.0f}%</div>'
            '</div>'
            '<div class="dm-stat-box">'
            '<div class="dm-stat-label">Top Speaker</div>'
            f'<div class="dm-stat-val" style="font-size:0.96rem;">{html.escape(top_char)}</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        if unlocked:
            st.markdown("#### 🏆 Unlocked Dundies")
            pills = "".join(
                f'<span class="dm-dundie-pill">{d["icon"]} {html.escape(d["title"])}</span>'
                for d in unlocked
            )
            st.markdown(pills, unsafe_allow_html=True)

        st.markdown("#### 🕒 Recent Case History")
        if not history:
            st.caption("Click any sticky note or analyze a quote to file it here.")
        else:
            for idx, item in enumerate(history[:8]):
                snippet = item["quote"]
                if len(snippet) > 38:
                    snippet = snippet[:35] + "..."
                prof = get_profile(item["consensus"])
                st.button(
                    f"{prof['emoji']} {item['consensus']} — “{snippet}”",
                    key=f"hist_btn_{idx}",
                    on_click=load_history_callback,
                    args=(idx,),
                    width="stretch",
                )

            buf = io.StringIO()
            writer = csv.DictWriter(
                buf,
                fieldnames=[
                    "quote", "consensus", "consensus_conf",
                    "lr_prediction", "lr_conf",
                    "xgb_prediction", "xgb_conf", "vibe",
                ],
            )
            writer.writeheader()
            for h in history:
                writer.writerow({k: h[k] for k in writer.fieldnames})

            col_dl, col_clr = st.columns(2)
            with col_dl:
                st.download_button(
                    "⬇️ CSV",
                    data=buf.getvalue(),
                    file_name="scranton_case_file.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with col_clr:
                if st.button("🗑️ Clear", key="clear_history_btn", width="stretch"):
                    st.session_state["history"] = []
                    st.rerun()

        st.divider()
        with st.expander("⚙️ Course-Aligned ML Specs", expanded=False):
            n_feats = artifacts.tfidf.transform(["test"]).shape[1]
            best_iter = (artifacts.metrics or {}).get("xgb_best_iteration", "Early-Stop")
            rf_oob = (artifacts.metrics or {}).get("rf_oob_accuracy", 0.0)
            st.markdown(
                f"- **Cast ({len(artifacts.classes_)})**: {', '.join(artifacts.classes_)}\n"
                f"- **TF-IDF**: {n_feats:,} features (Word 1–3 + CharWB 3–5)\n"
                "- **Base Learners**: Logistic Reg, Calibrated SVM, Complement NB, KNN (Cosine), Random Forest (SVD-50)\n"
                f"- **Random Forest OOB Acc**: `{rf_oob:.1%}`\n"
                f"- **Meta-Learner**: 3-Fold CV Stacked XGBoost (`{best_iter}` trees w/ early stopping)\n"
                f"- **Clustering**: SVD-50 + K-Means (`k={getattr(artifacts.km, 'n_clusters', 5)}`)\n"
                "- **Recommender**: Content-Based Cosine Similarity (informational only)"
            )


# ---------------------------------------------------------------------------
# Tab 1: Confessional Quote Analyzer
# ---------------------------------------------------------------------------

def render_analyzer_tab(artifacts: Any) -> None:
    st.markdown('<div class="dm-bulletin-banner">📌 Scranton Bulletin Board — Sticky-Note Quick Try</div>', unsafe_allow_html=True)

    for row_start in range(0, len(SAMPLE_QUOTES), 4):
        cols = st.columns(4)
        for col, sample in zip(cols, SAMPLE_QUOTES[row_start:row_start + 4]):
            with col:
                st.button(
                    f"🗒️ {sample['label']}",
                    key=f"sample_chip_{sample['label']}",
                    help=sample["hint"],
                    on_click=run_quote_callback,
                    args=(sample["text"], artifacts),
                    width="stretch",
                )

    st.markdown("#### 📹 Enter Dialogue (100% Pure ML Guessing)")
    user_text = st.text_area(
        "Type any quote from The Office or invent your own:",
        key="quote_input",
        height=105,
        placeholder="Example: Mose and I are harvesting beets before the emergency drill!",
        label_visibility="collapsed",
    )

    raw_stripped = user_text.strip()
    word_count = len(raw_stripped.split()) if raw_stripped else 0
    st.caption(f"Live input: **{word_count}** words · **{len(raw_stripped)}** characters")

    c_pred, c_rand, c_clr = st.columns([2.2, 1.2, 1.0])
    with c_pred:
        predict_clicked = st.button("✨ Predict Speaker", type="primary", width="stretch")
    with c_rand:
        st.button(
            "🎲 Surprise Me",
            on_click=surprise_me_callback,
            args=(artifacts,),
            width="stretch",
        )
    with c_clr:
        st.button("🧹 Clear", on_click=clear_quote_callback, width="stretch")

    if predict_clicked:
        if not raw_stripped:
            st.warning("⚠️ Please type a quote or click a sticky note above.")
        else:
            with st.spinner("🤖 Running LR, SVM, NB, KNN, RF & Stacked XGBoost..."):
                res = predict(raw_stripped, artifacts)
            record_prediction(raw_stripped, res)

    result = st.session_state.get("current_result")
    if not result:
        st.info("👆 Type your own quote or click any **Sticky Note** above to see all 7 Pure ML models vote and explain their prediction.")
        return

    if "error" in result:
        st.warning(f"⚠️ {result['error']} Enter at least one word or phrase.")
        return

    summary = summarize_prediction(result)
    render_confessional_verdict(summary)

    c_xgb, c_soft, c_votes, c_vibe = st.columns(4)
    with c_xgb:
        render_model_card(
            "Stacked XGBoost (Meta)",
            result["xgb_prediction"],
            summary["xgb_conf"],
            summary["xgb_runner_up"],
        )
    with c_soft:
        render_model_card(
            "Soft Voting Ensemble",
            summary["soft_pred"] or result["lr_prediction"],
            summary["soft_conf"],
            summary["soft_runner_up"],
        )
    with c_votes:
        render_vote_tally_card(result, summary)
    with c_vibe:
        render_vibe_card(result.get("cluster_id"), result.get("vibe"))

    st.markdown("---")
    st.markdown("#### 📊 Interactive Probability Studio")
    view_mode = st.radio(
        "Visualization view:",
        options=["Compare Models", "Radar Profile", "Single Model"],
        index=0,
        horizontal=True,
        key="prob_view_mode",
    )

    if view_mode == "Compare Models":
        fig = build_comparison_bar(result, summary["ordered_chars"])
        st.plotly_chart(fig, width="stretch")
    elif view_mode == "Radar Profile":
        fig = build_radar_chart(result, artifacts.classes_)
        st.plotly_chart(fig, width="stretch")
    else:
        chosen_model = st.radio(
            "Choose model:",
            options=[
                "Stacked XGBoost",
                "Soft Voting Ensemble",
                "Logistic Regression",
                "Calibrated SVM",
                "Complement Naive Bayes",
                "KNN (Cosine)",
                "Random Forest (SVD-50)",
            ],
            horizontal=True,
            key="single_model_radio",
        )
        prob_map = {
            "Stacked XGBoost": result["xgb_probs"],
            "Soft Voting Ensemble": result.get("soft_voting_probs") or result["lr_probs"],
            "Logistic Regression": result["lr_probs"],
            "Calibrated SVM": result.get("svc_probs") or result["lr_probs"],
            "Complement Naive Bayes": result.get("cnb_probs") or result["lr_probs"],
            "KNN (Cosine)": result.get("knn_probs") or result["lr_probs"],
            "Random Forest (SVD-50)": result.get("rf_probs") or result["lr_probs"],
        }
        fig = build_single_model_bar(prob_map[chosen_model], chosen_model)
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.markdown("#### 🔎 Why Did the AI Guess This? (Word-Level Explainability)")
    st.caption(
        "Inspect how each word, bigram, or trigram pushes Logistic Regression toward (+) or away from (−) any character."
    )

    default_inspect = summary["consensus_speaker"] or result["lr_prediction"]
    default_idx = artifacts.classes_.index(default_inspect) if default_inspect in artifacts.classes_ else 0
    selected_char = st.radio(
        "Inspect word signals for:",
        options=artifacts.classes_,
        index=default_idx,
        horizontal=True,
        key="explain_char_pill",
    )

    contribs = compute_token_contributions(result["clean_text"], selected_char, artifacts)
    if not contribs:
        st.info("No matched word n-grams in the 60,000-term word vocabulary; character n-grams and priors drove this estimate.")
    else:
        pill_html = ['<div class="dm-token-wrap">']
        for item in contribs[:18]:
            val = float(item["contribution"])
            cls_tok = "dm-token-pos" if val > 0.0005 else ("dm-token-neg" if val < -0.0005 else "dm-token-neutral")
            pill_html.append(
                f'<span class="dm-token {cls_tok}">'
                f'<b>{html.escape(str(item["term"]))}</b>'
                f'<span>{val:+.3f}</span>'
                '</span>'
            )
        pill_html.append("</div>")
        st.markdown("".join(pill_html), unsafe_allow_html=True)

        fig_contrib = build_contribution_chart(contribs, selected_char)
        st.plotly_chart(fig_contrib, width="stretch")

    if summary["similar_quotes"]:
        st.markdown("---")
        st.markdown("#### 🎬 Content-Based Quote Recommender (Cosine Similarity)")
        st.caption(
            "From **Recommender Systems** slides: recommends the top-3 most similar quotes from The Office using `cos(θ)` on TF-IDF vectors. "
            "Strictly informational — **not** used in classification."
        )
        for rec in summary["similar_quotes"]:
            ep_str = f"S{rec['season']}E{rec['episode']:02d}" if rec["season"] else "Archive"
            title_str = f" — {rec['title']}" if rec.get("title") else ""
            st.markdown(
                '<div class="dm-rec-card">'
                f'<div style="font-size:0.78rem;font-family:\'IBM Plex Mono\',monospace;color:#0F766E;font-weight:700;">'
                f'cos(θ) = {rec["similarity"]:.3f} • {html.escape(rec["speaker"])} ({html.escape(ep_str + title_str)})</div>'
                f'<div style="font-size:0.94rem;margin-top:0.2rem;">“{html.escape(rec["line_text"])}”</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with st.expander("🧪 Dialogue Cleaning Trace"):
        st.markdown(f"- **Raw input:** `{st.session_state.get('current_quote', '')}`")
        st.markdown(f"- **Cleaned dialogue (stage directions removed, contractions & tone kept):** `{result['clean_text']}`")
        st.markdown(f"- **Matched word n-grams:** {len(contribs)}")


# ---------------------------------------------------------------------------
# Tab 2: The Dundies — Guess Who? Showdown
# ---------------------------------------------------------------------------

def render_quiz_tab(artifacts: Any) -> None:
    scores = st.session_state["quiz_scores"]
    rounds = scores["rounds"]
    sbucks = scores.get("schrute_bucks", 0)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        acc = f"{(scores['you'] / rounds * 100):.0f}% accuracy" if rounds else "0 rounds"
        st.metric("🧑 Your Score", f"{scores['you']} / {rounds}", acc)
    with m2:
        xgb_acc = f"{(scores['xgb'] / rounds * 100):.0f}% accuracy" if rounds else "—"
        st.metric("🚀 Stacked XGBoost", f"{scores['xgb']} / {rounds}", xgb_acc)
    with m3:
        lr_acc = f"{(scores['lr'] / rounds * 100):.0f}% accuracy" if rounds else "—"
        st.metric("🗳️ Soft Voting", f"{scores['lr']} / {rounds}", lr_acc)
    with m4:
        st.metric("🔥 Win Streak", f"{scores['streak']}", f"Best: {scores['best_streak']}")
    with m5:
        st.metric("💵 Schrute Bucks", f"{sbucks} SB", "Earn +100 per win")

    next_award = next((d for d in DUNDIE_AWARDS if sbucks < d["threshold"]), None)
    if next_award:
        st.progress(min(1.0, sbucks / next_award["threshold"]), text=f"Next Dundie: {next_award['icon']} {next_award['title']} ({sbucks}/{next_award['threshold']} SB)")
    else:
        st.success("🏆 You unlocked every Dundie Award — World's Best Boss!")

    q_idx = st.session_state["quiz_order"][st.session_state["quiz_pos"]]
    item = QUIZ_BANK[q_idx]

    st.markdown(
        '<div class="dm-memo">'
        f'<div class="dm-card-kicker">Inter-Office Memo • Mystery Quote Round #{rounds + (0 if st.session_state["quiz_answered"] else 1)}</div>'
        f'<p class="dm-memo-quote">“{html.escape(item["quote"])}”</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    show_hint = st.toggle("💡 Show episode hint", key="quiz_hint_toggle")
    if show_hint:
        st.caption(f"Hint: **{item['context']}**")

    if not st.session_state["quiz_answered"]:
        st.markdown("##### Who said it?")
        guess_cols = st.columns(4)
        for i, char in enumerate(artifacts.classes_):
            prof = get_profile(char)
            with guess_cols[i % 4]:
                if st.button(
                    f"{prof['emoji']} {prof['full_name']}",
                    key=f"quiz_guess_{char}",
                    width="stretch",
                ):
                    ai_res = predict(item["quote"], artifacts)
                    soft_pick = ai_res.get("soft_voting_prediction")
                    xgb_pick = ai_res.get("xgb_prediction")
                    true_speaker = item["speaker"]

                    scores["rounds"] += 1
                    if char == true_speaker:
                        scores["you"] += 1
                        scores["streak"] += 1
                        scores["best_streak"] = max(scores["best_streak"], scores["streak"])
                        bonus = 50 if scores["streak"] >= 3 else 0
                        scores["schrute_bucks"] = scores.get("schrute_bucks", 0) + 100 + bonus
                        st.toast(f"Spot on! +{100 + bonus} Schrute Bucks!", icon="🏆")
                        if scores["streak"] >= 3 and scores["streak"] % 3 == 0:
                            st.balloons()
                    else:
                        scores["streak"] = 0
                        st.toast(f"Close! It was {get_profile(true_speaker)['full_name']}.", icon="📄")

                    if soft_pick == true_speaker:
                        scores["lr"] += 1
                    if xgb_pick == true_speaker:
                        scores["xgb"] += 1

                    st.session_state["quiz_answered"] = True
                    st.session_state["quiz_user_guess"] = char
                    st.session_state["quiz_ai_result"] = ai_res
                    st.rerun()
    else:
        true_speaker = item["speaker"]
        true_prof = get_profile(true_speaker)
        user_guess = st.session_state["quiz_user_guess"]
        ai_res = st.session_state["quiz_ai_result"] or {}
        soft_pick = ai_res.get("soft_voting_prediction")
        xgb_pick = ai_res.get("xgb_prediction")

        if user_guess == true_speaker:
            st.success(f"🎉 Correct! **{true_prof['full_name']}** said this ({item['context']}).")
        else:
            st.error(
                f"📄 You guessed **{get_profile(user_guess)['full_name']}**, "
                f"but it was **{true_prof['full_name']}** ({item['context']})."
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("True Speaker", true_prof["full_name"], true_prof["role"])
        with c2:
            xgb_conf = (ai_res.get("xgb_probs") or {}).get(xgb_pick, 0.0) * 100
            xgb_status = "✅ Right" if xgb_pick == true_speaker else "❌ Missed"
            st.metric("Stacked XGBoost", str(xgb_pick), f"{xgb_conf:.1f}% • {xgb_status}")
        with c3:
            soft_conf = (ai_res.get("soft_voting_probs") or {}).get(soft_pick, 0.0) * 100
            soft_status = "✅ Right" if soft_pick == true_speaker else "❌ Missed"
            st.metric("Soft Voting", str(soft_pick), f"{soft_conf:.1f}% • {soft_status}")

        col_next, col_reset, _ = st.columns([1.4, 1.2, 2.4])
        with col_next:
            st.button("Next Quote →", type="primary", on_click=next_quiz_callback, width="stretch")
        with col_reset:
            st.button("🔄 Reset Game", on_click=reset_quiz_callback, width="stretch")


# ---------------------------------------------------------------------------
# Tab 3: Inter-Office Fax — Pure ML Script Analyzer
# ---------------------------------------------------------------------------

def render_script_tab(artifacts: Any) -> None:
    st.markdown(
        '<div class="dm-fax-header">'
        '<b>FACSIMILE TRANSMISSION</b> // TO: REGIONAL MANAGER // FROM: SCRANTON PURE-ML DESK // RE: LINE-BY-LINE PREDICTION'
        '</div>',
        unsafe_allow_html=True,
    )

    preset_cols = st.columns(len(PRESET_SCENES))
    for col, (name, scene_text) in zip(preset_cols, PRESET_SCENES.items()):
        with col:
            st.button(
                f"🎞️ {name}",
                key=f"preset_scene_{name}",
                on_click=load_scene_callback,
                args=(scene_text,),
                width="stretch",
            )

    scene_text = st.text_area(
        "Script lines (one dialogue line per row — classified independently by pure ML):",
        key="scene_input",
        height=170,
        placeholder="Paste multiple lines of dialogue, one per line...",
    )

    c_mode, c_btn = st.columns([2.4, 1.0])
    with c_mode:
        model_mode = st.radio(
            "Pure ML model:",
            options=["Stacked XGBoost", "Soft Voting Ensemble", "Logistic Regression", "KNN (Cosine)"],
            index=0,
            horizontal=True,
            key="script_model_mode",
        )
    with c_btn:
        st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
        analyze_scene = st.button("📠 Analyze Fax Script", type="primary", width="stretch")

    if analyze_scene:
        lines = [ln.strip() for ln in scene_text.splitlines() if ln.strip()]
        if not lines:
            st.warning("⚠️ Enter at least one line of dialogue.")
        else:
            mode_map = {
                "Stacked XGBoost": "xgb",
                "Soft Voting Ensemble": "soft_voting",
                "Logistic Regression": "lr",
                "KNN (Cosine)": "knn",
            }
            script_out = predict_script(lines, artifacts, mode=mode_map[model_mode])
            st.session_state["scene_results"] = script_out["lines"]

    rows = st.session_state.get("scene_results")
    if not rows:
        return

    st.markdown("---")
    col_script, col_chart = st.columns([1.38, 1.0])

    with col_script:
        st.markdown("##### 📜 Predicted Script Transcript (100% Pure ML)")
        for r in rows:
            if r["error"] or not r["speaker"]:
                st.markdown(
                    '<div class="dm-script-row">'
                    '<div style="width:36px;height:36px;border-radius:50%;background:#CBD5E1;display:flex;align-items:center;justify-content:center;font-weight:800;">?</div>'
                    '<div>'
                    f'<div class="dm-script-meta"><span class="dm-badge-soft" style="background:#F3F4F6;color:#4B5563;">Line {r["line_no"]} • Skipped</span></div>'
                    f'<div style="font-size:0.93rem;color:#525E6B;">{html.escape(r["text"])}</div>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                prof = get_profile(r["speaker"])
                svg = get_character_svg(r["speaker"], size=38)
                st.markdown(
                    f'<div class="dm-script-row" style="border-left:4px solid {prof["color"]};">'
                    f'{svg}'
                    '<div style="flex:1;">'
                    '<div class="dm-script-meta">'
                    f'<span style="font-weight:800;color:{prof["color"]};">{html.escape(prof["full_name"])}</span>'
                    f'<span class="dm-badge-soft" style="background:{prof["soft_bg"]};color:{prof["color"]};">{r["confidence"]*100:.1f}%</span>'
                    f'<span class="dm-badge-soft" style="background:#EFECE4;color:#4B5563;">{html.escape(r["vibe"])}</span>'
                    '</div>'
                    f'<div style="font-size:0.95rem;line-height:1.4;">{html.escape(r["text"])}</div>'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )

    with col_chart:
        st.markdown("##### 📊 Scene Speaker Share")
        counts: dict[str, int] = {}
        for r in rows:
            if r["speaker"]:
                counts[r["speaker"]] = counts.get(r["speaker"], 0) + 1
        if counts:
            sorted_counts = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            spk_names = [k for k, _ in sorted_counts]
            spk_vals = [v for _, v in sorted_counts]
            spk_colors = [get_profile(k)["color"] for k in spk_names]
            fig_pie = go.Figure(go.Pie(
                labels=spk_names,
                values=spk_vals,
                hole=0.48,
                marker=dict(colors=spk_colors, line=dict(color="#F5F1E6", width=2)),
                textinfo="label+value",
                hovertemplate="<b>%{label}</b><br>Lines: %{value} (%{percent})<extra></extra>",
            ))
            _apply_paper_layout(fig_pie, "Lines per Predicted Speaker", height=350)
            st.plotly_chart(fig_pie, width="stretch")
        else:
            st.info("No classifiable lines in this script.")


# ---------------------------------------------------------------------------
# Tab 4: Character DNA & Course ML Lab
# ---------------------------------------------------------------------------

def render_dna_tab(artifacts: Any) -> None:
    metrics = artifacts.metrics or {}
    if metrics:
        st.markdown("#### 📈 Pure ML Benchmark Scorecard (Held-Out Test Split)")
        base = metrics.get("baseline", {})
        models_m = metrics.get("models", {})
        xgb_m = models_m.get("Stacked XGBoost (Early Stop)", {})
        soft_m = models_m.get("Soft Voting Ensemble", {})

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            old_acc = base.get("xgb_acc", 0.3511)
            new_acc = xgb_m.get("accuracy", 0.0)
            st.metric("Stacked XGBoost Acc", f"{new_acc:.1%}", f"+{(new_acc - old_acc)*100:.1f} pts vs old XGB")
        with k2:
            old_f1 = base.get("xgb_f1", 0.2106)
            new_f1 = xgb_m.get("f1_macro", 0.0)
            st.metric(f"Macro F1 ({len(artifacts.classes_)} Speakers)", f"{new_f1:.3f}", f"+{new_f1 - old_f1:.3f} vs old XGB")
        with k3:
            new_auc = xgb_m.get("roc_auc", 0.0)
            st.metric("Macro ROC-AUC", f"{new_auc:.3f}", f"Soft Vote: {soft_m.get('roc_auc', 0.0):.3f}")
        with k4:
            long_acc = xgb_m.get("long_accuracy", 0.0)
            st.metric("Quotes ≥ 6 Words Acc", f"{long_acc:.1%}", f"OOB RF: {metrics.get('rf_oob_accuracy', 0.0):.1%}")

        if models_m:
            table_rows = []
            for m_name, vals in models_m.items():
                table_rows.append({
                    "Model": m_name,
                    "Accuracy": f"{vals['accuracy']:.1%}",
                    "Macro F1": f"{vals['f1_macro']:.4f}",
                    "ROC-AUC": f"{vals['roc_auc']:.4f}" if vals.get("roc_auc") is not None else "N/A (Hard Vote)",
                    "Acc (≥6 words)": f"{vals['long_accuracy']:.1%}",
                    "F1 (≥6 words)": f"{vals['long_f1_macro']:.4f}",
                })
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        per_char_f1 = metrics.get("per_character_f1", {})
        if per_char_f1:
            sorted_f1 = sorted(per_char_f1.items(), key=lambda kv: kv[1])
            fig_f1 = go.Figure(go.Bar(
                y=[k for k, _ in sorted_f1],
                x=[round(v * 100, 1) for _, v in sorted_f1],
                orientation="h",
                marker=dict(color=[get_profile(k)["color"] for k, _ in sorted_f1]),
                text=[f"{v*100:.1f}%" for _, v in sorted_f1],
                textposition="outside",
            ))
            fig_f1.update_layout(xaxis=dict(title="Held-Out F1 Score (%)", range=[0, 75], gridcolor="#DFD7C5"))
            _apply_paper_layout(fig_f1, "Per-Character F1 Score (Stacked XGBoost)", height=max(310, 34 * len(per_char_f1) + 70))
            st.plotly_chart(fig_f1, width="stretch")

        st.markdown("---")

    with st.expander("🎓 Course Lecture Slide Alignment Matrix (100% Syllabus Coverage)", expanded=False):
        st.dataframe(pd.DataFrame(COURSE_CONCEPTS), hide_index=True, width="stretch")

    st.markdown("#### 🧬 Character Vocabulary Explorer")
    st.caption("Inspect the exact words, bigrams, and trigrams learned by Logistic Regression.")

    selected_char = st.radio(
        "Choose a character:",
        options=artifacts.classes_,
        index=0,
        horizontal=True,
        key="dna_char_pill",
    )

    top_k = st.slider("Number of signature terms to display:", min_value=5, max_value=20, value=12, key="dna_topk")

    prof = get_profile(selected_char)
    svg = get_character_svg(selected_char, size=58)
    st.markdown(
        '<div class="dm-confessional" style="padding:0.95rem 1.2rem;">'
        '<div class="dm-confessional-inner">'
        f'{svg}'
        '<div>'
        f'<div style="font-size:1.12rem;font-weight:800;color:{prof["color"]};">{html.escape(prof["full_name"])}</div>'
        f'<div style="font-size:0.86rem;color:#525E6B;">{html.escape(prof["role"])} — {html.escape(prof["tagline"])}</div>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    pos_terms, neg_terms = get_character_top_terms(selected_char, artifacts, top_k=top_k)

    c_pos, c_neg = st.columns(2)
    with c_pos:
        pos_rev = list(reversed(pos_terms))
        fig_pos = go.Figure(go.Bar(
            y=[t["term"] for t in pos_rev],
            x=[t["weight"] for t in pos_rev],
            orientation="h",
            marker=dict(color=prof["color"]),
            text=[f"+{t['weight']:.2f}" for t in pos_rev],
            textposition="outside",
        ))
        max_pos = max([float(t["weight"]) for t in pos_rev] + [1.0])
        fig_pos.update_layout(xaxis=dict(title="LR Weight", range=[0, max_pos * 1.22], gridcolor="#DFD7C5"))
        _apply_paper_layout(fig_pos, f"Signature Phrases — {selected_char}", height=max(320, 28 * top_k + 90))
        st.plotly_chart(fig_pos, width="stretch")

    with c_neg:
        neg_rev = list(reversed(neg_terms))
        fig_neg = go.Figure(go.Bar(
            y=[t["term"] for t in neg_rev],
            x=[t["weight"] for t in neg_rev],
            orientation="h",
            marker=dict(color="#64748B"),
            text=[f"{t['weight']:.2f}" for t in neg_rev],
            textposition="outside",
        ))
        min_neg = min([float(t["weight"]) for t in neg_rev] + [-1.0])
        fig_neg.update_layout(xaxis=dict(title="LR Weight", range=[min_neg * 1.25, 0.2], gridcolor="#DFD7C5"))
        _apply_paper_layout(fig_neg, f"Anti-Signature Phrases — {selected_char}", height=max(320, 28 * top_k + 90))
        st.plotly_chart(fig_neg, width="stretch")

    st.markdown("---")
    st.markdown("#### ⚖️ Head-to-Head Vocabulary Tug-of-War")
    h_col1, h_col2 = st.columns(2)
    with h_col1:
        char_a = st.selectbox("Character A:", artifacts.classes_, index=0, key="h2h_char_a")
    with h_col2:
        default_b = 2 if len(artifacts.classes_) > 2 else (1 if len(artifacts.classes_) > 1 else 0)
        char_b = st.selectbox("Character B:", artifacts.classes_, index=default_b, key="h2h_char_b")

    if char_a == char_b:
        st.info("Pick two different characters above to compare their strongest discriminating vocabulary.")
    else:
        diff_rows = get_head_to_head_terms(char_a, char_b, artifacts, top_k=8)
        prof_a = get_profile(char_a)
        prof_b = get_profile(char_b)
        colors = [prof_a["color"] if float(r["diff"]) >= 0 else prof_b["color"] for r in diff_rows]
        fig_h2h = go.Figure(go.Bar(
            y=[str(r["term"]) for r in diff_rows],
            x=[float(r["diff"]) for r in diff_rows],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{float(r['diff']):+.2f}" for r in diff_rows],
            textposition="outside",
        ))
        fig_h2h.add_vline(x=0, line_width=1.5, line_color="#161E27")
        fig_h2h.update_layout(xaxis=dict(title=f"← Favors {char_b}   |   Favors {char_a} →", gridcolor="#DFD7C5"))
        _apply_paper_layout(fig_h2h, f"Vocabulary Tug-of-War: {char_a} vs {char_b}", height=460)
        st.plotly_chart(fig_h2h, width="stretch")

    st.markdown("---")
    st.markdown("#### 📊 Evaluation & Course Diagnostics Gallery")
    available_plots = [p for p in DIAGNOSTIC_PLOTS if os.path.exists(os.path.join(BASE_DIR, p["file"]))]
    if not available_plots:
        st.info("Diagnostic PNGs are generated when running `python3 backend.py`.")
    else:
        plot_titles = [p["title"] for p in available_plots]
        chosen_plot_title = st.selectbox("Select diagnostic plot:", plot_titles, key="diag_plot_select")
        chosen_plot = next(p for p in available_plots if p["title"] == chosen_plot_title)
        st.caption(f"**Slide Deck: {chosen_plot['category']}** — {chosen_plot['description']}")
        st.image(os.path.join(BASE_DIR, chosen_plot["file"]), width="stretch")


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    init_session_state()
    if not ensure_artifacts():
        st.stop()
    artifacts = get_artifacts()

    if artifacts is None:
        st.error("⚠️ Model artifacts not found! Please run `python3 backend.py` in the terminal first.")
        st.stop()

    render_masthead(artifacts)
    render_sidebar(artifacts)

    tab_analyze, tab_quiz, tab_script, tab_dna = st.tabs([
        "📹 Confessional Analyzer",
        "🏆 The Dundies Quiz",
        "📠 Inter-Office Fax",
        "🧬 Character DNA & Course Lab",
    ])

    with tab_analyze:
        render_analyzer_tab(artifacts)
    with tab_quiz:
        render_quiz_tab(artifacts)
    with tab_script:
        render_script_tab(artifacts)
    with tab_dna:
        render_dna_tab(artifacts)


if __name__ == "__main__":
    main()
