import html
from pathlib import Path

import streamlit as st

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

# ---------- Page setup (must be the first Streamlit call) ----------
st.set_page_config(
    page_title="ZenVora",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_css(file_name: str):
    css_path = Path(__file__).parent / file_name
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"{file_name} not found, so the app is using the default design.")


load_css("style.css")

# ---------- Constants ----------
STEPS = [
    ("01", "Search Agent", "Gathers recent web information"),
    ("02", "Reader Agent", "Scrapes & extracts deep content"),
    ("03", "Writer Chain", "Drafts the full research report"),
    ("04", "Critic Chain", "Reviews & scores the report"),
]
STATE_LABELS = {"waiting": "Waiting", "running": "Running", "done": "Done", "failed": "Failed"}
EXAMPLES = ["LLM agents 2026", "CRISPR gene editing", "Fusion energy progress"]

# ---------- Session state ----------
st.session_state.setdefault("topic", "")
st.session_state.setdefault("steps", ["waiting"] * 4)
st.session_state.setdefault("result", None)
st.session_state.setdefault("error", None)


# ---------- Helpers ----------
def set_topic(text: str):
    st.session_state.topic = text


def to_text(value) -> str:
    """Chains may return a string or a message object; normalise to text."""
    if isinstance(value, str):
        return value
    return getattr(value, "content", None) or getattr(value, "text", None) or str(value)


def render_pipeline(states: list) -> str:
    cards = []
    for (num, name, desc), state in zip(STEPS, states):
        cards.append(
            f'<div class="step {state}">'
            f'<div class="step-top"><span class="num">{num}</span>'
            f'<span class="name">{name}</span>'
            f'<span class="state">{STATE_LABELS[state]}</span></div>'
            f'<div class="desc">{desc}</div></div>'
        )
    return "".join(cards)


def run_pipeline(topic: str, on_step) -> dict:
    """Same four steps as pipeline.py; on_step(i, state) updates the UI."""
    out = {}

    on_step(0, "running")
    search_agent = build_search_agent()
    search_result = search_agent.invoke(
        {"messages": [("user", f"find recent, reliable and detailed information about {topic}")]}
    )
    out["search_results"] = search_result["messages"][-1].text
    on_step(0, "done")

    on_step(1, "running")
    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"based on the following search result about {topic}, "
                    f"pick the most relevant url and scrape it for deeper content \n\n"
                    f"search results: \n{out['search_results'][:800]}",
                )
            ]
        }
    )
    out["scraped_content"] = reader_result["messages"][-1].text
    on_step(1, "done")

    on_step(2, "running")
    research_combined = (
        f"SEARCH RESULTS :\n{out['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT : \n{out['scraped_content']}"
    )
    out["report"] = writer_chain.invoke({"topic": topic, "research": research_combined})
    on_step(2, "done")

    on_step(3, "running")
    out["feedback"] = critic_chain.invoke({"report": out["report"]})
    on_step(3, "done")

    return out


# ---------- Hero ----------
st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">Multi-Agent AI System</div>'
    '<div class="title">Zen<span>Vora</span></div>'
    '<p class="lede">Four specialized AI agents collaborate — searching, scraping, '
    "writing, and critiquing — to deliver a polished research report on any topic.</p>"
    "</div>"
    '<div class="rule"></div>',
    unsafe_allow_html=True,
)

# ---------- Two columns: input (left), pipeline (right) ----------
left, right = st.columns([1.15, 1], gap="large")

with left:
    st.text_input(
        "Research topic",
        key="topic",
        placeholder="e.g. Quantum computing breakthroughs in 2026",
    )
    run = st.button("⚡ Run Research Pipeline", type="primary", use_container_width=True)
    st.markdown('<div class="try-label">Try →</div>', unsafe_allow_html=True)
    for example in EXAMPLES:
        st.button(example, key=f"ex_{example}", on_click=set_topic, args=(example,))

with right:
    st.markdown('<div class="side-h">Pipeline</div>', unsafe_allow_html=True)
    pipeline_box = st.empty()
    pipeline_box.markdown(render_pipeline(st.session_state.steps), unsafe_allow_html=True)


def on_step(i: int, state: str):
    st.session_state.steps[i] = state
    pipeline_box.markdown(render_pipeline(st.session_state.steps), unsafe_allow_html=True)


# ---------- Run ----------
if run:
    topic = st.session_state.topic.strip()
    if not topic:
        with left:
            st.warning("Enter a research topic first.")
    else:
        st.session_state.result = None
        st.session_state.error = None
        st.session_state.steps = ["waiting"] * 4
        pipeline_box.markdown(render_pipeline(st.session_state.steps), unsafe_allow_html=True)
        try:
            result = run_pipeline(topic, on_step)
            st.session_state.result = {"topic": topic, **result}
        except Exception as e:
            steps = st.session_state.steps
            if "running" in steps:
                on_step(steps.index("running"), "failed")
            st.session_state.error = str(e)

# ---------- Results ----------
if st.session_state.error:
    st.error(
        f"The run failed: {st.session_state.error}\n\n"
        "Check your API keys in .env and your internet connection, then try again."
    )

res = st.session_state.result
if res:
    st.markdown(
        '<div class="rule"></div>'
        f'<div class="result-head">Report · {html.escape(res["topic"])}</div>',
        unsafe_allow_html=True,
    )
    report_text = to_text(res["report"])
    tab_report, tab_review, tab_search, tab_source = st.tabs(
        ["Report", "Critic review", "Search results", "Scraped source"]
    )
    with tab_report:
        st.markdown(report_text)
        st.download_button(
            "Download report",
            data=report_text,
            file_name="research_report.md",
            mime="text/markdown",
        )
    with tab_review:
        st.markdown(to_text(res["feedback"]))
    with tab_search:
        st.markdown(res["search_results"])
    with tab_source:
        st.markdown(res["scraped_content"])

# ---------- Footer ----------
st.markdown(
    '<div class="footer">ResearchMind · Powered by LangChain multi-agent pipeline · '
    "Built with Streamlit</div>",
    unsafe_allow_html=True,
)