import streamlit as st

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

# ---------- Page setup ----------
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔎",
    layout="wide",
)
from pathlib import Path

def load_css(file_name: str):
    css_path = Path(__file__).parent / file_name
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

load_css("style.css")

st.title("🔎 Multi-Agent Research Assistant")
st.caption("Search → Read → Write → Critique, powered by a team of agents.")

# ---------- Session state ----------
if "result" not in st.session_state:
    st.session_state.result = None
if "topic" not in st.session_state:
    st.session_state.topic = ""


# ---------- Pipeline (same steps as pipeline.py, with live UI updates) ----------
def run_pipeline_with_ui(topic: str) -> dict:
    state = {}

    # Step 1: Search agent
    with st.status("Step 1/4: Search agent is working...", expanded=False) as status:
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {
                "messages": [
                    ("user", f"find recent, reliable and detailed information about {topic}")
                ]
            }
        )
        state["search_results"] = search_result["messages"][-1].text
        status.update(label="Step 1/4: Search complete ✅", state="complete")

    # Step 2: Reader agent
    with st.status("Step 2/4: Reader agent is scraping top resources...", expanded=False) as status:
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"based on the following search result about {topic}, "
                        f"pick the most relevant url and scrape it for deeper content \n\n"
                        f"search results: \n{state['search_results'][:800]}",
                    )
                ]
            }
        )
        state["scraped_content"] = reader_result["messages"][-1].text
        status.update(label="Step 2/4: Scraping complete ✅", state="complete")

    # Step 3: Writer
    with st.status("Step 3/4: Writer is drafting the report...", expanded=False) as status:
        research_combined = (
            f"SEARCH RESULTS :\n{state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT : \n{state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke(
            {"topic": topic, "research": research_combined}
        )
        status.update(label="Step 3/4: Report drafted ✅", state="complete")

    # Step 4: Critic
    with st.status("Step 4/4: Critic is reviewing...", expanded=False) as status:
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        status.update(label="Step 4/4: Review complete ✅", state="complete")

    return state


def to_text(value) -> str:
    """Chains may return a string or a message object; normalise to text."""
    if isinstance(value, str):
        return value
    return getattr(value, "content", None) or getattr(value, "text", None) or str(value)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(
        "1. **Search agent** finds recent sources\n"
        "2. **Reader agent** scrapes the best one\n"
        "3. **Writer** drafts the report\n"
        "4. **Critic** reviews it"
    )
    if st.button("🗑️ Clear results", use_container_width=True):
        st.session_state.result = None
        st.session_state.topic = ""
        st.rerun()

# ---------- Input ----------
with st.form("research_form"):
    topic = st.text_input(
        "Research topic",
        value=st.session_state.topic,
        placeholder="e.g. Latest advances in solid-state batteries",
    )
    submitted = st.form_submit_button("🚀 Run research", type="primary")

if submitted:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        st.session_state.topic = topic.strip()
        st.session_state.result = None
        try:
            st.session_state.result = run_pipeline_with_ui(topic.strip())
        except Exception as e:
            st.error(f"Something went wrong while running the pipeline:\n\n{e}")

# ---------- Results ----------
result = st.session_state.result
if result:
    st.success(f"Research complete for: **{st.session_state.topic}**")

    report_text = to_text(result["report"])
    feedback_text = to_text(result["feedback"])

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📄 Final Report", "🧐 Critic Feedback", "🔍 Search Results", "🌐 Scraped Content"]
    )

    with tab_report:
        st.markdown(report_text)
        st.download_button(
            "⬇️ Download report (.md)",
            data=report_text,
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_feedback:
        st.markdown(feedback_text)

    with tab_search:
        st.markdown(result["search_results"])

    with tab_scraped:
        st.markdown(result["scraped_content"])