import time
from datetime import datetime
import streamlit as st
from agents import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)

# --- Page Config ---
st.set_page_config(
    page_title="Multi-Agent Research Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 1.5rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 1rem;
        color: #cbd5e1;
        margin: 0;
    }
    .agent-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.75rem;
        background: rgba(255, 255, 255, 0.1);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .report-card {
        background-color: rgba(30, 41, 59, 0.35);
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Session State Initialization ---
if "history" not in st.session_state:
    st.session_state.history = []
if "active_result" not in st.session_state:
    st.session_state.active_result = None
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""


def execute_pipeline_with_ui(topic: str) -> dict:
    """Runs your 4-step multi-agent pipeline with live Streamlit status updates."""
    state = {"topic": topic}
    start_time = time.time()

    with st.status(f"Running Multi-Agent Pipeline for: **{topic}**", expanded=True) as status:
        # Step 1: Search Agent
        st.write("🔍 **Step 1/4 — Search Agent:** Querying Tavily for recent, reliable sources...")
        t0 = time.time()
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]}
        )
        state["search_results"] = search_result["messages"][-1].content
        st.write(f"✅ Search complete ({time.time() - t0:.1f}s)")

        # Step 2: Reader Agent
        st.write("🌐 **Step 2/4 — Reader Agent:** Selecting top URL & scraping full page content...")
        t0 = time.time()
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about '{topic}', "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state['search_results'][:800]}",
                    )
                ]
            }
        )
        state["scraped_content"] = reader_result["messages"][-1].content
        st.write(f"✅ Deep reading complete ({time.time() - t0:.1f}s)")

        # Step 3: Writer Chain
        st.write("✍️ **Step 3/4 — Writer Chain:** Synthesizing search snippets and scraped data into a report...")
        t0 = time.time()
        research_combined = (
            f"SEARCH RESULTS : \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke(
            {"topic": topic, "research": research_combined}
        )
        st.write(f"✅ Draft report generated ({time.time() - t0:.1f}s)")

        # Step 4: Critic Chain
        st.write("🧐 **Step 4/4 — Critic Chain:** Reviewing report quality, accuracy, and gaps...")
        t0 = time.time()
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        st.write(f"✅ Critic review finished ({time.time() - t0:.1f}s)")

        total_time = time.time() - start_time
        state["duration"] = round(total_time, 1)
        state["timestamp"] = datetime.now().strftime("%I:%M %p")
        status.update(
            label=f"Research complete in {total_time:.1f}s!",
            state="complete",
            expanded=False,
        )

    return state


# --- Sidebar: Architecture & History ---
with st.sidebar:
    st.markdown("## 🤖 Agent Pipeline")
    st.markdown(
        """
        1. **🔍 Search Agent** — Finds top web sources
        2. **🌐 Reader Agent** — Scrapes primary article
        3. **✍️ Writer Chain** — Drafts structured report
        4. **🧐 Critic Chain** — Audits & critiques output
        """
    )

    st.divider()
    st.markdown("## 🕘 Recent Runs")
    if not st.session_state.history:
        st.caption("No runs yet. Enter a topic to start!")
    else:
        for idx, item in enumerate(reversed(st.session_state.history)):
            label = f"{item['topic'][:28]} ({item['timestamp']})"
            if st.button(label, key=f"hist_{idx}", use_container_width=True):
                st.session_state.active_result = item

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.active_result = None
            st.rerun()

# --- Main Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🔬 Multi-Agent Research Studio</div>
        <p class="hero-sub">Autonomous Search, Deep Web Scraping, Synthesis & Critic Review powered by LangChain & Gemini</p>
        <div>
            <span class="agent-pill">🔍 Tavily Search</span>
            <span class="agent-pill">🌐 BeautifulSoup Reader</span>
            <span class="agent-pill">✍️ LCEL Writer</span>
            <span class="agent-pill">🧐 LCEL Critic</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Quick Sample Topics ---
st.caption("⚡ Quick-fill a research topic:")
sample_cols = st.columns(4)
samples = [
    "Latest breakthroughs in solid-state batteries",
    "Agentic AI architectures in production",
    "Quantum error correction milestones",
    "Global semiconductor supply chain trends",
]
for col, sample in zip(sample_cols, samples):
    if col.button(sample, use_container_width=True):
        st.session_state.topic_input = sample

# --- Search Input Form ---
with st.form("research_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1])
    topic = col_input.text_input(
        "Research Topic",
        value=st.session_state.topic_input,
        placeholder="e.g., How Retrieval-Augmented Generation reduces LLM hallucinations...",
        label_visibility="collapsed",
    )
    submitted = col_btn.form_submit_button("🚀 Research", type="primary", use_container_width=True)

if submitted:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        st.session_state.topic_input = topic.strip()
        try:
            result_state = execute_pipeline_with_ui(topic.strip())
            st.session_state.active_result = result_state
            st.session_state.history.append(result_state)
        except Exception as e:
            st.error(f"Pipeline encountered an error: {e}")

# --- Display Results ---
res = st.session_state.active_result
if res:
    st.divider()

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("⏱️ Total Runtime", f"{res.get('duration', 0)}s")
    m2.metric("📄 Report Words", f"{len(str(res['report']).split()):,}")
    m3.metric("🌐 Scraped Chars", f"{len(str(res['scraped_content'])):,}")
    m4.metric("🕒 Completed At", res.get("timestamp", "Just now"))

    # Download Buttons
    full_markdown = (
        f"# Research Report: {res['topic']}\n\n"
        f"{res['report']}\n\n"
        f"---\n\n"
        f"## Critic Review\n\n"
        f"{res['feedback']}\n"
    )
    d1, d2, _ = st.columns([1.4, 1.6, 4])
    d1.download_button(
        "⬇️ Download Report (.md)",
        data=res["report"],
        file_name=f"{res['topic'][:30].replace(' ', '_')}_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d2.download_button(
        "📦 Download Full Bundle (.md)",
        data=full_markdown,
        file_name=f"{res['topic'][:30].replace(' ', '_')}_full.md",
        mime="text/markdown",
        use_container_width=True,
    )

    # Interactive Stage Tabs
    tab_report, tab_critic, tab_scraped, tab_search = st.tabs(
        [
            "📄 Final Report",
            "🧐 Critic Feedback",
            "🌐 Scraped Source",
            "🔍 Raw Search Results",
        ]
    )

    with tab_report:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown(res["report"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_critic:
        st.info("Independent quality audit generated by `critic_chain`:")
        st.markdown(res["feedback"])

    with tab_scraped:
        st.caption("Deep content extracted by `build_reader_agent()`:")
        st.text_area(
            "Scraped Text",
            value=str(res["scraped_content"]),
            height=420,
            label_visibility="collapsed",
        )

    with tab_search:
        st.caption("Initial web results gathered by `build_search_agent()`:")
        st.markdown(res["search_results"])