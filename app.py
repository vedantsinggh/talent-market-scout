"""Streamlit UI for the Talent Market Scout graph.

How state survives Streamlit reruns:
- The compiled graph (with its InMemorySaver checkpointer and InMemoryStore) is
  created once per server process by st.cache_resource.
- Each browser session keeps only its thread_id in st.session_state. Every
  button press re-runs this script; the graph state itself lives in the
  checkpointer under that thread_id, so a paused run resumes where it stopped.

Run: streamlit run app.py
"""

import os
import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from scout import config
from scout.graph import build_default_graph

NODE_LABELS = {
    "load_preferences": "Loaded saved preferences",
    "assess_request": "Assessed the request",
    "ask_clarification": "Recorded your answers",
    "plan_search": "Drafted the search plan",
    "review_plan": "Applied plan review",
    "call_search_model": "Model chose search calls",
    "run_search_tools": "Fetched postings from Adzuna",
    "collect_postings": "Normalised and deduplicated postings",
    "broaden_search": "Too few postings: broadened the search",
    "extract_skills_batch": "Extracted skills from a batch",
    "compute_market_stats": "Computed market statistics",
    "write_brief": "Wrote the brief",
    "save_preferences": "Saved preferences",
}

st.set_page_config(page_title="Talent Market Scout", layout="wide")


@st.cache_resource
def get_graph():
    return build_default_graph()


def password_ok() -> bool:
    """Optional gate for a deployed copy (Adzuna's terms do not cover open public analysis)."""
    expected = os.getenv("SCOUT_APP_PASSWORD")
    if not expected:
        return True
    if st.session_state.get("authenticated"):
        return True
    entered = st.text_input("Password", type="password")
    if entered and entered == expected:
        st.session_state.authenticated = True
        st.rerun()
    return False


def thread_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def advance(graph, graph_input) -> None:
    """Run the graph until it finishes or pauses, showing each completed node."""
    with st.status("Running the agent...", expanded=True) as status:
        for update in graph.stream(graph_input, thread_config(), stream_mode="updates"):
            for node in update:
                if node in NODE_LABELS:
                    st.write(NODE_LABELS[node])
        paused = bool(graph.get_state(thread_config()).interrupts)
        status.update(label="Waiting for your input" if paused else "Done",
                      state="running" if paused else "complete", expanded=False)


def render_clarification(graph, payload: dict) -> None:
    st.subheader(f"The agent needs clarification (round {payload['round']})")
    with st.form("clarify"):
        answers = []
        for i, q in enumerate(payload["questions"]):
            options = q.get("options") or []
            choice = st.radio(q["question"], options + ["Other"], key=f"q{i}", horizontal=True) if options else "Other"
            typed = st.text_input("Your answer" if choice == "Other" else "Or type a different answer",
                                  key=f"t{i}")
            answers.append(typed.strip() or ("" if choice == "Other" else choice))
        if st.form_submit_button("Continue"):
            advance(graph, Command(resume=answers))
            st.rerun()


def render_plan_review(graph, payload: dict) -> None:
    plan = payload["plan"]
    st.subheader("Review the search plan before any API call")
    with st.form("plan"):
        titles = st.text_input("Title variants (comma separated)", ", ".join(plan["title_variants"]))
        location = st.text_input("Location (empty = whole country)", plan["location"])
        days = st.number_input("Max days old", 1, 365, plan["max_days_old"])
        st.caption(f"Country: {plan['country_code']} · Target postings: {plan['target_postings']} · {plan['rationale']}")
        approve, edit = st.columns(2)
        if approve.form_submit_button("Approve plan"):
            advance(graph, Command(resume={"action": "approve"}))
            st.rerun()
        if edit.form_submit_button("Apply my edits"):
            edits = {"title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                     "location": location.strip(), "max_days_old": int(days)}
            advance(graph, Command(resume={"action": "edit", "plan": edits}))
            st.rerun()


def render_brief(state: dict) -> None:
    brief = state["brief"]
    postings = {p.id: p for p in state.get("postings", [])}
    outlook = brief.hiring_outlook

    st.subheader(f"{brief.role}, {brief.location}")
    st.write(brief.summary)
    st.markdown(f"**Hiring outlook: {outlook.label}** ({outlook.confidence} confidence). {outlook.reason}")

    rec = brief.recommendations
    cols = st.columns(3)
    cols[0].metric("Postings analysed", brief.run_notes.postings_analysed,
                   help=f"{brief.run_notes.matched_total} matched on Adzuna")
    cols[1].metric("Suggested title", rec.job_title)
    band = rec.salary_band
    cols[2].metric("Salary band (annual)",
                   f"{band.low:,.0f} to {band.high:,.0f} {band.currency}" if band else "Not enough data")
    st.markdown(f"**Lead the job description with:** {', '.join(rec.top_skills) or 'no reliable skills found'}")
    for note in rec.notes:
        st.caption(note)

    st.markdown("#### Insights")
    st.dataframe(pd.DataFrame([{"Confidence": i.confidence, "Dimension": i.dimension, "Finding": i.finding,
                                "Postings": i.supporting_postings} for i in brief.insights]),
                 hide_index=True, use_container_width=True)

    with st.expander("Evidence: postings behind each insight"):
        for insight in brief.insights:
            st.markdown(f"**{insight.id}**: {insight.calculation}")
            for pid in insight.evidence_posting_ids:
                p = postings.get(pid)
                if p:
                    st.markdown(f"- [{p.title}]({p.redirect_url}), {p.company}, {p.location}, {p.created:%Y-%m-%d}")

    with st.expander("Run notes"):
        st.json(brief.run_notes.model_dump(mode="json"))

    slug = f"{brief.role}_{brief.location}".lower().replace(" ", "_").replace(",", "")
    left, right = st.columns(2)
    left.download_button("Download JSON", brief.model_dump_json(indent=2), f"{slug}.json", "application/json")
    right.download_button("Download Markdown", state["brief_markdown"], f"{slug}.md", "text/markdown")
    st.caption("Data: The Adzuna API. Numbers are computed from the listed postings; prose is written by Gemini "
               "and checked so it cannot introduce numbers absent from the computed facts.")


def main() -> None:
    st.title("Talent Market Scout")
    if not password_ok():
        return
    graph = get_graph()
    st.session_state.setdefault("thread_id", None)

    with st.sidebar:
        user_id = st.text_input("User id (for remembered currency)", "demo-user")
        approve_plan = st.checkbox("Let me review the search plan", value=False)
        if st.button("New run"):
            st.session_state.thread_id = None
            st.rerun()
        st.caption(f"Model: {config.PRIMARY_MODEL} (fallback {config.FALLBACK_MODEL})")

    if st.session_state.thread_id is None:
        with st.form("request"):
            request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore")
            if st.form_submit_button("Scout the market") and request.strip():
                st.session_state.thread_id = str(uuid.uuid4())
                advance(graph, {"raw_request": request.strip(), "user_id": user_id,
                                "require_plan_approval": approve_plan})
                st.rerun()
        return

    snapshot = graph.get_state(thread_config())
    st.caption(f"Thread {st.session_state.thread_id}")
    if snapshot.interrupts:
        payload = snapshot.interrupts[0].value
        if payload["type"] == "clarification":
            render_clarification(graph, payload)
        else:
            render_plan_review(graph, payload)
    elif "brief" in snapshot.values:
        render_brief(snapshot.values)
    else:
        st.warning("This run has no result yet. Start a new run.")


main()
