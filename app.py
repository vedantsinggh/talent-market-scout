"""Streamlit UI for the Talent Market Scout graph.

How state survives Streamlit reruns:
- The checkpointer and Store are created once per server process by
  st.cache_resource: in memory by default, or a SQLite file when SCOUT_DB_PATH
  is set, so paused runs and preferences also survive a server restart.
- The compiled graph is cached the same way, one per cache-only setting; both
  share that checkpointer, so a thread can switch to cached data mid-run.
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


def load_hosted_secrets() -> None:
    """Copy Streamlit secrets into the environment.

    On Streamlit Community Cloud the keys live in st.secrets, not .env, and
    scout.config reads os.environ at import, so this must run before importing scout.
    Keys inside a [section] are copied too. Only key names are logged, never values.
    Locally there is usually no secrets.toml, and .env is used as before.
    """
    import sys

    try:
        secrets = {key: st.secrets[key] for key in st.secrets.keys()}
    except Exception as exc:  # no secrets.toml: running locally with .env
        print(f"scout: no Streamlit secrets loaded ({type(exc).__name__})", file=sys.stderr)
        return
    copied = []
    for key, value in secrets.items():
        items = value.items() if hasattr(value, "items") else [(key, value)]
        for name, val in items:
            if isinstance(val, (str, int, float, bool)) and str(val).strip():
                os.environ.setdefault(str(name).strip(), str(val).strip())
                copied.append(str(name).strip())
    empty = sorted(str(k) for k, v in secrets.items() if not hasattr(v, "items") and not str(v).strip())
    print(f"scout: Streamlit secrets found: {sorted(map(str, secrets))}; copied: {sorted(copied)}; "
          f"empty values: {empty}; Adzuna id in environment: {bool(os.getenv('ADZUNA_APP_ID'))}",
          file=sys.stderr)


load_hosted_secrets()

from scout import config  # noqa: E402  (needs the secrets above)
from scout.adzuna import live_calls_left  # noqa: E402
from scout.graph import build_default_graph, db_path_from_config, make_checkpointer, make_store  # noqa: E402

NODE_LABELS = {
    "load_preferences": "Loaded saved preferences",
    "assess_request": "Assessed the request",
    "ask_clarification": "Recorded your answers",
    "plan_search": "Drafted the search plan",
    "review_plan": "Applied plan review",
    "call_search_model": "Model chose search calls",
    "run_search_tools": "Fetched postings from Adzuna",
    "collect_postings": "Normalised and deduplicated postings",
    "broaden_search": "Too few on-role postings: broadened the search",
    "extract_skills_batch": "Read a batch: skills and on-role check",
    "select_relevant_postings": "Kept the on-role postings",
    "compute_market_stats": "Computed market statistics",
    "write_brief": "Wrote the brief",
    "save_preferences": "Saved preferences",
}

st.set_page_config(page_title="Talent Market Scout", layout="wide")


@st.cache_resource
def get_persistence():
    db_path = db_path_from_config()
    return make_checkpointer(db_path), make_store(db_path)


@st.cache_resource
def get_graph(cache_only: bool = False):
    checkpointer, store = get_persistence()
    return build_default_graph(checkpointer, store, cache_only=cache_only)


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
        if payload.get("live_calls_left") is not None:
            st.caption(f"Adzuna live calls left: {payload['live_calls_left']} · "
                       f"this run may make up to {payload['max_search_calls']} searches")
        if payload.get("budget_short"):
            st.warning("Not enough live Adzuna calls left for a full run. "
                       "You can approve with cached data only: no live calls, but queries never cached return nothing.")
        approve, edit = st.columns(2)
        if approve.form_submit_button("Approve plan"):
            advance(graph, Command(resume={"action": "approve"}))
            st.rerun()
        if payload.get("budget_short") and approve.form_submit_button("Approve, cached data only"):
            advance(get_graph(cache_only=True), Command(resume={"action": "approve", "cache_only": True}))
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
    st.session_state.setdefault("thread_id", None)

    with st.sidebar:
        user_id = st.text_input("User id (for remembered currency)", "demo-user")
        approve_plan = st.checkbox("Let me review the search plan", value=False)
        cache_only = st.checkbox("Cached data only (no live Adzuna calls)", value=False)
        st.caption(f"Adzuna live calls left: {live_calls_left()} of {config.ADZUNA_LIVE_CALL_LIMIT}")
        if st.button("New run"):
            st.session_state.thread_id = None
            st.rerun()
        st.caption(f"Model: {config.PRIMARY_MODEL} (fallback {config.FALLBACK_MODEL})")
    graph = get_graph(cache_only)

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
