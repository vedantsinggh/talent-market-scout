# Running and configuration

Setup, every setting, API quotas, persistence, and what a hosted copy needs.

## Setup

Requires Python 3.12+ (developed on 3.14).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ADZUNA_APP_ID, ADZUNA_APP_KEY, GOOGLE_API_KEY
python -m pytest -q         # offline: fake LLM, synthetic postings, mocked HTTP
```

## Entry points

| Command | What it does |
|---|---|
| `python -m scout.cli "Data Analyst, Bangalore"` | One run in the terminal; clarifying questions are asked with `input()` |
| `python -m scout.cli "Engineer, Texas" --approve-plan --save out/x` | Also pauses on the search plan; writes `brief.json`, `brief.md`, `interaction.json` |
| `python -m scout.cli --thread <id>` | Resumes a paused run (needs `SCOUT_DB_PATH` to survive a restart) |
| `python -m scout.cli ... --cache-only` | Serves cached Adzuna responses only; no live calls |
| `streamlit run app.py` | Web UI: questions, plan editor, progress, brief and evidence links |
| `python -m scripts.run_samples` | Regenerates `samples/` with live calls |
| `python -m scripts.eval_skills [--predict]` | Scores skill extraction on 30 labelled postings (`--predict` makes one live LLM call) |
| `python scripts/export_graph.py` | Redraws `docs/graph.png` and `docs/graph.mmd` from the compiled graph |

## Settings

All are read from `.env` ([`.env.example`](../.env.example) lists them). Code constants such as thresholds are in [`scout/config.py`](../scout/config.py).

| Variable | Default | Purpose |
|---|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | none | Adzuna credentials (free at developer.adzuna.com) |
| `ADZUNA_LIVE_CALL_LIMIT` | `20` | Hard cap on live Adzuna HTTP calls across all runs, counted in `.cache/adzuna_calls.log` |
| `GOOGLE_API_KEY` | none | Gemini API key |
| `SCOUT_PRIMARY_MODEL` | `gemini-3.5-flash` | Model for every LLM step |
| `SCOUT_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Used when the primary fails or returns invalid output twice |
| `SCOUT_LLM_RPM` | `5` | Client-side requests per minute per model; `0` turns the limiter off |
| `SCOUT_DB_PATH` | empty (in memory) | SQLite file for the checkpointer and the Store, e.g. `.cache/scout.sqlite` |
| `SCOUT_FX_RATES` | empty | Explicit rates such as `INR:USD=0.0112`; without one, pay stays in local currency |
| `SCOUT_APP_PASSWORD` | empty (no gate) | Password prompt in the web UI for a hosted copy |

## Quotas and cost

- **Adzuna:** each search call is one HTTP request; a run makes up to 8 (`MAX_SEARCH_CALLS_PER_RUN`), plus up to 2 retries per call on errors. Responses are cached on disk for 24 hours, so repeating a run within a day costs nothing. Before a run, the plan review shows how many live calls are left and offers cached data only when the budget is short.
- **Gemini:** a run makes 2 calls for intake and planning, 1 to 4 for search turns, 1 per 40 postings fetched, and 1 or 2 for the brief: usually 8 to 15. On the free tier (about 20 requests per day per model on 2026-12-12) that allows one or two runs a day; with billing enabled, set `SCOUT_LLM_RPM=0`.
- **Run time:** dominated by LLM latency, since search calls are cached after the first run.

## Persistence

| | Without `SCOUT_DB_PATH` | With `SCOUT_DB_PATH` |
|---|---|---|
| Checkpointer (paused runs) | `InMemorySaver`: lost on restart | `SqliteSaver`: resume with `--thread <id>` after a restart |
| Store (remembered currency) | `InMemoryStore` | `SqliteStore` |

The web UI creates the graph, checkpointer and Store once per server process (`st.cache_resource`); each browser session keeps only its `thread_id`.

## Hosting a copy

The app is a single Streamlit process with no other services. For a hosted demo:

1. Set the three API keys, `SCOUT_DB_PATH` (so a restart does not lose paused runs) and `SCOUT_APP_PASSWORD`.
2. Raise `ADZUNA_LIVE_CALL_LIMIT` to match the Adzuna plan, and set `SCOUT_LLM_RPM=0` on a paid Gemini key.
3. Run `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` behind HTTPS.

Keep the password gate on: Adzuna's terms cover personal and academic research and API evaluation, not open public analysis. SQLite suits one process; several instances would need a shared checkpointer such as Postgres.
