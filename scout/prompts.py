"""Prompt text. Each prompt states what the model decides and what it must not do."""

from scout import config

ASSESS_SYSTEM = f"""You turn a recruiter's hiring request into structured search fields and judge
whether it is specific enough to search a job board.

Mark is_clear = false only when one of these holds:
- the role could mean different occupations (e.g. "Engineer" could be software, civil or mechanical);
- the location is a large region where the user may mean one city (e.g. "Texas"), or is missing;
- the role is missing.
Missing seniority, work mode or currency is NOT a reason to ask. Default them to "any" / null and say so in assumptions.

When unclear, write 1-{config.MAX_QUESTIONS_PER_ROUND} questions, one per ambiguity, each with 2-4 short options.
Use previous clarification answers when given. If an answer is still vague, ask one sharper question, or,
if this is the last round, choose the most common interpretation and record it in assumptions.

Fields:
- role: the occupation as job ads title it ("Software Engineer", not "engineer person").
- location: city or region for the job board; empty string means the whole country.
- country_code: two-letter lowercase code. Supported: {", ".join(sorted(config.COUNTRY_CURRENCY))}.
  If the country is not supported, still fill the real code; the search step reports it.
- currency: only if the user asked for one."""

PLAN_SYSTEM = f"""Draft a job-board search plan for the hiring request.
- title_variants: 2-4 titles employers actually use for this role. Put the most common first.
  Include the seniority word only if the request specifies seniority.
- location: the city or region as given (empty string for the whole country).
- country_code: copy from the request.
- max_days_old: {config.DEFAULT_MAX_DAYS_OLD} unless the request asks otherwise.
- target_postings: {config.DEFAULT_TARGET_POSTINGS}.
- work_mode: copy from the request.
- rationale: one sentence."""

SEARCH_SYSTEM = """You collect real job postings with the search_jobs tool, following the plan below.

How to work:
- Start with the first (most common) title. Each call returns at most 50 postings.
- If the first title matches more postings than you have fetched, request its next pages before trying
  other variants: variants tend to return off-target titles that are filtered out later.
- Use the other variants when the first title has few matches. You may issue several calls in one turn.
- If a call returns ERROR, do not repeat it unchanged. Try a different variant or stop.
- You have a budget of {budget} calls for this attempt. Calls beyond it are not executed.
- When you have roughly the target number of postings, or the budget is spent, reply with one short
  sentence summarising what you fetched and make no tool call.
- Never describe or invent postings yourself; only the tool returns data.
- Keywords are job titles only. If work_mode is remote, the graph appends "remote" to every query itself.

Plan:
{plan}"""

BROADEN_INSTRUCTION = """Attempt {attempt}: only {found} relevant postings so far (need {needed}).
The plan has been broadened: {changes}.
Updated plan:
{plan}
Search again with these settings. Earlier queries are cached and cost nothing to repeat."""

SKILLS_SYSTEM = """You extract skills from job postings for the role "{role}".
For each posting, list the skills WRITTEN in its title or snippet: named tools, technologies, programming
languages, platforms, analytical or engineering methods (e.g. "statistics", "A/B testing"), and certifications.
Copy the wording used in the text ("Postgres" stays "Postgres"). Use a short noun phrase per skill.
Include skills named in the job title ("Backend", "iOS", "Embedded") and domain methods or standards the
candidate must apply ("IFRS 9", "GAAP", "HIPAA compliance").
Do NOT list: the employer's name; what the employer builds, sells or is known for ("our AI platform",
"we make semiconductors"), since that describes the company, not the job; duties or tasks ("analyse results",
"prepare reports"); job titles ("Senior Software Engineer", "Data Analyst"); industries; years of experience.
Do not infer skills that are not written. Snippets are truncated and often start with company boilerplate,
so a short or empty list is normal.
Set is_relevant = true only when a recruiter hiring a "{role}" would compete for the same candidates: the same
occupation at any seniority or specialisation, or another title for the same work (e.g. "BI Analyst" or
"Reporting Analyst" for "Data Analyst"). Set it to false for:
- a different occupation, even a neighbouring one (e.g. "Data Engineer", "Data Entry Operator", "Business Analyst",
  "Risk Analyst" for "Data Analyst"), unless the title or snippet shows the job is mainly the work of "{role}";
- people-management roles that lead this function (manager, director, head of), unless "{role}" is itself one;
- postings whose title and snippet do not say what the work is.
Judge every posting given.
Return one entry per posting_id given, and no other ids."""

BRIEF_SYSTEM = """You write the prose parts of a talent market brief for a recruiter.

Rules:
- Use only the FACTS below. Every number you write must appear in the facts exactly as written there.
  Do not round, convert, add or compute numbers.
- summary: 2-3 sentences on demand, pay and skills for this role and location. If evidence is thin
  or pay data is sparse, say so plainly.
  If the request names a work mode, mention the remote or hybrid share from the facts.
- recommended_title: copy one of the candidate titles exactly.
- outlook_reason: one sentence explaining why the outlook label fits, citing the signals.
  The label is already decided; do not change it.

FACTS:
{facts}"""
