"""Skill canonicalisation and grounding.

The LLM proposes skill strings per posting. Python then:
1. keeps a skill only if its wording (or a known alias) appears in that posting's
   title or snippet, which removes hallucinated skills;
2. drops a skill that is the employer's own name ('dbt' at 'dbt Labs'), or a job title
   ('Senior Software Engineer'), which says who is hired, not what they must know;
3. maps aliases to one canonical name ('Postgres' -> 'PostgreSQL');
4. counts each canonical skill once per posting.
"""

import re

# canonical name -> lowercase aliases (the canonical name itself is added automatically)
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python3", "python 3", "py"],
    "SQL": ["structured query language", "t-sql", "tsql", "pl/sql", "plsql"],
    "PostgreSQL": ["postgres", "postgresql", "psql"],
    "MySQL": ["my sql"],
    "Microsoft SQL Server": ["sql server", "mssql", "ms sql"],
    "Excel": ["ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["powerbi", "power-bi", "microsoft power bi"],
    "Tableau": [],
    "Looker": [],
    "DAX": [],
    "Power Query": [],
    "R": ["r programming", "r language"],
    "Statistics": ["statistical analysis", "statistical"],
    "AI": ["artificial intelligence", "genai", "generative ai"],
    "Business Intelligence": ["bi"],
    "Machine Learning": ["ml", "machine-learning"],
    "Deep Learning": [],
    "Pandas": [],
    "NumPy": ["numpy"],
    "Spark": ["apache spark", "pyspark"],
    "Hadoop": [],
    "Airflow": ["apache airflow"],
    "dbt": ["data build tool"],
    "Snowflake": [],
    "BigQuery": ["google bigquery", "big query"],
    "Redshift": ["amazon redshift", "aws redshift"],
    "Databricks": [],
    "ETL": ["elt", "etl/elt"],
    "Data Visualization": ["data visualisation", "visualization", "visualisation", "dashboards", "dashboarding"],
    "AWS": ["amazon web services"],
    "AWS S3": ["s3", "amazon s3"],
    "AWS Lambda": ["lambda", "aws lambda"],
    "Azure": ["microsoft azure"],
    "GCP": ["google cloud", "google cloud platform"],
    "Docker": [],
    "Kubernetes": ["k8s"],
    "Terraform": [],
    "CI/CD": ["ci cd", "cicd", "continuous integration"],
    "Git": ["github", "gitlab"],
    "Linux": ["unix"],
    "Java": [],
    "JavaScript": ["js", "javascript"],
    "TypeScript": ["ts"],
    "React": ["react.js", "reactjs"],
    "Node.js": ["node", "nodejs", "node js"],
    "C++": ["cpp"],
    "C#": ["c sharp", "csharp"],
    ".NET": ["dotnet", "asp.net"],
    "Go": ["golang"],
    "REST APIs": ["rest", "restful", "rest api", "restful apis", "apis"],
    "Microservices": ["micro services", "microservice"],
    "AutoCAD": ["auto cad"],
    "SolidWorks": ["solid works"],
    "MATLAB": [],
    "SAP": [],
    "Salesforce": [],
    "Agile": ["scrum"],
    "Communication": ["communication skills"],
}

# Short aliases that are ordinary words elsewhere. They count only when the LLM
# extracted them AND they appear in the text; the dictionary fallback skips them.
AMBIGUOUS_ALIASES = {"r", "go", "bi", "ai", "py", "ml", "js", "ts", "node", "rest", "apis", "lambda", "s3", "scrum", "statistical"}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in SKILL_ALIASES.items():
    for alias in [canonical.lower(), *aliases]:
        _ALIAS_TO_CANONICAL[alias] = canonical


def canonicalize(skill: str) -> str:
    """'postgres' -> 'PostgreSQL'; 'Power BI Development' -> 'Power BI'.

    Exact alias first. Otherwise, if the phrase contains a known multi-character
    alias as a whole word, use the longest such alias ('SQL queries' -> 'SQL').
    Unknown skills keep their wording; counting folds their case.
    """
    key = re.sub(r"\s+", " ", skill.strip().lower())
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    contained = [alias for alias in _ALIAS_TO_CANONICAL
                 if alias not in AMBIGUOUS_ALIASES and len(alias) > 2 and mentions(key, alias)]
    if contained:
        return _ALIAS_TO_CANONICAL[max(contained, key=len)]
    return re.sub(r"\s+", " ", skill.strip())


# Unicode hyphens and dashes ('Full‑Stack' with U+2011) and no-break spaces seen in real ads.
_FOLD = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"} | {"\u00a0": " "})


def mentions(text: str, phrase: str) -> bool:
    """Case-insensitive whole-phrase match that works for 'C++', '.NET', 'CI/CD' and Unicode hyphens."""
    pattern = r"(?<![a-z0-9])" + re.escape(phrase.lower().translate(_FOLD)) + r"(?![a-z0-9+#])"
    return re.search(pattern, text.lower().translate(_FOLD)) is not None


def is_grounded(skill: str, text: str) -> bool:
    """True when the skill's own wording or any alias of its canonical form is in the text."""
    canonical = canonicalize(skill)
    surface_forms = {skill.strip().lower(), canonical.lower(), *SKILL_ALIASES.get(canonical, [])}
    return any(form and mentions(text, form) for form in surface_forms)


def dictionary_skills(text: str) -> set[str]:
    """Fallback extractor used when an LLM batch fails: known skills only, no ambiguous aliases."""
    found = set()
    for alias, canonical in _ALIAS_TO_CANONICAL.items():
        if alias not in AMBIGUOUS_ALIASES and mentions(text, alias):
            found.add(canonical)
    return found


# Last words that make a phrase a job title rather than a skill ("Staff Software Engineer").
OCCUPATION_NOUNS = {
    "engineer", "engineers", "developer", "developers", "analyst", "analysts", "scientist", "scientists",
    "manager", "managers", "director", "architect", "architects", "specialist", "specialists", "consultant",
    "consultants", "administrator", "technician", "designer", "designers", "programmer", "programmers",
    "officer", "intern", "associate", "lead",
}


def is_job_title(skill: str) -> bool:
    """True for 'Software Engineer' or 'Senior Data Analyst'; false for 'Data Analytics' or 'Backend'."""
    words = re.findall(r"[a-z0-9+#.]+", skill.lower())
    return bool(words) and words[-1] in OCCUPATION_NOUNS


def check_skill(raw_skill: str, title: str, description: str, company: str) -> tuple[str, str]:
    """The pipeline's checks on one LLM-proposed skill:
    ('kept' | 'ungrounded' | 'employer_name' | 'job_title', canonical name).

    Shared by scout.analysis and scripts/eval_skills.py so the eval scores what the brief counts.
    """
    if not is_grounded(raw_skill, f"{title} {description}"):
        return "ungrounded", raw_skill
    name = canonicalize(raw_skill)
    if company and (mentions(company, name) or mentions(company, raw_skill.strip())):
        return "employer_name", name
    if is_job_title(name):
        return "job_title", name
    return "kept", name
