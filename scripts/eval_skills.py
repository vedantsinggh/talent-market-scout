"""Score skill extraction against the hand-labelled set in eval/skills_gold.json.

Three extractors are scored on the same postings:
- llm_raw:      what the LLM returned, before any Python check
- llm_grounded: the pipeline's output (LLM, then grounding + canonicalisation in scout.skills)
- dictionary:   the fallback used when an LLM batch fails

    python -m scripts.eval_skills --predict   # one live LLM call; saves eval/skills_predictions.json
    python -m scripts.eval_skills             # score the saved predictions offline, no API call

A predicted skill matches a gold skill when their canonical forms are equal, case-insensitive.
Precision and recall are micro-averaged over (posting, skill) pairs, each pair counted once.
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scout.skills import canonicalize, check_skill, dictionary_skills

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
GOLD_PATH = EVAL_DIR / "skills_gold.json"
PREDICTIONS_PATH = EVAL_DIR / "skills_predictions.json"
EVAL_ROLE = "Data Analyst or Software Engineer"


def key(skill: str) -> str:
    return canonicalize(skill).lower()


def score(postings: list[dict], predicted: dict[str, list[str]]) -> dict:
    """Micro precision/recall. predicted maps posting id -> skill strings."""
    tp = fp = fn = 0
    false_positives: Counter = Counter()
    for posting in postings:
        gold_sets = [{key(form) for form in item} for item in posting["gold"]]
        pred_keys = {key(s) for s in predicted.get(posting["id"], [])}
        matched_gold = set()
        for p in pred_keys:
            hit = next((i for i, forms in enumerate(gold_sets) if p in forms), None)
            if hit is None:
                fp += 1
                false_positives[p] += 1
            elif hit not in matched_gold:
                matched_gold.add(hit)
                tp += 1
            # a second prediction matching an already-matched gold skill is a duplicate, not an error
        fn += len(gold_sets) - len(matched_gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 3), "recall": round(recall, 3),
            "top_false_positives": false_positives.most_common(5)}


def grounded(postings: list[dict], raw: dict[str, list[str]]) -> dict[str, list[str]]:
    """Apply the pipeline's Python checks (scout.skills.check_skill) to raw LLM output."""
    out = {}
    for p in postings:
        checked = [check_skill(s, p["title"], p["description"], p["company"] or "") for s in raw.get(p["id"], [])]
        out[p["id"]] = [name for verdict, name in checked if verdict == "kept"]
    return out


def predict(postings: list[dict]) -> dict:
    """Run the production extraction node once over all postings (one LLM call)."""
    from scout import config
    from scout.llm import build_gemini_llm
    from scout.nodes.analyse import extract_skills_batch
    from scout.nodes.deps import Deps
    from scout.schemas import JobPosting

    assert len(postings) <= config.SKILL_BATCH_SIZE, "eval set must fit one production batch"
    now = datetime.now(timezone.utc)
    jobs = [JobPosting(id=p["id"], title=p["title"], company=p["company"] or "", location="",
                       created=now, description=p["description"], redirect_url="", currency="",
                       search_keywords="") for p in postings]
    payload = {"batch_index": 0, "role": EVAL_ROLE, "relevance_titles": [EVAL_ROLE], "postings": jobs}
    result = extract_skills_batch(payload, Deps(llm=build_gemini_llm(), search_tool=None))
    if result.get("skill_fallback_batches"):
        raise SystemExit(f"LLM extraction failed; nothing saved: {result.get('assumptions')}")
    return {"model": result["models_used"][0], "generated": now.isoformat(timespec="seconds"),
            "predictions": {e.posting_id: e.skills for e in result["skill_extractions"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predict", action="store_true", help="make one live LLM call and save predictions")
    args = parser.parse_args()

    gold = json.loads(GOLD_PATH.read_text())
    postings = gold["postings"]
    if args.predict:
        PREDICTIONS_PATH.write_text(json.dumps(predict(postings), indent=2, ensure_ascii=False) + "\n")
    saved = json.loads(PREDICTIONS_PATH.read_text())
    raw = saved["predictions"]

    rows = {
        "llm_raw": score(postings, raw),
        "llm_grounded": score(postings, grounded(postings, raw)),
        "dictionary": score(postings, {p["id"]: sorted(dictionary_skills(f"{p['title']} {p['description']}"))
                                       for p in postings}),
    }
    empty = sum(1 for p in postings if not p["gold"])
    print(f"{len(postings)} postings, {sum(len(p['gold']) for p in postings)} gold skills; "
          f"{empty} snippets name no skill under the labelling rules.")
    print(f"Predictions: {saved['model']}, {saved['generated']}\n")
    print(f"{'extractor':<14}{'precision':>10}{'recall':>8}{'tp':>5}{'fp':>5}{'fn':>5}  top false positives")
    for name, r in rows.items():
        fps = ", ".join(f"{s} ({n})" for s, n in r["top_false_positives"])
        print(f"{name:<14}{r['precision']:>10.2f}{r['recall']:>8.2f}{r['tp']:>5}{r['fp']:>5}{r['fn']:>5}  {fps}")


if __name__ == "__main__":
    main()
