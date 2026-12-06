"""Assignment 1: ask an LLM to find the conflict between two papers, with two prompting strategies.

Run:  python conflicts.py            (all pairs, both strategies)
      python conflicts.py --dry-run  (print the prompts, no LLM call)
"""
import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
GOLD_DIR = ROOT / "gold"
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

PAIR_TEXT_FILES = {
    "harshita-pair1": ("paper1.txt", "paper2.txt"),
    "harshita-pair2": ("paper3.txt", "paper4.txt"),
    "harshita-pair3": ("paper5.txt", "paper6.txt"),
    "lastname-pair1": ("paper1.txt", "paper2.txt"),
    "lastname-pair2": ("paper3.txt", "paper4.txt"),
    "lastname-pair3": ("paper5.txt", "paper6.txt"),
}

CONFLICT_TYPES = {
    "contradictory_results": "The studies report opposing findings for the same question.",
    "methodological_disagreement": "Differences in methods, data, or experimental setups lead to different conclusions.",
    "replication_failure": "A later study cannot reproduce a result reported by an earlier study.",
    "definition_scope_mismatch": "The apparent conflict comes from different definitions, populations, or conditions.",
    "effect_size_disagreement": "Both studies find an effect in the same direction but estimate very different magnitudes.",
    "outdated_information": "A claim from an earlier paper is challenged by more recent evidence.",
}
TYPE_LIST = "\n".join(f"- {k}: {v}" for k, v in CONFLICT_TYPES.items())

OUTPUT_SPEC = """Return only a JSON object with these keys:
- "conflicting_claim": the main claim on which the papers disagree (one sentence)
- "conflict_type": exactly one of the category names above
- "explanation": two to four sentences explaining the disagreement"""

ZERO_SHOT = f"""You are given the abstracts of two scientific papers, Paper A and Paper B, that study the same question.
Identify the scientific conflict between them.

Conflict categories:
{TYPE_LIST}

{OUTPUT_SPEC}"""

STRUCTURED_ONE_SHOT = f"""You are a careful reviewer who compares scientific papers.
You are given the abstracts of two papers, Paper A and Paper B, that study the same question.

Work in this order:
1. State in one sentence what Paper A claims and what evidence it reports.
2. State in one sentence what Paper B claims and what evidence it reports.
3. List 4 key differences between the two studies: data, setup, baselines, metrics, definitions, or methodology.
4. Only then decide the single main point of disagreement and the category that best explains it.
   Do not call it a contradiction if the difference comes from different conditions or definitions.

Conflict categories:
{TYPE_LIST}

Return only a JSON object with the keys "paper_a_claim", "paper_b_claim", "differences" (a list of 4 strings),
"conflicting_claim", "conflict_type" (exactly one category name) and "explanation" (two to four sentences).

Worked example (invented, for format only):
Paper A: "Our new optimizer X reaches 2% higher accuracy than SGD on image benchmark Y."
Paper B: "Re-running benchmark Y with SGD tuned over a wider learning-rate grid, X gives no gain."
Answer:
{{"paper_a_claim": "Optimizer X beats SGD by 2% on benchmark Y.",
 "paper_b_claim": "With a properly tuned SGD baseline, X shows no gain on Y.",
 "differences": ["Paper B tunes the SGD baseline much more carefully", "Same benchmark and metric", "Different hyperparameter search budget", "Paper A attributes gains to the optimizer while Paper B shows baseline sensitivity"],
 "conflicting_claim": "Optimizer X improves accuracy over SGD on benchmark Y.",
 "conflict_type": "methodological_disagreement",
 "explanation": "Both papers use the same benchmark, but Paper B gives the baseline a fair tuning budget. The gain reported in Paper A disappears, so it most likely came from a weak baseline rather than from the optimizer."}}"""

STRATEGIES = {"zero_shot": ZERO_SHOT, "structured_one_shot": STRUCTURED_ONE_SHOT}


def normalize_type(value):
    return re.sub(r"[^a-z]+", "_", str(value).lower()).strip("_")


def strip_fences(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def load_abstracts(pair_id, fallback_index=None):
    files = PAIR_TEXT_FILES.get(pair_id)
    if not files and fallback_index is not None:
        idx = fallback_index * 2
        files = (f"paper{idx + 1}.txt", f"paper{idx + 2}.txt")
    if not files:
        raise KeyError(f"No text file mapping found for pair_id: {pair_id}")
    file_a, file_b = files
    abs_a = (DATA_DIR / file_a).read_text(encoding="utf-8").strip()
    abs_b = (DATA_DIR / file_b).read_text(encoding="utf-8").strip()
    return abs_a, abs_b


def build_messages(strategy, pair_id, pair, fallback_index=None):
    abs_a, abs_b = load_abstracts(pair_id, fallback_index=fallback_index)
    a = pair.get("paper_a") if isinstance(pair.get("paper_a"), dict) else {}
    b = pair.get("paper_b") if isinstance(pair.get("paper_b"), dict) else {}
    label_a = f"{a.get('title', 'Paper A')} ({a['year']})" if a.get("year") else a.get("title", "Paper A")
    label_b = f"{b.get('title', 'Paper B')} ({b['year']})" if b.get("year") else b.get("title", "Paper B")
    user = f"Paper A: {label_a}\nAbstract: {abs_a}\n\nPaper B: {label_b}\nAbstract: {abs_b}"
    return [
        {"role": "system", "content": STRATEGIES[strategy]},
        {"role": "user", "content": user},
    ]


def call_llm(messages):
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "qwen2.5:7b")
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'none')}",
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        raise SystemExit(f"LLM API error {e.code}: {e.read().decode(errors='replace')[:500]}")


def parse_output(text, strategy=None):
    cleaned = strip_fences(text)
    out = json.loads(cleaned)
    if not isinstance(out, dict):
        raise ValueError("model output is not a JSON object")
    if "conflict_type" not in out and "conflicting_type" in out:
        out["conflict_type"] = out.pop("conflicting_type")
    required = {"conflicting_claim", "conflict_type", "explanation"}
    if strategy == "structured_one_shot":
        required |= {"paper_a_claim", "paper_b_claim", "differences"}
    missing = required - out.keys()
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    out["conflict_type"] = normalize_type(out["conflict_type"])
    out["valid_type"] = out["conflict_type"] in CONFLICT_TYPES
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--dry-run", action="store_true", help="print the prompts instead of calling the LLM")
    args = ap.parse_args()

    gold_paths = sorted(GOLD_DIR.glob("*.json"))
    if not gold_paths:
        raise SystemExit(f"No gold JSON files found in {GOLD_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    model_name = os.environ.get("LLM_MODEL", "qwen2.5:7b")

    for idx, path in enumerate(gold_paths):
        pair = json.loads(path.read_text(encoding="utf-8"))
        pid = pair.get("pair_id") or path.stem
        raw_gold = pair.get("conflict_type") or pair.get("conflicting_type") or "UNKNOWN"
        gold_type = normalize_type(raw_gold) if raw_gold != "UNKNOWN" else "UNKNOWN"
        for strategy in args.strategies:
            messages = build_messages(strategy, pid, pair, fallback_index=idx)
            if args.dry_run:
                print(f"===== {pid} / {strategy}\n{messages[0]['content']}\n---\n{messages[1]['content']}\n")
                continue
            raw = call_llm(messages)
            try:
                out = parse_output(raw, strategy=strategy)
            except (ValueError, json.JSONDecodeError) as e:
                out = {"error": str(e), "raw": raw}
            record = {"pair_id": pid, "strategy": strategy, "model": model_name, "output": out}
            (OUT_DIR / f"{pid}__{strategy}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            rows.append((pid, strategy, gold_type, out.get("conflict_type", "ERROR")))

    if rows:
        print(f"{'pair':<18} {'strategy':<20} {'gold type':<30} {'model type':<30} match")
        for pid, s, gold, pred in rows:
            print(f"{pid:<18} {s:<20} {gold:<30} {pred:<30} {'yes' if gold == pred else 'no'}")


if __name__ == "__main__":
    main()
