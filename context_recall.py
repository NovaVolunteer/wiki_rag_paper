#!/usr/bin/env python
"""
Claim-level context recall (RAGAS-style), a strict counterpart to the lenient
"gold source in context" check.

The lenient check counts a gold topic as covered for A-ret if ANY chunk of ANY of its gold raw
files was retrieved, whether or not that chunk holds the answer. This script asks instead:
of the facts in the reference answer, how many are actually supported by the text the
answerer saw?

  1. Each answerable question's reference answer is split ONCE into atomic claims
     (results/context_recall/claims.json), so every condition is scored on the same claims.
  2. For each response, the exact context the answerer saw is rebuilt from the logs:
       A-ret   the retrieved chunk text (logged verbatim)
       B-nav   index.md + the pages read, in order, truncated to the budget exactly as at run
               time (reconstructed token count is checked against the logged material_tokens)
     plus two reference points:
       WIKI    the whole wiki (= B-full's context): does the wiki contain the claim at all?
       GOLD    the question's gold raw files: sanity check, should be near 100%
  3. The judge model marks each claim supported / not supported by that context.

Context recall = supported claims / claims. Unanswerable controls are excluded (no claims).

    python context_recall.py                 # runs k10 + k5 A-ret/B-nav, WIKI, GOLD; resumable
    python context_recall.py --summary-only  # just rebuild results/context_recall/RESULTS.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from eval_conditions import Corpus, n_tokens, truncate_to_tokens
from wiki_qa_eval import DEFAULT_GRADE_MODEL

load_dotenv(".env")

OUT = Path("results/context_recall")
QUESTIONS = Path("course_questions_raw.json")
RUNS = {"k10": (Path("results"), 15000), "k5": (Path("results/budget7500"), 7500)}
B = 20000


class Claims(BaseModel):
    claims: list[str]


class Verdict(BaseModel):
    claim_number: int
    supported: bool


class Support(BaseModel):
    verdicts: list[Verdict]


def parse(client, model, prompt, schema):
    r = client.chat.completions.parse(model=model, messages=[{"role": "user", "content": prompt}],
                                      response_format=schema)
    p = r.choices[0].message.parsed
    if p is None:
        raise RuntimeError(f"no parsed output ({r.choices[0].finish_reason})")
    return p


def decompose(client, model, q) -> list[str]:
    return parse(client, model, (
        "Split the REFERENCE ANSWER below into its atomic factual claims: short, self-contained "
        "statements, each checkable on its own. Keep only substantive content claims (no "
        "restatements of the question, no filler). Usually 3-8 claims.\n\n"
        f"QUESTION: {q['question']}\n\nREFERENCE ANSWER:\n{q['reference_answer']}"
    ), Claims).claims


def support(client, model, context: str, question: str, claims: list[str]) -> list[bool]:
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    s = parse(client, model, (
        f"CONTEXT:\n{context}\n\n--- END CONTEXT ---\n\nQUESTION (for orientation only): {question}\n\n"
        f"CLAIMS:\n{numbered}\n\nFor EACH numbered claim, decide whether the CONTEXT above supports "
        "it: the context states it, or it follows directly from what the context states. Judge "
        "only against the context, not general knowledge. Return one verdict per claim number."
    ), Support)
    got = {v.claim_number: v.supported for v in s.verdicts}
    if set(got) != set(range(1, len(claims) + 1)):
        raise RuntimeError(f"verdicts for {sorted(got)}, expected 1..{len(claims)}")
    return [got[i + 1] for i in range(len(claims))]


def bnav_context(c: Corpus, log: dict, budget: int) -> tuple[str, int]:
    pages = c.wiki_pages
    index = pages["index.md"]
    used = n_tokens(index)
    parts = [f"--- START PAGE: wiki/index.md ---\n{index}\n--- END PAGE ---"]
    for p in log["units_seen"][1:]:
        text = truncate_to_tokens(pages[p], max(budget - used, 0))
        used += n_tokens(text)
        parts.append(f"--- START PAGE: wiki/{p} ---\n{text}\n--- END PAGE ---")
    return "\n\n".join(parts), used


def boot(diffs, rng):
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(diffs) / n, ms[int(.025 * B)], ms[int(.975 * B)]


def summarize() -> None:
    rng = random.Random(0)
    res = {}
    for f in OUT.glob("*.jsonl"):
        res[f.stem] = {r["id"]: r for r in map(json.loads, f.open(encoding="utf-8"))}
    qs = {q["id"]: q for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))}
    lenient = {}
    for run, (d, _) in RUNS.items():
        for cond in ["A-ret", "B-nav"]:
            p = d / f"{cond}.jsonl"
            lenient[f"{run}_{cond}"] = {r["id"]: r["gold_in_context"] for r in map(json.loads, p.open(encoding="utf-8"))}
    order = ["GOLD", "WIKI", "k10_A-ret", "k10_B-nav", "k5_A-ret", "k5_B-nav"]
    L = ["# Claim-level context recall", "",
         "Share of reference-answer claims supported by the text the answerer actually saw "
         "(judge: gpt-5-mini; same claims for every condition). Answerable questions only.", "",
         "| Context | Class | n | Mean claim recall | All claims supported | Lenient gold-in-ctx = 1 |",
         "|---|---|---|---|---|---|"]
    for name in order:
        if name not in res:
            continue
        for cls in ["all", "topic-page", "cross-page"]:
            rows = [r for r in res[name].values() if cls == "all" or qs[r["id"]]["question_class"] == cls]
            if not rows:
                continue
            rec = [r["recall"] for r in rows]
            len_ = (f"{100 * sum(lenient[name][r['id']] >= .999 for r in rows) / len(rows):.0f}%"
                    if name in lenient else "")
            L.append(f"| {name} | {cls} | {len(rows)} | {100 * sum(rec) / len(rec):.1f}% | "
                     f"{100 * sum(x >= .999 for x in rec) / len(rec):.0f}% | {len_} |")
    L += ["", "## Paired differences (B-nav - A-ret, mean claim recall, 95% bootstrap CI)", "",
          "| Budget | Class | n | Strict: claim recall diff | Lenient: gold-in-ctx=1 diff |", "|---|---|---|---|---|"]
    for run in RUNS:
        a, b = res.get(f"{run}_A-ret"), res.get(f"{run}_B-nav")
        if not a or not b:
            continue
        for cls in ["all", "topic-page", "cross-page"]:
            ids = [i for i in a if i in b and (cls == "all" or qs[i]["question_class"] == cls)]
            m, lo, hi = boot([b[i]["recall"] - a[i]["recall"] for i in ids], rng)
            la, lb = lenient[f"{run}_A-ret"], lenient[f"{run}_B-nav"]
            m2, lo2, hi2 = boot([(lb[i] >= .999) - (la[i] >= .999) for i in ids], rng)
            L.append(f"| {run} | {cls} | {len(ids)} | {100 * m:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"{100 * m2:+.1f} pts [{100 * lo2:+.1f}, {100 * hi2:+.1f}] |")
    # where the lenient check overstates coverage
    L += ["", "## Lenient check vs strict recall", ""]
    for name in ["k10_A-ret", "k10_B-nav", "k5_A-ret", "k5_B-nav"]:
        if name not in res:
            continue
        full = [r for r in res[name].values() if lenient[name][r["id"]] >= .999]
        miss = [r for r in full if r["recall"] < .999]
        L.append(f"- {name}: of {len(full)} questions the lenient check counts as fully covered, "
                 f"{len(miss)} ({100 * len(miss) / max(len(full), 1):.0f}%) are missing at least one "
                 f"reference claim; mean claim recall on them {100 * sum(r['recall'] for r in full) / max(len(full), 1):.1f}%.")
    text = "\n".join(L) + "\n"
    (OUT / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_GRADE_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        summarize()
        return
    client = OpenAI(max_retries=10)
    qs = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["question_class"] != "unanswerable"]
    c = Corpus(Path("wiki"))
    raw_text = {d["path"]: d["text"] for d in c.raw_docs}

    claims_path = OUT / "claims.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8")) if claims_path.exists() else {}
    todo = [q for q in qs if str(q["id"]) not in claims]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for q, cl in zip(todo, pool.map(lambda q: decompose(client, args.model, q), todo)):
            claims[str(q["id"])] = cl
    claims_path.write_text(json.dumps(claims, indent=1), encoding="utf-8")
    print(f"claims: {len(claims)} questions, {sum(map(len, claims.values()))} claims", file=sys.stderr)

    # jobs: (name, id, context)
    jobs = []
    for q in qs:
        gold = "\n\n".join(f"--- FILE: {p} ---\n{raw_text[p]}" for p in q["gold_raw_docs"] if p in raw_text)
        jobs.append(("GOLD", q["id"], gold))
        jobs.append(("WIKI", q["id"], c.wiki_context))
    qids = {q["id"] for q in qs}
    for run, (d, budget) in RUNS.items():
        for cond in ["A-ret", "B-nav"]:
            for r in map(json.loads, (d / f"{cond}.jsonl").open(encoding="utf-8")):
                if r["id"] not in qids:
                    continue
                if cond == "A-ret":
                    ctx = "\n\n".join(f"--- EXCERPT {i + 1}: {h['page']} ---\n{h['text']}"
                                      for i, h in enumerate(r["retrieved_excerpts"]))
                else:
                    ctx, used = bnav_context(c, r, budget)
                    if used != r["material_tokens"]:
                        sys.exit(f"B-nav reconstruction mismatch {run} Q{r['id']}: {used} vs {r['material_tokens']}")
                jobs.append((f"{run}_{cond}", r["id"], ctx))

    done = {}
    for f in OUT.glob("*.jsonl"):
        done[f.stem] = {json.loads(l)["id"] for l in f.open(encoding="utf-8")}
    jobs = [j for j in jobs if j[1] not in done.get(j[0], set())]
    print(f"{len(jobs)} support checks to run", file=sys.stderr)
    qtext = {q["id"]: q["question"] for q in qs}
    lock = threading.Lock()
    n_done = [0]

    def run(job):
        name, qid, ctx = job
        cl = claims[str(qid)]
        try:
            v = support(client, args.model, ctx, qtext[qid], cl)
        except Exception as e:  # noqa: BLE001
            print(f"  {name} Q{qid}: {e}", file=sys.stderr)
            return
        row = {"id": qid, "n_claims": len(cl), "supported": v, "recall": sum(v) / len(v)}
        with lock:
            with (OUT / f"{name}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            n_done[0] += 1
            if n_done[0] % 50 == 0:
                print(f"  {n_done[0]}/{len(jobs)}", file=sys.stderr)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, jobs))
    summarize()


if __name__ == "__main__":
    main()
