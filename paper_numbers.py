"""Every pooled number the paper quotes from the repeated primary runs.

Runs: round 1 = results/<condition>.jsonl, later rounds = results/run<N>/<condition>.jsonl
(k=10 / 15,000-token budget, same 100 questions). Metrics use the paper's definitions:

  score     correctness 1-10, refusals at the floor (1)
  grounded  share of questions ending in a grounded answer (outcome == grounded_answer)
  fabr      share ending in an unflagged ungrounded answer (outcome == fabrication)
  gold      share with every gold source in the answerer's context
  tok       answerer input tokens on the final call (answerer tokenizer)

Pooled = each question averaged over its runs, then averaged over questions. CIs are 95%
paired bootstrap intervals that resample QUESTIONS (B=20,000) on run-averaged values, so
repeated outputs for one question never count as extra questions. Fixed seed; numbers are
reproducible as long as the call order below is unchanged.

Sources for the rest of the paper: analyze_repeats.py (per-run contrasts, two-stage CIs,
variance split), judge_stability.py (judge re-grading), context_recall.py (claim recall,
round 1), score_human_grading.py (human review, round 1), analyze_conditions.py
--results-dir results/budget7500 (k=5 sensitivity run, single run).

    python paper_numbers.py        # prints and writes results/repeats/PAPER_NUMBERS.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analyze_repeats import run_dirs

CONDITIONS = ["C0", "A-ret", "A-full", "B-nav", "B-full"]
SEED = 20261203
B = 20000
OUT = Path("results/repeats/PAPER_NUMBERS.md")

M = {
    "score": lambda r: (r["score"] if r["response_type"] == "answer" else 1.0),
    "grounded": lambda r: float(r["outcome"] == "grounded_answer"),
    "fabr": lambda r: float(r["outcome"] == "fabrication"),
    "flagged": lambda r: float(r["outcome"] == "flagged_ungrounded"),
    "refusal": lambda r: float(r["response_type"] != "answer"),
    "gold": lambda r: float(r.get("gold_in_context", 0) >= 1),
    "tok": lambda r: r["input_tokens"],
    "api_tok": lambda r: r.get("api_input_tokens", r["input_tokens"]),
    "mat": lambda r: r.get("material_tokens", 0),
    "calls": lambda r: r.get("n_calls", 1),
    "lat": lambda r: r["latency_s"],
    "units": lambda r: len(r.get("units_seen", [])),
}


def load(d: Path, c: str) -> dict[int, dict]:
    rows = (json.loads(l) for l in open(d / f"{c}.jsonl", encoding="utf-8") if l.strip())
    return {r["id"]: r for r in rows if "error" not in r}


def main() -> None:
    runs = run_dirs()
    R = [{c: load(d, c) for c in CONDITIONS} for _, d in runs]
    for k, run in enumerate(R):
        for c in CONDITIONS:
            assert len(run[c]) == 100, f"{runs[k][0]} {c}: {len(run[c])} complete rows (need 100)"
    cls_of = {i: r["question_class"] for i, r in R[0]["C0"].items()}
    ids = lambda cls: sorted(i for i, c in cls_of.items() if cls == "all" or c == cls)  # noqa: E731
    qmean = lambda c, m, i: np.mean([M[m](run[c][i]) for run in R])  # noqa: E731
    pooled = lambda c, m, cls="all": float(np.mean([qmean(c, m, i) for i in ids(cls)]))  # noqa: E731
    perrun = lambda c, m, cls="all": [float(np.mean([M[m](run[c][i]) for i in ids(cls)])) for run in R]  # noqa: E731
    rng = np.random.default_rng(SEED)

    def diff(a, b, m, cls="all", pct=False):
        q = ids(cls)
        d = np.array([qmean(a, m, i) - qmean(b, m, i) for i in q])
        bs = d[rng.integers(0, len(q), (B, len(q)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        if pct:
            return f"{100 * d.mean():+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] pts"
        return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"

    L = [f"# Paper numbers, pooled over {len(R)} runs ({', '.join(n for n, _ in runs)})\n"]
    L.append("## Table 1 (all 100 questions)\n")
    L.append("| Condition | Score | Grounded | Fabr. | Gold in ctx | Input tok. | Flagged | Refusal |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        L.append(f"| {c} | {pooled(c, 'score'):.2f} | {pooled(c, 'grounded'):.0%} | {pooled(c, 'fabr'):.0%} | "
                 f"{pooled(c, 'gold'):.0%} | {pooled(c, 'tok'):,.0f} | {pooled(c, 'flagged'):.1%} | {pooled(c, 'refusal'):.1%} |")
    L.append(f"\nC0 fabrication per run: {', '.join(f'{x:.0%}' for x in perrun('C0', 'fabr'))}")
    L.append(f"C0 unanswerable score per run: {', '.join(f'{x:.2f}' for x in perrun('C0', 'score', 'unanswerable'))}")
    count = lambda run, c, f: int(sum(f(r) for r in run[c].values()))  # noqa: E731
    L.append("Ungrounded answers (flagged + fabrication) per run: " + "; ".join(
        f"{c} {[count(run, c, lambda r: M['flagged'](r) + M['fabr'](r)) for run in R]}" for c in CONDITIONS[1:]))
    L.append("Fabrications per run: " + "; ".join(
        f"{c} {[count(run, c, M['fabr']) for run in R]}" for c in CONDITIONS[1:]))
    L.append("Refusals of answerable questions per run: " + "; ".join(
        f"{c} {[sum(1 for i, r in run[c].items() if r['response_type'] != 'answer' and cls_of[i] != 'unanswerable') for run in R]}"
        for c in CONDITIONS))

    L.append("\n## Table 2, primary rows (A-ret vs B-nav, n=45 per class)\n")
    L.append("| Class | Metric | A-ret | B-nav | B-nav - A-ret [95% CI] | A-ret per run | B-nav per run |")
    L.append("|---|---|---|---|---|---|---|")
    for cls in ["topic-page", "cross-page"]:
        for m in ["score", "grounded", "gold"]:
            a, b = pooled("A-ret", m, cls), pooled("B-nav", m, cls)
            fa = (lambda x: f"{x:.2f}") if m == "score" else (lambda x: f"{x:.0%}")
            L.append(f"| {cls} | {m} | {fa(a)} | {fa(b)} | {diff('B-nav', 'A-ret', m, cls, pct=m != 'score')} | "
                     f"{', '.join(fa(x) for x in perrun('A-ret', m, cls))} | {', '.join(fa(x) for x in perrun('B-nav', m, cls))} |")

    L.append("\n## Contrasts quoted in the text (score, refusals at the floor)\n")
    L.append(f"- B-nav - A-ret, all 100: {diff('B-nav', 'A-ret', 'score')}")
    for c in CONDITIONS[1:]:
        L.append(f"- {c} - C0, all 100: {diff(c, 'C0', 'score')}")
    L.append(f"- B-full - A-full, all 100: {diff('B-full', 'A-full', 'score')}")
    for cls in ["topic-page", "cross-page", "unanswerable"]:
        L.append(f"- B-full - A-full, {cls}: {diff('B-full', 'A-full', 'score', cls)}")
    L.append(f"- B-full - B-nav, all 100: {diff('B-full', 'B-nav', 'score')}")
    L.append(f"- B-full - B-nav, cross-page: {diff('B-full', 'B-nav', 'score', 'cross-page')}")
    L.append(f"- Cross-page score: A-full {pooled('A-full', 'score', 'cross-page'):.2f}, A-ret {pooled('A-ret', 'score', 'cross-page'):.2f}")
    L.append("- Unanswerable score: " + ", ".join(f"{c} {pooled(c, 'score', 'unanswerable'):.2f}" for c in CONDITIONS))
    L.append("- Unanswerable refusal rate: " + ", ".join(f"{c} {pooled(c, 'refusal', 'unanswerable'):.0%}" for c in CONDITIONS))

    L.append("\n## Query cost (means per question)\n")
    L.append("| Condition | Material tok. | Billed input tok. | Calls | Latency (s) | Units seen | Final-call input tok. |")
    L.append("|---|---|---|---|---|---|---|")
    for c in ["A-ret", "B-nav", "B-full", "A-full"]:
        L.append(f"| {c} | {pooled(c, 'mat'):,.0f} | {pooled(c, 'api_tok'):,.0f} | {pooled(c, 'calls'):.2f} | "
                 f"{pooled(c, 'lat'):.1f} | {pooled(c, 'units'):.2f} | {pooled(c, 'tok'):,.0f} |")
    cap = [sum(1 for r in run["B-nav"].values() if r.get("material_tokens", 0) >= 15000 - 1) for run in R]
    L.append(f"\nB-nav questions at the 15,000-token cap, per run: {cap}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
