"""Analysis across repeated runs: questions are the unit, runs are repeated measures.

Runs: round 1 = results/<condition>.jsonl, later rounds = results/run<N>/<condition>.jsonl.
Every round uses the same 100 questions, so comparisons stay paired.

For each condition x question class:
  - the metric per run (score with refusal = 1, grounded rate over answered, fabrication
    rate, answer rate) and its spread across runs;
  - the pooled estimate: average each question over its runs, then over questions.

Paired contrasts (the same ones as analyze_conditions.py): per question, the difference of
the two conditions' run-averaged values; 95% CI from a bootstrap that resamples QUESTIONS
(B=20,000), so a question's repeated outputs never count as extra questions. A second,
two-stage bootstrap (questions, then runs within each question) is reported alongside; it
is slightly more conservative. Each contrast is also given per run, to show whether its
sign holds in every run.

Variance split of the score (refusal = 1): between-question vs within-question (run-to-run)
variance per condition, and the share of a question's run-averaged value that is run noise.

Writes results/repeats/summary.json and results/repeats/RESULTS.md.

    python analyze_repeats.py
"""
from __future__ import annotations

import json
import statistics as st
from datetime import date
from pathlib import Path

import numpy as np

from analyze_conditions import CLASSES, CONTRASTS, floor_score
from eval_conditions import CONDITIONS

B = 20000
SEED = 20261202
OUT = Path("results/repeats")


def run_dirs() -> list[tuple[str, Path]]:
    runs = [("round 1", Path("results"))]
    extra = sorted(Path("results").glob("run[0-9]*"), key=lambda p: int(p.name[3:]))
    runs += [(f"round {p.name[3:]}", p) for p in extra]
    return runs


def load(d: Path, cond: str) -> dict[int, dict]:
    p = d / f"{cond}.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows if "error" not in r and "outcome" in r}


METRICS = {
    "score_floor": lambda r: floor_score(r),
    "grounded_answered": lambda r: (float(bool(r["grounded"])) if r["response_type"] == "answer" else None),
    "fabrication": lambda r: float(r["outcome"] == "fabrication"),
    "answered": lambda r: float(r["response_type"] == "answer"),
}


def per_question(data, cond, metric, ids):
    """{qid: [value per run]} (None values dropped; questions with no value dropped)."""
    f = METRICS[metric]
    out = {}
    for i in ids:
        vals = [f(run[cond][i]) for run in data if i in run[cond]]
        vals = [v for v in vals if v is not None]
        if vals:
            out[i] = vals
    return out


def class_ids(data, cls):
    ids = set()
    for run in data:
        for rows in run.values():
            ids |= {i for i, r in rows.items() if cls == "all" or r["question_class"] == cls}
    return sorted(ids)


def summarize(data, cond, cls):
    ids = class_ids(data, cls)
    res = {}
    for m in METRICS:
        per_run = []
        f = METRICS[m]
        for run in data:
            vals = [f(run[cond][i]) for i in ids if i in run[cond]]
            vals = [v for v in vals if v is not None]
            per_run.append(st.mean(vals) if vals else None)
        pq = per_question(data, cond, m, ids)
        pooled = st.mean(st.mean(v) for v in pq.values()) if pq else None
        pr = [x for x in per_run if x is not None]
        res[m] = {"pooled": pooled, "per_run": per_run,
                  "run_sd": st.stdev(pr) if len(pr) > 1 else None,
                  "run_range": [min(pr), max(pr)] if pr else None}
    return res


def contrast(data, a, b, cls, rng):
    ids = class_ids(data, cls)
    out = {}
    for m in METRICS:
        qa, qb = per_question(data, a, m, ids), per_question(data, b, m, ids)
        common = sorted(set(qa) & set(qb))
        if len(common) < 2:
            continue
        d = np.array([np.mean(qa[i]) - np.mean(qb[i]) for i in common])
        idx = rng.integers(0, len(common), size=(B, len(common)))
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        # two-stage: resample questions, then runs within each question (per condition)
        two = np.empty(2000)
        for k in range(len(two)):
            qs = rng.integers(0, len(common), size=len(common))
            two[k] = np.mean([np.mean(rng.choice(qa[common[j]], len(qa[common[j]])))
                              - np.mean(rng.choice(qb[common[j]], len(qb[common[j]]))) for j in qs])
        lo2, hi2 = np.percentile(two, [2.5, 97.5])
        per_run = []
        f = METRICS[m]
        for run in data:
            pairs = [(f(run[a][i]), f(run[b][i])) for i in ids if i in run[a] and i in run[b]]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            per_run.append(float(np.mean([x - y for x, y in pairs])) if pairs else None)
        out[m] = {"n_questions": len(common), "diff": float(d.mean()), "ci": [float(lo), float(hi)],
                  "ci_two_stage": [float(lo2), float(hi2)], "per_run": per_run}
    return out


def variance_split(data, cond, cls):
    ids = class_ids(data, cls)
    pq = per_question(data, cond, "score_floor", ids)
    multi = {i: v for i, v in pq.items() if len(v) > 1}
    if len(multi) < 2:
        return None
    within = st.mean(st.variance(v) for v in multi.values())  # run-to-run variance
    means = [st.mean(v) for v in multi.values()]
    k = st.mean(len(v) for v in multi.values())
    between = max(st.variance(means) - within / k, 0.0)
    return {"n_questions": len(multi), "runs_per_question": k,
            "within_question_run_var": within, "between_question_var": between,
            "share_of_single_run_variance_from_runs": within / (within + between) if within + between else None}


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    runs = run_dirs()
    data = [{c: load(d, c) for c in CONDITIONS} for _, d in runs]
    complete = [[len(run[c]) for c in CONDITIONS] for run in data]
    summary = {"runs": [name for name, _ in runs], "rows_per_run_per_condition": complete,
               "conditions": {}, "contrasts": {}, "variance_split": {}}
    for c in CONDITIONS:
        summary["conditions"][c] = {cls: summarize(data, c, cls) for cls in CLASSES}
        summary["variance_split"][c] = {cls: variance_split(data, c, cls) for cls in CLASSES}
    for a, b in CONTRASTS:
        summary["contrasts"][f"{a} - {b}"] = {cls: contrast(data, a, b, cls, rng) for cls in CLASSES}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    L = [f"# Repeated-runs analysis ({date.today()})\n",
         f"Runs: {', '.join(summary['runs'])}. Completed rows per run (C0, A-ret, A-full, B-nav, B-full): "
         + "; ".join(str(x) for x in complete) + ".\n",
         "Pooled = each question averaged over its runs, then averaged over questions. "
         "CIs resample questions (B=20,000); the two-stage CI also resamples runs within question.\n"]
    for cls in CLASSES:
        L.append(f"\n## {cls}\n")
        L.append("| Condition | Score (refusal=1) pooled | per run | Grounded (answered) pooled | per run | Fabrication pooled | Answer rate pooled |")
        L.append("|---|---|---|---|---|---|---|")
        for c in CONDITIONS:
            s = summary["conditions"][c][cls]
            L.append(f"| {c} | {fmt(s['score_floor']['pooled'])} | {' / '.join(fmt(x) for x in s['score_floor']['per_run'])} "
                     f"| {fmt(s['grounded_answered']['pooled'], True)} | {' / '.join(fmt(x, True) for x in s['grounded_answered']['per_run'])} "
                     f"| {fmt(s['fabrication']['pooled'], True)} | {fmt(s['answered']['pooled'], True)} |")
        L.append("\n| Contrast | Score diff [CI] (two-stage CI) | per run | Grounded diff [CI] | Fabrication diff [CI] |")
        L.append("|---|---|---|---|---|")
        for name, by in summary["contrasts"].items():
            r = by[cls]
            if not r:
                continue
            sc, gr, fb = r.get("score_floor"), r.get("grounded_answered"), r.get("fabrication")
            cell = lambda x, p=False: (f"{x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"  # noqa: E731
                                       if not p else f"{x['diff']:+.0%} [{x['ci'][0]:+.0%}, {x['ci'][1]:+.0%}]") if x else "-"
            L.append(f"| {name} | {cell(sc)} ({sc['ci_two_stage'][0]:+.2f}, {sc['ci_two_stage'][1]:+.2f}) | "
                     f"{' / '.join(f'{x:+.2f}' if x is not None else '-' for x in sc['per_run'])} | {cell(gr, True)} | {cell(fb, True)} |")
    L.append("\n## Variance split of the score (refusal = 1)\n")
    L.append("| Condition | Class | Run-to-run var | Between-question var | Share of single-run variance from runs |")
    L.append("|---|---|---|---|---|")
    for c in CONDITIONS:
        for cls in CLASSES:
            v = summary["variance_split"][c][cls]
            if v:
                L.append(f"| {c} | {cls} | {v['within_question_run_var']:.3f} | {v['between_question_var']:.3f} | "
                         f"{fmt(v['share_of_single_run_variance_from_runs'], True)} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
