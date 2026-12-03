"""Judge self-consistency check: re-grade a stratified sample of round-1 answers.

Step 1 (sample): from the round-1 results (results/<condition>.jsonl), group answers by
condition x question class (5 x 3 = 15 groups). Within each group, draw 2 answers the judge
scored 10 and 2 it scored below 10 or labelled a refusal (all of them if fewer than 2).
The draw uses a fixed seed and is written to results/judge_stability/sample.json BEFORE any
re-grading, together with the size of every pool, so the selection is fixed in advance and
estimates can be weighted back to the full answer mix.

Step 2 (rescore): the judge grades each sampled answer REPEATS more times with exactly the
same prompt and context as round 1 (same Judge class, same model, judge context "gold",
same logged retrieval excerpts). Results go to results/judge_stability/rescores.jsonl;
re-running resumes.

Step 3 (analyse): per-answer spread across the 4 grades (original + repeats), exact and
within-1-point agreement, Krippendorff's alpha (ordinal and interval) and ICC(1),
flip rates for `grounded` and the answer/refusal label, and the judge-noise standard
deviation next to the paper's effect sizes. Estimates for "all answers" are weighted by
inverse sampling probability; the below-10 stratum is also reported on its own.

This measures whether the judge agrees with itself, not whether it is right (that is the
human-grading comparison).

    python judge_stability.py              # sample (if not done), rescore, analyse
    python judge_stability.py --analyse    # analyse only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import random
import statistics
import sys
import threading
from collections import defaultdict
from pathlib import Path

import eval_conditions as E
from wiki_qa_eval import DEFAULT_GRADE_MODEL

SEED = 20261202
PER_BAND = 2
REPEATS = 3
CLASSES = ["topic-page", "cross-page", "unanswerable"]
OUT = Path("results/judge_stability")
SAMPLE = OUT / "sample.json"
RESCORES = OUT / "rescores.jsonl"
REPORT = OUT / "report.json"


def band(r: dict) -> str:
    return "10" if r.get("response_type") == "answer" and r.get("score") == 10 else "below10_or_refusal"


def load_round1() -> dict[tuple[str, int], dict]:
    rows = {}
    for cond in E.CONDITIONS:
        for line in open(E.RESULTS_DIR / f"{cond}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r and r.get("response_type"):
                rows[(cond, r["id"])] = r
    return rows


def draw_sample(rows: dict) -> dict:
    rng = random.Random(SEED)
    pools: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for (cond, qid), r in sorted(rows.items()):
        pools[(cond, r["question_class"], band(r))].append(qid)
    strata = []
    for cond, cls, b in itertools.product(E.CONDITIONS, CLASSES, ["10", "below10_or_refusal"]):
        pool = sorted(pools.get((cond, cls, b), []))
        picked = sorted(rng.sample(pool, min(PER_BAND, len(pool))))
        strata.append({"condition": cond, "question_class": cls, "band": b,
                       "pool_size": len(pool), "ids": picked})
    sample = {"seed": SEED, "per_band": PER_BAND, "repeats": REPEATS,
              "judge_model": DEFAULT_GRADE_MODEL, "judge_context": "gold",
              "source": "round 1 (results/<condition>.jsonl)", "strata": strata}
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    return sample


def rescore(sample: dict, rows: dict, workers: int) -> None:
    corpus = E.Corpus(Path("wiki"))
    questions = {q.id: q for q in E.load_questions(E.QUESTIONS_FILE)}
    judge = E.Judge(sample["judge_model"], corpus, sample["judge_context"])
    done = set()
    if RESCORES.exists():
        for line in RESCORES.read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            if "error" not in g:
                done.add((g["condition"], g["id"], g["repeat"]))
        # drop errored rows so they are retried
        RESCORES.write_text("".join(l + "\n" for l in RESCORES.read_text(encoding="utf-8").splitlines()
                                    if "error" not in json.loads(l)), encoding="utf-8")
    todo = [(s["condition"], qid, rep) for s in sample["strata"] for qid in s["ids"]
            for rep in range(1, sample["repeats"] + 1) if (s["condition"], qid, rep) not in done]
    print(f"rescoring: {len(todo)} judge calls to make ({len(done)} already done)", file=sys.stderr)
    lock = threading.Lock()

    def one(job):
        cond, qid, rep = job
        r = rows[(cond, qid)]
        out = {"condition": cond, "id": qid, "repeat": rep}
        try:
            g = judge.grade(questions[qid], r.get("answer", ""), r)
            out.update(response_type=g.response_type, score=g.score, grounded=g.grounded,
                       flags_missing=g.flags_missing, rationale=g.rationale)
        except Exception as e:  # noqa: BLE001 - logged; rerun to retry
            out["error"] = f"{type(e).__name__}: {e}"
        with lock, RESCORES.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(one, todo), 1):
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", file=sys.stderr)


# ---------------------------------------------------------------- statistics

def kripp_alpha(units: list[list[float]], metric: str) -> float:
    """Krippendorff's alpha for units with >= 2 values each (no missing within a unit)."""
    units = [u for u in units if len(u) >= 2]
    values = sorted({v for u in units for v in u})
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = [[0.0] * k for _ in range(k)]  # coincidence matrix
    for u in units:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[u[a]]][idx[u[b]]] += 1 / (m - 1)
    n_c = [sum(row) for row in o]
    n = sum(n_c)
    if n <= 1 or k < 2:
        return float("nan")

    def delta2(c: int, kk: int) -> float:
        if metric == "interval":
            return (values[c] - values[kk]) ** 2
        lo, hi = min(c, kk), max(c, kk)  # ordinal
        return (sum(n_c[g] for g in range(lo, hi + 1)) - (n_c[lo] + n_c[hi]) / 2) ** 2

    d_o = sum(o[c][kk] * delta2(c, kk) for c in range(k) for kk in range(k))
    d_e = sum(n_c[c] * n_c[kk] * delta2(c, kk) for c in range(k) for kk in range(k)) / (n - 1)
    return 1 - d_o / d_e if d_e else float("nan")


def icc1(units: list[list[float]]) -> float:
    """One-way random-effects ICC(1) for units with equal numbers of ratings."""
    m = min(len(u) for u in units)
    units = [u[:m] for u in units]
    n = len(units)
    grand = statistics.fmean(v for u in units for v in u)
    msb = m * sum((statistics.fmean(u) - grand) ** 2 for u in units) / (n - 1)
    msw = sum((v - statistics.fmean(u)) ** 2 for u in units for v in u) / (n * (m - 1))
    return (msb - msw) / (msb + (m - 1) * msw)


def wmean(pairs: list[tuple[float, float]]) -> float:
    tw = sum(w for _, w in pairs)
    return sum(x * w for x, w in pairs) / tw if tw else float("nan")


def analyse(sample: dict, rows: dict) -> dict:
    weight, stratum_of = {}, {}
    for s in sample["strata"]:
        for qid in s["ids"]:
            weight[(s["condition"], qid)] = s["pool_size"] / len(s["ids"])
            stratum_of[(s["condition"], qid)] = s
    grades = defaultdict(list)
    for key, r in rows.items():
        if key in weight:
            grades[key].append(r)  # original grade first
    for line in RESCORES.read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if "error" not in g and (g["condition"], g["id"]) in weight:
            grades[(g["condition"], g["id"])].append(g)

    items = []
    for key, gs in grades.items():
        if len(gs) < 2:
            continue
        scores = [g["score"] for g in gs if g.get("response_type") == "answer" and g.get("score") is not None]
        types = {g.get("response_type") for g in gs}
        grounded = {g.get("grounded") for g in gs if g.get("response_type") == "answer"}
        it = {"condition": key[0], "id": key[1], "question_class": stratum_of[key]["question_class"],
              "band": stratum_of[key]["band"], "weight": weight[key], "n_grades": len(gs),
              "scores": scores, "response_types": [g.get("response_type") for g in gs],
              "grounded": [g.get("grounded") for g in gs],
              "type_flip": len(types) > 1, "grounded_flip": len(grounded) > 1}
        if len(scores) >= 2:
            it.update(sd=statistics.stdev(scores), range=max(scores) - min(scores),
                      exact=max(scores) == min(scores), within1=max(scores) - min(scores) <= 1,
                      var=statistics.variance(scores))
        items.append(it)

    scored = [i for i in items if "sd" in i]

    def summary(sub: list[dict], weighted: bool) -> dict:
        w = (lambda i: i["weight"]) if weighted else (lambda i: 1.0)
        sc = [i for i in sub if "sd" in i]
        return {
            "n_answers": len(sub),
            "mean_within_answer_sd": wmean([(i["sd"], w(i)) for i in sc]),
            "pooled_within_answer_sd": math.sqrt(wmean([(i["var"], w(i)) for i in sc])) if sc else float("nan"),
            "share_all_grades_identical": wmean([(float(i["exact"]), w(i)) for i in sc]),
            "share_all_grades_within_1": wmean([(float(i["within1"]), w(i)) for i in sc]),
            "share_range_ge_3": wmean([(float(i["range"] >= 3), w(i)) for i in sc]),
            "answer_refusal_flip_rate": wmean([(float(i["type_flip"]), w(i)) for i in sub]),
            "grounded_flip_rate": wmean([(float(i["grounded_flip"]), w(i)) for i in sub]),
        }

    units = [i["scores"] for i in scored]
    sigma = summary(items, True)["pooled_within_answer_sd"]
    n_per_class = 45
    # Judge-only noise on a paired difference of two condition means over 45 questions,
    # each graded once: sqrt(2) * sigma / sqrt(45). With R runs averaged, divide by sqrt(R).
    judge_se = math.sqrt(2) * sigma / math.sqrt(n_per_class)
    report = {
        "sample": {"seed": sample["seed"], "answers": len(items), "grades_per_answer":
                   statistics.fmean(i["n_grades"] for i in items) if items else 0},
        "all_answers_weighted": summary(items, True),
        "sample_unweighted": summary(items, False),
        "stress_test_below10_or_refusal": summary([i for i in items if i["band"] != "10"], False),
        "score10_stratum": summary([i for i in items if i["band"] == "10"], False),
        "by_condition_unweighted": {c: summary([i for i in items if i["condition"] == c], False)
                                    for c in E.CONDITIONS},
        "agreement_on_sample": {
            "krippendorff_alpha_ordinal": kripp_alpha(units, "ordinal"),
            "krippendorff_alpha_interval": kripp_alpha(units, "interval"),
            "icc1": icc1(units) if len(units) > 2 else float("nan"),
            "note": "computed on the stratified sample, which over-represents low scores; "
                    "agreement coefficients depend on between-answer spread, so these are not "
                    "population estimates",
        },
        "effect_size_context": {
            "judge_noise_sd_weighted": sigma,
            "judge_only_se_of_paired_diff_45q_single_run": judge_se,
            "judge_only_se_of_paired_diff_45q_5_runs": judge_se / math.sqrt(5),
            "cross_page_gap_B-nav_minus_A-ret_round1": 0.47,
            "gap_over_judge_se_single_run": 0.47 / judge_se if judge_se else float("nan"),
        },
        "items": items,
    }
    REPORT.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", action="store_true", help="skip sampling/rescoring")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    rows = load_round1()
    if SAMPLE.exists():
        sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
        print(f"using existing sample {SAMPLE} (seed {sample['seed']})", file=sys.stderr)
    else:
        sample = draw_sample(rows)
        print(f"wrote sample -> {SAMPLE}", file=sys.stderr)
    for s in sample["strata"]:
        print(f"  {s['condition']:7} {s['question_class']:13} {s['band']:19} pool={s['pool_size']:3} "
              f"picked={s['ids']}", file=sys.stderr)
    if not args.analyse:
        rescore(sample, rows, args.workers)
    rep = analyse(sample, rows)
    out = {k: v for k, v in rep.items() if k not in ("items", "by_condition_unweighted")}
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
