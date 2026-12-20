#!/usr/bin/env python
"""
Claim-level context recall for two alternative A-ret retrievers (reviewer check: the
paper's A-ret embeds only the first 384 word-pieces of each 1,500-token chunk).

  fullembed  the paper's 1,500-token chunks, each scored by its best-matching 380-token
             window, so all of the chunk is embedded; top 10 chunks
  small380   the corpus re-chunked at 380 tokens (25 overlap), one vector per chunk;
             best chunks in rank order until the 15,000-token budget is full

Same claims and prompt as context_recall.py. Its judge (gpt-5-mini) has been retired, so the
paper's A-ret and B-nav contexts (round 1, rebuilt from the logs) are re-judged here too and
all four setups share one judge, at gpt-5-mini's default reasoning effort (medium). Retrieval is local exact cosine, so Pinecone is neither read nor written.

    python context_recall_variants.py                 # resumable
    python context_recall_variants.py --summary-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import random
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openai import OpenAI

import eval_conditions as E
from context_recall import OUT as BASE, QUESTIONS, bnav_context, boot, support
from raw_corpus import load_raw_corpus

OUT = Path("results/context_recall_variants")
VARIANTS = ["fullembed", "small380"]
SETUPS = ["A-ret", "B-nav"] + VARIANTS
JUDGE, EFFORT = "gpt-5.4-mini-2026-03-17", "medium"
K, BUDGET, WINDOW = 10, 15000, 380  # 380 + 2 special tokens fits the 384 limit


def windows(text: str, size: int, overlap: int) -> list[tuple[str, int]]:
    offs, start, out = E.offsets(text), 0, []
    while start < len(offs):
        w = offs[start : start + size]
        out.append((text[w[0][0] : w[-1][1]], len(w)))
        if start + size >= len(offs):
            break
        start += size - overlap
    return out


def retrieve(qs: list[dict]) -> dict[str, dict[int, list[dict]]]:
    docs = load_raw_corpus()
    emb = lambda texts: np.asarray(E.embed(texts), dtype="float32")  # noqa: E731
    big = E.chunk_raw_docs(docs)
    sub = [(t, i) for i, c in enumerate(big) for t, _ in windows(c["text"], WINDOW, 50)]
    parent = np.array([i for _, i in sub])
    small = [{"page": d["path"], "chunk_index": j, "text": t, "n_tokens": n}
             for d in docs for j, (t, n) in enumerate(windows(d["text"], WINDOW, 25))]
    print(f"{len(big)} chunks / {len(sub)} windows; {len(small)} small chunks; embedding...", file=sys.stderr)
    sub_vecs, small_vecs = emb([t for t, _ in sub]), emb([c["text"] for c in small])
    q_vecs = emb([q["question"] for q in qs])
    hits: dict[str, dict[int, list[dict]]] = {v: {} for v in VARIANTS}
    for q, v in zip(qs, q_vecs):
        best = np.full(len(big), -np.inf)
        np.maximum.at(best, parent, sub_vecs @ v)
        hits["fullembed"][q["id"]] = [big[i] for i in np.argsort(-best)[:K]]
        used, picked = 0, []
        for j in np.argsort(-(small_vecs @ v)):
            if used + small[j]["n_tokens"] > BUDGET:
                break
            used += small[j]["n_tokens"]
            picked.append(small[j])
        hits["small380"][q["id"]] = picked
    return hits


def excerpts(hs: list[dict]) -> str:
    return "\n\n".join(f"--- EXCERPT {i + 1}: {h['page']} ---\n{h['text']}" for i, h in enumerate(hs))


def read(path: Path) -> dict[int, dict]:
    return {r["id"]: r for r in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}


def summarize(qs: list[dict]) -> None:
    rng = random.Random(0)
    cls_of = {q["id"]: q["question_class"] for q in qs}
    res = {v: read(OUT / f"k10_{v}.jsonl") for v in SETUPS}
    old = {v: read(BASE / f"k10_{v}.jsonl") for v in ["A-ret", "B-nav"]}
    L = ["# Claim-level context recall: alternative A-ret retrievers (k=10 / 15,000 tokens)", "",
         f"Judge: {JUDGE} (effort {EFFORT}) for every row except those marked gpt-5-mini, which are the "
         "published values from `results/context_recall`. Same claims throughout; one judging pass per context.", "",
         "| Context | Class | n | Mean claim recall | All claims supported |", "|---|---|---|---|---|"]
    classes = ["all", "topic-page", "cross-page"]
    for name, rows in [*res.items(), *((f"{v} (gpt-5-mini)", x) for v, x in old.items())]:
        for cls in classes:
            r = [x["recall"] for i, x in rows.items() if cls in ("all", cls_of[i])]
            L.append(f"| {name} | {cls} | {len(r)} | {100 * np.mean(r):.1f}% | {100 * np.mean([x >= .999 for x in r]):.0f}% |")
    L += ["", "## Paired differences (95% bootstrap CI, points)", "",
          "| Contrast | Class | n | Mean claim recall | All claims supported |", "|---|---|---|---|---|"]
    pairs = [("B-nav", "A-ret")] + [("B-nav", v) for v in VARIANTS] + [(v, "A-ret") for v in VARIANTS]
    for a, b in pairs:
        for cls in classes:
            ids = [i for i in res[a] if i in res[b] and cls in ("all", cls_of[i])]
            d1 = boot([100 * (res[a][i]["recall"] - res[b][i]["recall"]) for i in ids], rng)
            d2 = boot([100 * ((res[a][i]["recall"] >= .999) - (res[b][i]["recall"] >= .999)) for i in ids], rng)
            L.append(f"| {a} - {b} | {cls} | {len(ids)} | " + " | ".join(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]" for m, lo, hi in (d1, d2)) + " |")
    L += ["", "## Judge agreement on the same contexts", ""]
    for v in old:
        same = [x == y for i in old[v] for x, y in zip(old[v][i]["supported"], res[v][i]["supported"], strict=True)]
        L.append(f"- {v}: {JUDGE} and gpt-5-mini give the same verdict on {100 * np.mean(same):.1f}% of {len(same)} claims")
    L += ["", "## Retrieved material", ""]
    for v in SETUPS:
        rows = res[v].values()
        L.append(f"- {v}: mean {np.mean([r['material_tokens'] for r in rows]):,.0f} tokens, {np.mean([len(r['units_seen']) for r in rows]):.1f} chunks")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=JUDGE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    qs = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8")) if q["question_class"] != "unanswerable"]
    if args.summary_only:
        return summarize(qs)
    claims = json.loads((BASE / "claims.json").read_text(encoding="utf-8"))
    api = OpenAI(max_retries=10)
    parse = functools.partial(api.chat.completions.parse, reasoning_effort=EFFORT)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    support(client, args.model, "The sky is blue.", "What colour is the sky?", ["The sky is blue."])  # fail fast
    # setup -> question id -> (context, material tokens, units seen)
    ctxs: dict[str, dict[int, tuple[str, int, list[str]]]] = {v: {} for v in SETUPS}
    for v, per_q in retrieve(qs).items():
        for i, hs in per_q.items():
            ctxs[v][i] = (excerpts(hs), sum(h["n_tokens"] for h in hs),
                          [f"{h['page']}::chunk{h['chunk_index']}" for h in hs])
    corpus = E.Corpus(Path("wiki"))
    for i, r in read(Path("results/A-ret.jsonl")).items():
        ctxs["A-ret"][i] = (excerpts(r["retrieved_excerpts"]), r["material_tokens"], r["units_seen"])
    for i, r in read(Path("results/B-nav.jsonl")).items():
        ctx, used = bnav_context(corpus, r, BUDGET)
        if used != r["material_tokens"]:
            sys.exit(f"B-nav reconstruction mismatch Q{i}: {used} vs {r['material_tokens']}")
        ctxs["B-nav"][i] = (ctx, used, r["units_seen"])
    lock, failed = threading.Lock(), []
    jobs = [(v, q) for v in SETUPS for q in qs if q["id"] not in read(OUT / f"k10_{v}.jsonl")]
    print(f"{len(jobs)} support checks to run", file=sys.stderr)

    def run(job) -> None:
        v, q = job
        (ctx, tokens, units), cl = ctxs[v][q["id"]], claims[str(q["id"])]
        try:
            s = support(client, args.model, ctx, q["question"], cl)
        except Exception as e:  # noqa: BLE001 - rerun to retry
            failed.append(job)
            print(f"  {v} Q{q['id']}: {type(e).__name__}: {e}", file=sys.stderr)
            return
        row = {"id": q["id"], "n_claims": len(cl), "supported": s, "recall": sum(s) / len(s),
               "judge_model": args.model,
               "material_tokens": tokens, "units_seen": units}
        with lock, (OUT / f"k10_{v}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, jobs))
    if failed:
        sys.exit(f"{len(failed)} checks failed; rerun to retry them")
    summarize(qs)


if __name__ == "__main__":
    main()
