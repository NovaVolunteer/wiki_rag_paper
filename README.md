# LLM-Compiled Wiki vs. Vector RAG for Classroom Question Answering

Code, data and results for a controlled comparison of two ways to ground a course tutor in its
materials, using one machine-learning course (DS-3021 and its companion online text, the MLBook):

- **Vector RAG** over the raw course files.
- **An LLM-compiled wiki** of linked concept pages that cite those files, which the answerer navigates.

The paper source is in `arxiv_tar/main.tex`. This README describes the protocol in enough detail to
rerun it end to end, or to rerun any single stage.

---

## 1. Design in one page

| Condition | Material | How context is selected | Material budget |
|---|---|---|---|
| **C0** | none | — | question only |
| **A-ret** | raw corpus | top-k vector retrieval | k × 1,500 tokens |
| **A-full** | raw corpus | everything in context | unbounded |
| **B-nav** | wiki | agent starts at `index.md` and calls `read_page(path)` | matched to A-ret |
| **B-full** | wiki | everything in context | unbounded |

- **Primary contrast:** A-ret vs. B-nav at a matched budget (k=10, 15,000 tokens).
- **Secondary contrasts:** A-full vs. B-full (no selection step), B-full vs. B-nav (cost of navigation), and every grounded condition vs. C0.
- **Questions:** 100 in total — 45 topic-page, 45 cross-page and 10 unanswerable controls.
- **Runs:** each condition is run three times on the same questions, so every comparison stays paired by question.

### Fixed settings (do not change between runs)

| Setting | Value | Where it is set |
|---|---|---|
| Answerer | `claude-opus-5`, effort `medium`, `max_tokens` 16,000 | `wiki_qa_eval.DEFAULT_MODEL`, `eval_conditions.py --effort` |
| Judge | `gpt-5-mini`, judge context `gold` | `wiki_qa_eval.DEFAULT_GRADE_MODEL`, `--judge-context` |
| Question generator | `gpt-5.5` (never sees the wiki) | `generate_questions.py`, `expand_questions.py` |
| Chunking | 1,500 tokens, 100-token overlap, never across documents | `eval_conditions.py` |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (local) | `EMBED_MODEL` |
| Index | Pinecone index `llm-wiki-rag`, namespace `raw-v2` (203 chunks) | `PINECONE_INDEX`, `PINECONE_NAMESPACE` |
| Primary budget | k=10; B-nav budget 15,000 tokens; at most 12 navigation turns | `TOP_K`, `NAV_BUDGET`, `MAX_NAV_TURNS` |
| Sensitivity budget | k=5; 7,500 tokens (A-ret and B-nav only) | `--top-k 5` |
| Token unit for budgets | the embedding model's tokenizer, for both A-ret and B-nav | `eval_conditions.n_tokens` |
| Workers | 5 parallel questions | `--max-workers` |

All budgets count course material only: retrieved chunks for A-ret, and the index plus pages read for B-nav.

---

## 2. Setup

1. **Python 3.11 environment:**
   ```
   python -m venv .venv
   .venv\Scripts\activate            # Windows  (source .venv/bin/activate elsewhere)
   pip install -r requirements.txt
   ```
2. **API keys:** create `.env` in the project root. It is git-ignored; never commit it.
   ```
   ANTHROPIC_API_KEY=...   # answerer (Claude Console organization with API credits)
   OPENAI_API_KEY=...      # judge, question generation, claim splitting
   PINECONE_API_KEY=...    # A-ret index
   ```
   Every script loads `.env` with `python-dotenv`. The organization that issued each key is the one billed.
3. **Check the answerer key has credits** before a long run. A key with no credits fails every
   call with `credit balance is too low`; nothing is billed, but the run fills with error rows.
   ```
   python -c "from dotenv import load_dotenv; load_dotenv(); from anthropic import Anthropic; print(Anthropic().messages.create(model='claude-opus-5', max_tokens=16, messages=[{'role':'user','content':'ok'}]).stop_reason)"
   ```

---

## 3. Protocol, stage by stage

Stages 1–3 build fixed inputs, which are frozen before any condition is run. Stages 4–9 produce results.
Each stage lists its command, inputs and outputs.

### Stage 1 — Raw corpus (frozen snapshot)

- **Layout:** `raw/course/<source>/<topic>/<YYYY-MM-DD>-<description>.<ext>`, where `<source>` is `DS-3021` or `MLBook`.
- **Never edited:** `raw/` is append-only (see `raw/README.md`).
- **Ingest:** `ingest_course_materials.py --mlbook <path-to-MLBook-repo>` copies the course files and the MLBook chapters into `raw/`. The MLBook was used at commit `40b4199` (2026-05-21).
- **Curation rules:** `xx_*` folders are excluded and exact duplicates skipped. Where both sources hold a notebook, the MLBook version wins. Superseded decks and format-only exports are dropped.
- **Text extraction:**
  ```
  python raw_corpus.py          # -> raw_corpus.json (81 documents, ~235k tokens)
  ```
  - PDF: page text.
  - PPTX: slide text, tables and speaker notes.
  - DOCX: paragraphs and tables.
  - Notebooks: markdown and code cells, with outputs dropped.
  - Not extracted: data files, spreadsheets, images, and the legacy `.ppt` deck.

### Stage 2 — Compiled wiki

- **Rules:** `WIKI.md` is the schema the compiling agent follows: one concept page per topic, `[[links]]` between related pages, and citations to `raw/` paths on every page.
- **Pages:** in `wiki/`, mainly `wiki/index.md` and `wiki/course/<topic>.md`. There are 21 pages in all (concept pages plus navigation and meta pages), about 71k tokens; the index is 765 tokens.
- **Gold mapping:** each concept page's citations define its gold raw files, which `raw_corpus.gold_raw_docs` reads.
- **Build cost:** the final build was done by Claude Code agents. Their token usage is recorded in the Claude Code session logs (`~/.claude/projects/<project>/*.jsonl`, under `message.usage`). Sum `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens` and `output_tokens` over the sessions that wrote `wiki/` pages. The paper reports the five page-writing agents: about 6.25M input tokens (5.63M of them cache reads) and 98k output tokens. Claude Code deletes logs after 30 days by default, so record this when you build.
- **Freeze:** do not edit the wiki after questions are generated.

### Stage 3 — Questions (instructor-reviewed, then frozen)

```
python generate_questions.py                 # original recipe, from raw files only
python expand_questions.py                   # the 100-question set used in the paper (seed 20261119)
```
- **Output:** `course_questions_raw.json`. Each question has an id, class, type, reference answer (at most 150 words), gold raw files, gold pages and review notes.
- **Topic-page questions:** generated from one topic's files.
- **Cross-page questions:** generated from a random pair or triple of topics, and kept only if the cited sources span all of them (40 two-topic, 5 three-topic).
- **Unanswerable controls:** each candidate is checked against the full raw corpus and dropped if any file answers it.
- **Construction:** `expand_questions.py` keeps a class-stratified random half of an earlier question set and generates the other half for the added topics. See its docstring and `notes/2026-11-19-full-course-expansion.md`.
- **Review:** the course instructor reviewed and edited every question and reference answer. Edits are recorded per question in `review_note`/`replaced`. Treat the file as frozen from here on.

### Stage 4 — Vector index (A-ret)

```
python eval_conditions.py --condition A-ret --build-index --limit 0
```
This chunks the raw corpus, embeds it locally and upserts the 203 chunks to Pinecone namespace
`raw-v2`. It is needed once. Navigational and meta files are excluded from the index.

### Stage 5 — Primary run (round 1) and repeated runs (rounds 2+)

- **Round 1:**
  ```
  python eval_conditions.py --condition all                         # round 1 -> results/<condition>.jsonl
  python eval_conditions.py --condition all --resume                # retry any errored rows
  ```
- **Each question, in each condition:**
  1. The answerer answers.
  2. Gold coverage is logged.
  3. The judge grades the answer straight away.
- **Each output row holds:**
  - the answer;
  - the judge's grade and rationale;
  - the outcome;
  - input tokens, billed tokens and material tokens;
  - units seen (chunk ids or pages read, in order);
  - gold coverage;
  - latency.

Repeated runs use identical settings and write to `results/run<N>/`:
```
bash run_repeats.sh 2 3            # rounds 2 and 3 (the paper uses rounds 1-3)
bash run_repeats.sh 4 5            # optional further rounds
```
`run_repeats.sh` runs every condition for each round in order, always with `--resume`, so restarting
after an interruption never wipes finished rows. It then retries errored rows up to 3 times.

**Time and cost per round (500 answers):**
- **Time:** about 1.5 hours wall clock at 5 workers. Rough answer time per condition: C0 19 min, A-ret 14, A-full 27, B-nav 14, B-full 16, plus retries.
- **Answering:** about $80 at Claude Opus 5 list prices. A-full is the largest share (about $28), because of its ~339k-token cached prompt.
- **Judging:** about $4–15 on gpt-5-mini. Each grade sees the ~65–71k-token wiki prefix, which is usually cached, plus about 18k tokens that change per question.

### Stage 6 — Budget sensitivity (single run)

```
python eval_conditions.py --condition A-ret --top-k 5 --results-dir results/budget7500
python eval_conditions.py --condition B-nav --top-k 5 --results-dir results/budget7500
```

### Stage 7 — Claim-level context recall (round 1)

```
python context_recall.py
```
- **Claim splitting:** each answerable reference answer is split once into atomic claims, saved to `results/context_recall/claims.json`.
- **Context rebuild:** for A-ret and B-nav, the exact text the answerer saw is rebuilt from the logs, including B-nav's truncation.
- **Scoring:** each claim is marked as supported or not by that text alone.
- **Outputs:** in `results/context_recall/`.
- **Re-summarizing:** `--summary-only` re-summarizes existing judgments without making API calls.

### Stage 8 — Judge checks

**Self-consistency (re-grading):**
```
python judge_stability.py              # sample -> rescore -> analyse
python judge_stability.py --analyse    # analyse only
```
- **Sampling:** round-1 answers are grouped by condition × question class (15 groups). From each group, 2 answers scored 10 and 2 scored below 10 or refused are drawn (seed 20261202). That gives 57 answers.
- **Fixed in advance:** the sample is written to `results/judge_stability/sample.json` before any re-grading.
- **Re-grading:** each sampled answer is graded 3 more times with the identical prompt and context.
- **Report:** `report.json` gives within-answer SD, exact and within-1 agreement, Krippendorff's α, ICC, flip rates, and the judge-only standard error of a contrast. Overall figures are weighted back to the real score mix.

**Accuracy (human review, round 1):**
```
python make_human_grading_sheet.py     # -> results/human_grading/grading_sheet.xlsx + key.csv
python score_human_grading.py          # -> results/human_grading/AGREEMENT.md
```
- **Blind grading:** the grader does not see the condition or the judge's verdict. Those are kept in `key.csv`, which should stay closed until grading is done.
- **Overwriting:** `--force` overwrites the sheet and destroys any grades in it.

### Stage 9 — Analysis

```
python analyze_conditions.py                               # one run: results/RESULTS.md, summary.json
python analyze_conditions.py --results-dir results/budget7500
python analyze_repeats.py                                  # all runs: results/repeats/RESULTS.md, summary.json
python paper_numbers.py                                    # every pooled number in the paper: results/repeats/PAPER_NUMBERS.md
```
- **Unit of analysis:** the question. Each question's metric is averaged over its runs, then averaged over questions.
- **Confidence intervals:** 95% paired bootstrap intervals that resample questions (B=20,000), so a question's repeated outputs never count as extra questions.
- **Also reported by `analyze_repeats.py`:**
  - a two-stage bootstrap that also resamples runs within each question;
  - each contrast run by run;
  - a split of the score variance into between-question and run-to-run parts.
- **Reproducibility:** all seeds are fixed, so rerunning a script on the same results files reproduces its numbers.

---

## 4. Scoring rule (fixed before any condition was run)

1. **Answer or refusal:** the judge first classifies the response. A refusal says the material does not contain the answer, or otherwise declines.
2. **Refusals:** a refusal gets no 1–10 score. It is **justified** if any gold source was missing from the answerer's context and **unjustified** otherwise. C0 refusals are labelled only "refusal".
3. **Answers:** an answer gets a 1–10 correctness score and a `grounded` flag (every substantive claim is stated in the course material). It also gets `flags_missing`, which records whether it tells the student that some of it is not covered.
4. **Outcomes:** every question ends in exactly one of `grounded_answer`, `flagged_ungrounded`, `fabrication` (ungrounded and not flagged), `justified_refusal` or `unjustified_refusal`.
5. **Summary score:** mean correctness with every refusal scored at 1. On unanswerable controls this penalizes an outright decline, even though declining is correct there; report refusal rates alongside it.

**What the judge sees, in every condition:**
- the whole wiki;
- the question's gold raw files and any raw files the response cites;
- for A-ret, the excerpts it retrieved;
- the reference answer.

The whole raw corpus does not fit the judge's input limit, so it is not included.

---

## 5. Where things are

| Path | Contents |
|---|---|
| `raw/`, `raw_corpus.json` | Raw course files, and their extracted text |
| `wiki/`, `WIKI.md` | Compiled wiki, and the rules it was built with |
| `course_questions_raw.json` | The 100 frozen questions with reference answers and gold sources |
| `eval_conditions.py` | All five conditions, the judge and outcome labelling |
| `run_repeats.sh` | Repeated runs with automatic resume and retry |
| `results/<condition>.jsonl` / `.csv` | Round 1, one row per question |
| `results/run<N>/` | Rounds 2+ |
| `results/budget7500/` | k=5 sensitivity run |
| `results/context_recall/` | Claim-level recall |
| `results/judge_stability/` | Judge re-grading: sample, re-grades and report |
| `results/human_grading/` | Blind human-review workbook and agreement report |
| `results/repeats/` | Analysis across runs, and the numbers used in the paper |
| `results/README.md` | Run log, with dates, statuses and incidents |
| `notes/` | Design decisions made during the study, with dates |
| `arxiv_tar/main.tex` | Paper source |

Earlier scripts kept for reference, not used in the paper's analysis:
- `wiki_qa_eval.py` and `rag_qa_eval.py` (the original two-arm pipeline; `eval_conditions.py` imports its default model names from `wiki_qa_eval.py`);
- `bootstrap_arms.py`, `bootstrap_analysis.py`, `filter_course_questions.py`, `annotate_gold.py`, `diag_judge.py`.

---

## 6. Practical notes

- **Hold everything fixed across runs:** the questions, wiki, raw corpus, index, models and settings. Change any of them and it is a new experiment, not another run.
- **Run rounds one at a time.** Running them in parallel multiplies rate-limit errors. Transient `APIConnectionError` and `429` rows are expected; `--resume` (built into `run_repeats.sh`) retries them.
- **Stopping a run:** make sure the `python eval_conditions.py` processes have actually exited, not just the shell that started them. A leftover process keeps writing rows. On Windows:
  ```
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match eval_conditions
  ```
- **Never edit `run_repeats.sh` while it is running.** Bash reads a script as it runs, so editing it mid-run can break it.
- **Laptops:** keep the machine plugged in and awake for the length of a run. Sleep drops in-flight calls; resume afterwards with `--resume`.
- **Prompt caching:** A-full and B-full put the material in a cached system prompt. The first question of each condition runs alone, to write the cache before the parallel batch starts.
