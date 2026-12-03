# Paper numbers, pooled over 3 runs (round 1, round 2, round 3)

## Table 1 (all 100 questions)

| Condition | Score | Grounded | Fabr. | Gold in ctx | Input tok. | Flagged | Refusal |
|---|---|---|---|---|---|---|---|
| C0 | 8.65 | 28% | 62% | 0% | 131 | 9.3% | 1.0% |
| A-ret | 9.69 | 94% | 0% | 76% | 18,847 | 6.3% | 0.0% |
| A-full | 9.93 | 99% | 0% | 90% | 338,671 | 1.3% | 0.0% |
| B-nav | 9.66 | 94% | 0% | 82% | 13,834 | 4.0% | 1.7% |
| B-full | 9.76 | 97% | 0% | 90% | 96,031 | 1.7% | 1.7% |

C0 fabrication per run: 58%, 60%, 67%
C0 unanswerable score per run: 6.70, 7.50, 7.00
Ungrounded answers (flagged + fabrication) per run: A-ret [3, 8, 8]; A-full [0, 4, 0]; B-nav [4, 6, 2]; B-full [2, 0, 3]
Fabrications per run: A-ret [0, 0, 0]; A-full [0, 0, 0]; B-nav [0, 0, 0]; B-full [0, 0, 0]
Refusals of answerable questions per run: C0 [1, 1, 1]; A-ret [0, 0, 0]; A-full [0, 0, 0]; B-nav [0, 1, 0]; B-full [1, 1, 1]

## Table 2, primary rows (A-ret vs B-nav, n=45 per class)

| Class | Metric | A-ret | B-nav | B-nav - A-ret [95% CI] | A-ret per run | B-nav per run |
|---|---|---|---|---|---|---|
| topic-page | score | 9.91 | 9.70 | -0.21 [-0.59, +0.02] | 9.93, 9.89, 9.91 | 9.73, 9.62, 9.76 |
| topic-page | grounded | 99% | 93% | -6 [-12, -1] pts | 100%, 100%, 98% | 93%, 91%, 96% |
| topic-page | gold | 98% | 96% | -1 [-8, +5] pts | 98%, 98%, 98% | 98%, 96%, 96% |
| cross-page | score | 9.46 | 9.84 | +0.38 [+0.19, +0.60] | 9.49, 9.42, 9.47 | 9.96, 9.78, 9.78 |
| cross-page | grounded | 89% | 99% | +10 [+2, +18] pts | 96%, 84%, 87% | 100%, 96%, 100% |
| cross-page | gold | 71% | 87% | +16 [-1, +32] pts | 71%, 71%, 71% | 87%, 89%, 84% |

## Contrasts quoted in the text (score, refusals at the floor)

- B-nav - A-ret, all 100: -0.03 [-0.29, +0.18]
- A-ret - C0, all 100: +1.05 [+0.80, +1.32]
- A-full - C0, all 100: +1.28 [+1.07, +1.53]
- B-nav - C0, all 100: +1.01 [+0.72, +1.30]
- B-full - C0, all 100: +1.12 [+0.81, +1.42]
- B-full - A-full, all 100: -0.17 [-0.40, -0.01]
- B-full - A-full, topic-page: -0.24 [-0.67, +0.00]
- B-full - A-full, cross-page: -0.04 [-0.10, +0.02]
- B-full - A-full, unanswerable: -0.43 [-1.37, +0.27]
- B-full - B-nav, all 100: +0.10 [-0.04, +0.27]
- B-full - B-nav, cross-page: +0.05 [-0.02, +0.13]
- Cross-page score: A-full 9.93, A-ret 9.46
- Unanswerable score: C0 7.07, A-ret 9.77, A-full 9.77, B-nav 8.67, B-full 9.33
- Unanswerable refusal rate: C0 0%, A-ret 0%, A-full 0%, B-nav 13%, B-full 7%

## Query cost (means per question)

| Condition | Material tok. | Billed input tok. | Calls | Latency (s) | Units seen | Final-call input tok. |
|---|---|---|---|---|---|---|
| A-ret | 11,873 | 18,847 | 1.00 | 27.6 | 10.00 | 18,847 |
| B-nav | 9,515 | 19,662 | 2.31 | 24.3 | 3.16 | 13,834 |
| B-full | 71,274 | 96,031 | 1.00 | 28.3 | 21.00 | 96,031 |
| A-full | 235,292 | 338,671 | 1.00 | 47.3 | 81.00 | 338,671 |

B-nav questions at the 15,000-token cap, per run: [10, 11, 11]
