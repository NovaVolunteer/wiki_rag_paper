# Claim-level context recall

Share of reference-answer claims supported by the text the answerer actually saw (judge: gpt-5-mini; same claims for every condition). Answerable questions only.

| Context | Class | n | Mean claim recall | All claims supported | Lenient gold-in-ctx = 1 |
|---|---|---|---|---|---|
| GOLD | all | 90 | 99.0% | 96% |  |
| GOLD | topic-page | 45 | 99.3% | 96% |  |
| GOLD | cross-page | 45 | 98.7% | 96% |  |
| WIKI | all | 90 | 96.9% | 90% |  |
| WIKI | topic-page | 45 | 94.1% | 82% |  |
| WIKI | cross-page | 45 | 99.6% | 98% |  |
| k10_A-ret | all | 90 | 94.0% | 70% | 84% |
| k10_A-ret | topic-page | 45 | 97.8% | 87% | 98% |
| k10_A-ret | cross-page | 45 | 90.1% | 53% | 71% |
| k10_B-nav | all | 90 | 96.5% | 84% | 92% |
| k10_B-nav | topic-page | 45 | 94.9% | 82% | 98% |
| k10_B-nav | cross-page | 45 | 98.1% | 87% | 87% |
| k5_A-ret | all | 90 | 84.4% | 49% | 70% |
| k5_A-ret | topic-page | 45 | 91.7% | 73% | 96% |
| k5_A-ret | cross-page | 45 | 77.2% | 24% | 44% |
| k5_B-nav | all | 90 | 91.7% | 73% | 84% |
| k5_B-nav | topic-page | 45 | 92.0% | 80% | 93% |
| k5_B-nav | cross-page | 45 | 91.4% | 67% | 76% |

## Paired differences (B-nav - A-ret, mean claim recall, 95% bootstrap CI)

| Budget | Class | n | Strict: claim recall diff | Lenient: gold-in-ctx=1 diff |
|---|---|---|---|---|
| k10 | all | 90 | +2.5 pts [-0.4, +5.4] | +7.8 pts [-1.1, +16.7] |
| k10 | topic-page | 45 | -2.9 pts [-6.7, +0.2] | +0.0 pts [-6.7, +6.7] |
| k10 | cross-page | 45 | +8.0 pts [+4.2, +12.1] | +15.6 pts [+0.0, +31.1] |
| k5 | all | 90 | +7.3 pts [+1.7, +12.8] | +14.4 pts [+4.4, +24.4] |
| k5 | topic-page | 45 | +0.4 pts [-7.4, +7.7] | -2.2 pts [-11.1, +6.7] |
| k5 | cross-page | 45 | +14.2 pts [+6.5, +21.7] | +31.1 pts [+15.6, +46.7] |

## Lenient check vs strict recall

- k10_A-ret: of 76 questions the lenient check counts as fully covered, 19 (25%) are missing at least one reference claim; mean claim recall on them 95.0%.
- k10_B-nav: of 83 questions the lenient check counts as fully covered, 11 (13%) are missing at least one reference claim; mean claim recall on them 97.1%.
- k5_A-ret: of 63 questions the lenient check counts as fully covered, 26 (41%) are missing at least one reference claim; mean claim recall on them 88.6%.
- k5_B-nav: of 76 questions the lenient check counts as fully covered, 13 (17%) are missing at least one reference claim; mean claim recall on them 94.8%.
