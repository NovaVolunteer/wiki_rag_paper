# Claim-level context recall: alternative A-ret retrievers (k=10 / 15,000 tokens)

Judge: gpt-5.4-mini-2026-03-17 (effort medium) for every row except those marked gpt-5-mini, which are the published values from `results/context_recall`. Same claims throughout; one judging pass per context.

| Context | Class | n | Mean claim recall | All claims supported |
|---|---|---|---|---|
| A-ret | all | 90 | 89.0% | 61% |
| A-ret | topic-page | 45 | 96.3% | 84% |
| A-ret | cross-page | 45 | 81.7% | 38% |
| B-nav | all | 90 | 91.7% | 68% |
| B-nav | topic-page | 45 | 89.8% | 71% |
| B-nav | cross-page | 45 | 93.7% | 64% |
| fullembed | all | 90 | 88.8% | 60% |
| fullembed | topic-page | 45 | 96.6% | 84% |
| fullembed | cross-page | 45 | 80.9% | 36% |
| small380 | all | 90 | 94.1% | 72% |
| small380 | topic-page | 45 | 98.7% | 91% |
| small380 | cross-page | 45 | 89.4% | 53% |
| A-ret (gpt-5-mini) | all | 90 | 94.0% | 70% |
| A-ret (gpt-5-mini) | topic-page | 45 | 97.8% | 87% |
| A-ret (gpt-5-mini) | cross-page | 45 | 90.1% | 53% |
| B-nav (gpt-5-mini) | all | 90 | 96.5% | 84% |
| B-nav (gpt-5-mini) | topic-page | 45 | 94.9% | 82% |
| B-nav (gpt-5-mini) | cross-page | 45 | 98.1% | 87% |

## Paired differences (95% bootstrap CI, points)

| Contrast | Class | n | Mean claim recall | All claims supported |
|---|---|---|---|---|
| B-nav - A-ret | all | 90 | +2.7 [-1.5, +7.1] | +6.7 [-4.4, +17.8] |
| B-nav - A-ret | topic-page | 45 | -6.5 [-11.6, -2.0] | -13.3 [-26.7, +0.0] |
| B-nav - A-ret | cross-page | 45 | +12.0 [+6.0, +18.3] | +26.7 [+11.1, +44.4] |
| B-nav - fullembed | all | 90 | +3.0 [-1.9, +7.7] | +7.8 [-4.4, +20.0] |
| B-nav - fullembed | topic-page | 45 | -6.8 [-13.4, -1.3] | -13.3 [-28.9, +0.0] |
| B-nav - fullembed | cross-page | 45 | +12.7 [+6.8, +19.3] | +28.9 [+11.1, +46.7] |
| B-nav - small380 | all | 90 | -2.3 [-6.3, +1.3] | -4.4 [-16.7, +7.8] |
| B-nav - small380 | topic-page | 45 | -8.9 [-15.2, -3.7] | -20.0 [-35.6, -4.4] |
| B-nav - small380 | cross-page | 45 | +4.3 [+0.1, +8.7] | +11.1 [-6.7, +28.9] |
| fullembed - A-ret | all | 90 | -0.2 [-3.1, +2.8] | -1.1 [-11.1, +8.9] |
| fullembed - A-ret | topic-page | 45 | +0.3 [-2.8, +3.6] | +0.0 [-13.3, +13.3] |
| fullembed - A-ret | cross-page | 45 | -0.7 [-5.7, +4.5] | -2.2 [-15.6, +11.1] |
| small380 - A-ret | all | 90 | +5.1 [+2.3, +8.1] | +11.1 [+3.3, +20.0] |
| small380 - A-ret | topic-page | 45 | +2.4 [-0.4, +5.6] | +6.7 [-6.7, +20.0] |
| small380 - A-ret | cross-page | 45 | +7.7 [+3.1, +13.0] | +15.6 [+6.7, +26.7] |

## Judge agreement on the same contexts

- A-ret: gpt-5.4-mini-2026-03-17 and gpt-5-mini give the same verdict on 95.0% of 620 claims
- B-nav: gpt-5.4-mini-2026-03-17 and gpt-5-mini give the same verdict on 95.0% of 620 claims

## Retrieved material

- A-ret: mean 11,889 tokens, 10.0 chunks
- B-nav: mean 9,590 tokens, 3.2 chunks
- fullembed: mean 12,627 tokens, 10.0 chunks
- small380: mean 14,828 tokens, 40.7 chunks
