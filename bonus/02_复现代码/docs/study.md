# Reward design for visual defect detection

[Repository overview](../README.md) · [Reproduction guide](reproduction.md)

## Task and split

Each prompt contains a normal reference image, a query image from the same category and a binary question. Option A denotes a defect and B denotes a normal part. The generic chain-of-thought (CoT) adapter generates a short explanation followed by a final answer.

The upstream split provides 888 normal and 167 defective training queries. Repeating each defective query three times gives 1,389 SFT records. The GRPO pool uses unique queries, with eight per category and label for a total of 96. References come from normal training images. The 291 held-out queries share no byte-identical images with the training queries according to the recorded SHA-256 check.

## Rewards

The **combined** reward assigns −1.2 to an unparseable answer, −1 to an incorrect answer and +1 to a correct answer. A correct answer in the expected format earns another 0.1. For CoT, the format check requires at least four words before the canonical final answer. This check does not assess whether the explanation is true.

The **grounded** reward adds 0.25 when a correctly detected defect has one recognized grid location matching the SFT training target. Equivalent terms such as “left-center” and “middle-left” are normalized. The target is available only to the scoring function. The rule measures agreement with a text label. It does not measure pixel-level localization accuracy.

For each query the policy samples four responses. The logged advantage subtracts the group mean reward and divides by the sample standard deviation plus 0.0001. A uniform reward increase cancels under centering. Four identical wrong decisions can therefore yield zero advantage. We set the KL coefficient to zero and use one policy iteration per group.

## Preliminary experiments

The initial 8-step pilot used 24 images, two normal and two defective per category. In the earlier three-adapter pilot, macro balanced accuracy stayed at 87.50% for direct answers, 79.17% for generic CoT and 70.83% for prior-informed CoT. Both CoT policies corrected one false alarm and introduced one missed defect. On fixed generic CoT outputs, replaying the location reward increased the number of groups with unequal scores from two to three. Replay did not update the policy.

The T4 pilot used generic CoT. Both reward functions produced one nonzero-gradient step out of eight. All three policies scored 79.17% with three misses and two false alarms. In each of the four defective training groups, all four responses received the same location increment.

### Temperature ablation

Both training-only runs used the location reward, the same initial adapter, seed and sequence of 24 queries. All 96 responses per run were parseable.

| Temperature | Groups with distinct texts | Groups with both decisions | Nonzero-gradient steps | Groups entirely incorrect |
|---:|---:|---:|---:|---:|
| 1.2 | 7 | 6 | 6 | 1 |
| 1.4 | 11 | 6 | 6 | 2 |

Higher temperature produced more variation in phrasing. Neither setting increased the number of groups with different decisions relative to the other. Only steps 9, 12 and 16 had nonzero gradients in both runs. The apparent change from 1/8 in the pilot to 6/24 in the longer run cannot be attributed to temperature alone.

## Direct answers and generic CoT

The direct adapter emits a single option without an explanation. Its reward uses answer correctness and format. Without location text, adding the location term would produce identical scores. We verified the same sequence of 96 training queries and the same 291 evaluation IDs in both formats. Each run used seed 42, temperature 1.2, four samples per query, learning rate 5e-6, NF4 and 512 × 512 inputs. Training and evaluation completion limits were 12 and 128 tokens for Direct, 128 and 256 for CoT. Prompts and initial adapters differ across formats. Compare each policy with its own SFT baseline.

Direct improved from 269 to 272 correct decisions (92.44% to 93.47% overall accuracy). Its macro balanced accuracy increased by 1.19 percentage points, while generic CoT decreased by 2.39 points. Direct corrected three misses and two false alarms, and introduced two new false alarms. All other 284 decisions stayed unchanged. An exact two-sided McNemar test on Direct correctness gave p = 0.453125. The sample provides limited evidence for a change in overall accuracy.

| Category | Direct SFT balanced accuracy | Direct GRPO balanced accuracy | Misses | False alarms |
|---|---:|---:|---:|---:|
| Black bracket | 87.91% | 90.54% | 4 → 3 | 1 → 1 |
| Brown bracket | 75.64% | 78.48% | 7 → 5 | 4 → 5 |
| White bracket | 85.83% | 87.50% | 3 → 3 | 1 → 0 |
| Connector | 98.33% | 98.33% | 0 → 0 | 1 → 1 |
| Metal plate | 100.00% | 100.00% | 0 → 0 | 0 → 0 |
| Tubes | 98.21% | 98.21% | 1 → 1 | 0 → 0 |

Direct had nine nonzero-gradient steps. Excluding the 24 pilot images, its macro balanced accuracy rose from 91.85% to 93.17%. The upstream historical Direct score used a separate evaluation setup. Here the paired baseline is the freshly evaluated Direct adapter.

## Generic CoT reward comparison

Both policies started from the generic CoT SFT adapter and used identical training order, preprocessing and greedy evaluation. The two pre-training prediction files were identical. We verified all 768 sampled rewards against the training annotations and checked the logged reward means and standard deviations.

Macro balanced accuracy averages sensitivity and specificity within each category, then averages the six category scores equally. Macro recall and macro F1 also weight categories equally. Overall accuracy weights each image equally. Invalid answers count as errors in the true class.

| Category | Images | SFT balanced accuracy | Both GRPO policies | Misses, SFT → GRPO | False alarms, SFT → GRPO |
|---|---:|---:|---:|---:|---:|
| Black bracket | 51 | 85.28% | 86.84% | 5 → 5 | 1 → 0 |
| Brown bracket | 47 | 50.92% | 50.00% | 19 → 21 | 2 → 0 |
| White bracket | 42 | 81.67% | 75.00% | 4 → 6 | 1 → 0 |
| Connector | 36 | 98.33% | 90.00% | 0 → 1 | 1 → 1 |
| Metal plate | 55 | 100.00% | 100.00% | 0 → 0 | 0 → 0 |
| Tubes | 60 | 96.43% | 96.43% | 2 → 2 | 0 → 0 |

All nine changed decisions shifted from defective to normal. SFT classified 256/291 images correctly (87.97%), compared with 255/291 (87.63%) for either GRPO policy. An exact two-sided McNemar test on paired correctness gave p = 1.00 (four corrections and five regressions). This test does not establish equivalence or test the macro metrics.

Both GRPO policies missed all 21 defective brown brackets. SFT already missed 19. Two additional white-bracket paint defects and one connector mismatch account for the other new misses.

### Training signal and generated explanations

Both runs produced mixed A/B decisions in 13 groups. The location reward also separated four correct detections within each of seven groups at steps 32, 34, 39, 41, 65, 92 and 94. This raised the observed count of nonzero-gradient steps from 13 to 20. The first such group occurred after the 24-step diagnostic window. The two policies can generate different trajectories as training proceeds.

The final GRPO policies differed in wording on 15 images and in normalized location terms on nine. Their binary decisions agreed on all 291. All three policies achieved 100% format compliance. The evaluation logs contain no pixel masks, so the direction of any localization change remains unknown.

## Scope of inference

For generic CoT, the 24 pilot images are part of the full holdout. Excluding them leaves 267 images, on which macro balanced accuracy changed from 86.08% to 82.81%, misses from 27 to 31 and false alarms from three to zero. This sensitivity analysis uses a subset of the same split. Each response format uses one adapter and one seed, limiting generalization. Further model selection should use a separate validation split.
