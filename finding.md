# Punctuation, provider identity, and model discrimination

Recorded: 2026-10-20.

These notes distinguish claims in the supplied competition discussion from checks against local `train.csv` and saved LinearSVC results. The discussion's logistic-regression/LightGBM experiments were not reproduced.

## Verified punctuation patterns

The figures below are percentages of passages containing at least one occurrence of a mark, not occurrences per word. The local training set contains 2,699 passages: 150 per model except Claude Fable, which has 149.

| Model | Em dash | Curly apostrophe | Straight double quote | Opening curly double quote |
| --- | ---: | ---: | ---: | ---: |
| claude-fable-5 | 83.2% | 0.0% | 8.7% | 0.0% |
| claude-opus-4-6 | 75.3% | 0.0% | 7.3% | 0.0% |
| claude-opus-4-8 | 62.7% | 0.0% | 7.3% | 0.0% |
| claude-opus-5 | 81.3% | 0.0% | 9.3% | 0.0% |
| claude-sonnet-5 | 73.3% | 0.0% | 10.0% | 0.0% |
| gemini-3.1-pro-preview | 0.0% | 6.0% | 2.7% | 0.0% |
| gemini-3.6-flash | 0.0% | 19.3% | 2.7% | 0.0% |
| gemini-3.7-flash | 0.7% | 30.7% | 0.0% | 0.0% |
| gemini-3.8-flash | 0.0% | 24.7% | 0.7% | 2.0% |
| glm-5.3 | 82.0% | 0.0% | 9.3% | 0.0% |
| glm-5.3-flash | 79.3% | 0.0% | 12.0% | 0.0% |
| gpt-5.5 | 13.3% | 42.0% | 1.3% | 9.3% |
| gpt-5.6-luna | 36.7% | 51.3% | 0.0% | 10.7% |
| gpt-5.6-sol | 27.3% | 52.7% | 0.0% | 14.7% |
| gpt-5.6-terra | 22.7% | 46.7% | 0.0% | 8.0% |
| gpt-6-astra | 8.7% | 44.0% | 0.0% | 7.3% |
| kimi-k3 | 52.0% | 32.0% | 1.3% | 9.3% |
| qwen3.8-max | 3.3% | 28.7% | 0.0% | 0.7% |

Markers checked: em dash U+2014, curly apostrophe/right single quotation mark U+2019, straight double quote U+0022, and opening curly double quote U+201C. These checks do not cover every quotation-mark variant or distinguish apostrophes from closing single quotation marks.

- Claude and GLM overlap strongly on these markers. Punctuation alone is unlikely to resolve much of their confusion, but this table does not establish a classification ceiling.
- Gemini 3.7 Flash contains an em dash in 1/150 passages. The claim that Gemini never uses em dashes already has an exception in train.
- GPT em-dash prevalence ranges from 8.7% for Astra to 36.7% for Luna. This 28-point spread merits testing before describing sibling punctuation as flat.
- Curly apostrophe prevalence is 6.0–30.7% for Gemini versus 42.0–52.7% for GPT. Saying it appears everywhere in both families overstates the observation.
- Zero observed occurrences are properties of this sample, not guaranteed generation rules. Learn punctuation features instead of imposing hard label filters.

## Supplied discussion: reported experiments

These results are recorded as reported, not independently verified:

| Recipe | Balanced accuracy | Reported prompt-bootstrap CI | Lab accuracy | Reported within-lab share of errors |
| --- | ---: | --- | ---: | ---: |
| TF-IDF char 1–5 + word 1–2, case preserved, logistic regression | 0.345 | 0.33–0.36 | 0.58 | 55% |
| Blend adding char_wb affixes and LightGBM with about 80 typography/rhythm features | 0.372 | 0.36–0.39 | 0.61 | 58% |

The discussion describes official-train-only evaluation with StratifiedGroupKFold on `prompt_id`, five folds across three seeds, and no external data. It reports blend performance of 0.27 below 60 words and 0.46 above 160 words; GLM recalls of 0.17 and 0.19; weak first-word signals; and leading LightGBM features including comma rate, type-token ratio, word-length standard deviation, sentence-length standard deviation, capitalised-word rate, and long-word rate. The length-bucket metric and feature-importance method need explicit definitions for precise comparison.

## Numerical inconsistency in the reported error split

For the same predictions and rows, with ordinary row accuracy and a consistent provider mapping:

```text
within-lab share of errors
    = (lab accuracy - exact-model accuracy) / (1 - exact-model accuracy)
```

Exact-model correctness implies lab correctness, which gives this identity.

| Reported model score | Reported lab accuracy | Implied within-lab error share | Reported share | Lab accuracy implied by reported share |
| --- | ---: | ---: | ---: | ---: |
| 0.345 | 0.58 | 35.9% | 55% | 70.5% |
| 0.372 | 0.61 | 37.9% | 58% | 73.6% |

The reported model scores are balanced accuracy rather than ordinary accuracy. Because the local training classes are almost perfectly balanced, that distinction cannot explain the discrepancy. Different averaging, provider definitions, or evaluation subsets could invalidate this direct comparison and must be documented. Recompute the metrics from aligned OOF predictions before relying on this error decomposition.

## Evidence from our saved official-only LinearSVC runs

Source: [tuned results review](results_TunedLinearSVC/analysis/TUNED_RESULTS_REVIEW.md), [baseline summary](results_linearSVC/analysis/summary.json), and [tuned analysis summary](results_TunedLinearSVC/analysis/summary.json).

- Baseline balanced accuracy: **33.04%**. Adding the small style block at the same C=0.5 gives **36.30%**, a **3.26 percentage-point** gain.
- The selected style recipe at C=2 gives **36.45%**, a **3.41-point** gain over baseline. Most of the gain is present before retuning C.
- Provider accuracy rises from **67.21% to 68.91%**.
- Within-provider errors fall from **922 to 876**; cross-provider errors fall from **885 to 839**. Both error types improve.
- OpenAI exact-model accuracy rises from **29.3% to 35.6%**, while provider recall rises only from **76.0% to 76.8%**. Classical features therefore improve sibling discrimination in this run.
- GLM remains difficult: tuned recall is **17.3%** for GLM 5.3 and **13.3%** for GLM Flash.
- Baseline shortest-quartile accuracy is **25.6%** (36–64 words), compared with **40.6%** for the longest quartile (158–274 words). Macro recall in those buckets is **25.5%** and **39.5%**, respectively. These buckets differ from the supplied discussion's thresholds.

These are development results on saved grouped folds. Configuration selection used those folds; the estimates are not an independent holdout evaluation. The supplied discussion uses different recipes, so score differences do not isolate the effect of a particular algorithm or feature.

## Interpretation and next experiments

1. Keep typography and rhythm features: our direct style ablation supports them. Preserve raw case and punctuation during feature extraction.
2. Track absolute within-provider and cross-provider error rates alongside their shares. A rising within-provider share can occur while both error counts fall; it does not establish that sibling discrimination barely improved.
3. Report per-provider exact-model recall and sibling confusion pairs. Provider accuracy alone hides the distinction between finding the provider and choosing the correct model within it.
4. Do not infer that the remaining signal must be word choice. Syntax, formatting, sentence rhythm, and interactions remain possible sources of discrimination.
5. Evaluate performance by length bucket, with row counts, class coverage, and metric definitions. More accurate long passages do not establish a causal benefit of length without accounting for class and prompt composition.
6. Treat type-token ratio cautiously: it depends on passage length. Compare length-controlled or length-adjusted vocabulary measures before interpreting its importance as vocabulary richness.
7. Treat LightGBM feature importance as evidence about the fitted model, not causal proof of an author fingerprint. Check importance stability and grouped-CV ablations.
8. Keep prompt groups intact in validation and bootstrap prompt groups for uncertainty. Use paired resampling to compare recipes; fixed-prediction bootstrap intervals do not capture tuning selection, retraining variability, or test distribution shift.
9. The first-word claim remains unverified locally. Frequent shared openers alone do not rule out signal in the full opener distribution or its interactions.
