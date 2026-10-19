# Tuned LinearSVC results review

The selected model improves pooled balanced accuracy from **33.04% to 36.45%**, a **3.41 percentage-point** gain. It correctly labels **984 rather than 892** rows. The experiment evidence points to the small style-feature block as the main source of improvement.

## Export and comparison audit

All 2,699 training IDs occur once, ground-truth labels and prompt IDs match train.csv, and every prompt stays in one validation fold. The rerun baseline reproduces every original predicted label, and all saved fold assignments match the original run exactly. Predictions reconstructed from the 18 decision-score columns match the label CSV, and CSV and NPZ scores agree. All 80 candidate/fold fits report convergence. The final fit also reports convergence (73 iterations).

Sources: ../experiment_summary.csv, ../experiment_fold_metrics.csv, ../oof_predictions.csv, ../baseline_oof_predictions.csv, ../oof_decision_scores.csv/.npz, ../fold_assignments.csv, ../run_settings.json, ../final_fit.json; ../../train.csv and ../../results_linearSVC/oof_predictions.csv. Cached style matrices support the outlier audit.

These checks audit consistency of the saved exports. They do not independently prove the entire training process was leakage-free. The selected configuration used these same development folds for selection; it has not been evaluated on an independent holdout. The exported submission has only the three interactive example test rows.

## What won

Selected recipe: **C=2.0**, character **3-5 grams**, word **1-3 grams**, word weight **0.7**, style weight **0.05**. The original character and word representations remain unchanged; a lightly weighted standardized style block is added.

| name | C | word_weight | style_weight | balanced_accuracy | top2_accuracy |
| --- | --- | --- | --- | --- | --- |
| retune_style_0.05_C2 | 2.0 | 0.7 | 0.05 | 36.45% | 54.58% |
| retune_style_0.05_C8 | 8.0 | 0.7 | 0.05 | 36.34% | 54.39% |
| style_0.05 | 0.5 | 0.7 | 0.05 | 36.30% | 54.98% |
| retune_style_0.05_C0.2 | 0.2 | 0.7 | 0.05 | 36.26% | 54.91% |
| style_0.15 | 0.5 | 0.7 | 0.15 | 35.00% | 53.13% |
| retune_style_0.05_C0.05 | 0.05 | 0.7 | 0.05 | 34.67% | 53.43% |
| char_2_5 | 0.5 | 0.7 | 0.0 | 33.41% | 51.54% |
| word_1_2 | 0.5 | 0.7 | 0.0 | 33.30% | 51.17% |
| baseline_C0.2 | 0.2 | 0.7 | 0.0 | 33.11% | 51.20% |
| baseline | 0.5 | 0.7 | 0.0 | 33.04% | 50.91% |
| word_weight_1 | 0.5 | 1.0 | 0.0 | 32.82% | 51.13% |
| baseline_C2 | 2.0 | 0.7 | 0.0 | 32.23% | 49.91% |
| baseline_C0.05 | 0.05 | 0.7 | 0.0 | 32.15% | 50.94% |
| baseline_C8 | 8.0 | 0.7 | 0.0 | 32.08% | 49.46% |
| word_weight_0.3 | 0.5 | 0.3 | 0.0 | 31.93% | 49.02% |
| word_weight_0 | 0.5 | 0.0 | 0.0 | 31.82% | 47.91% |

At the same C=0.5, adding style weight 0.05 raises balanced accuracy from 33.04% to 36.30%: **+3.26 pp**. Moving that style recipe to C=2 adds only **0.15 pp**, equivalent to four extra correct rows. Thus about 96% of the net gain is already present in the direct style ablation. C=2 without style actually scores 32.23%, worse than baseline.

The style recipe has a broad C plateau: 36.26%-36.45% for C=0.2, 0.5, 2, and 8. The evidence favors adding style; it does not establish C=2 as a precisely determined optimum. Style weight 0.15 is weaker (35.00%), so more style weight is not automatically better.

Removing word features (31.82%) or reducing word weight to 0.3 (31.93%) hurts. This rejects the initial hypothesis that simply reducing word influence would improve this baseline. Character 2-5 grams (33.41%) and word 1-2 grams (33.30%) give only small gains in the tested C=0.5, no-style setting. Their combinations with style were not tested, so the results do not rule out interactions.

## Fold and paired-row evidence

| experiment | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| baseline | 34.26% | 33.70% | 33.89% | 33.35% | 30.00% |
| style_0.05 | 38.33% | 35.37% | 37.96% | 35.59% | 34.26% |
| retune_style_0.05_C2 | 38.33% | 36.67% | 37.22% | 36.52% | 33.52% |
| retune_style_0.05_C8 | 38.70% | 36.67% | 37.22% | 35.96% | 33.15% |

The selected model gains in all five folds, by roughly 2.96-4.07 pp. Fold 5 remains the lowest at 33.52%, but improves from 30.00%. Style at C=0.5 alone also improves all five folds. This is a distributed gain rather than one unusually favorable split.

The tuned model fixes 242 baseline mistakes and loses 150 baseline correct predictions, a net gain of 92. It changes 928 labels, including 536 cases where both predictions are wrong. Error count falls from 1,807 to 1,715 (5.09% relative reduction); macro F1 rises from 31.64% to 34.97%. Across prompts, 82 improve, 37 worsen, and 31 tie.

A paired bootstrap over 150 prompt groups, 10,000 resamples, gives an approximate **+2.04 to +4.78 pp** interval for the balanced-accuracy difference. It keeps the fitted OOF predictions and chosen configuration fixed. It does not account for selecting the winner among 16 configurations, retraining variability, or hidden-test distribution shift.

## Which classes improved

| model | baseline_recall | tuned_recall | recall_gain_pp | tuned_predicted_count | tuned_precision |
| --- | --- | --- | --- | --- | --- |
| qwen3.8-max | 32.0% | 48.0% | +16.00 | 161 | 44.7% |
| gpt-6-astra | 46.7% | 61.3% | +14.67 | 201 | 45.8% |
| claude-sonnet-5 | 28.0% | 35.3% | +7.33 | 149 | 35.6% |
| gemini-3.8-flash | 28.0% | 34.0% | +6.00 | 148 | 34.5% |
| gpt-5.5 | 26.0% | 32.0% | +6.00 | 155 | 31.0% |
| gpt-5.6-sol | 18.0% | 23.3% | +5.33 | 100 | 35.0% |
| gpt-5.6-luna | 33.3% | 37.3% | +4.00 | 182 | 30.8% |
| gemini-3.1-pro-preview | 76.7% | 80.7% | +4.00 | 209 | 57.9% |
| claude-opus-4-6 | 44.0% | 46.7% | +2.67 | 160 | 43.8% |
| claude-opus-4-8 | 16.7% | 18.7% | +2.00 | 94 | 29.8% |
| gpt-5.6-terra | 22.7% | 24.0% | +1.33 | 140 | 25.7% |
| gemini-3.6-flash | 43.3% | 44.0% | +0.67 | 139 | 47.5% |
| claude-fable-5 | 11.4% | 11.4% | +0.00 | 81 | 21.0% |
| glm-5.3-flash | 13.3% | 13.3% | +0.00 | 107 | 18.7% |
| kimi-k3 | 24.0% | 24.0% | +0.00 | 149 | 24.2% |
| glm-5.3 | 18.0% | 17.3% | -0.67 | 125 | 20.8% |
| claude-opus-5 | 68.0% | 65.3% | -2.67 | 238 | 41.2% |
| gemini-3.7-flash | 44.7% | 39.3% | -5.33 | 161 | 36.6% |

Twelve classes improve, three decline, and three tie. Qwen (+24 correct) and Astra (+22) contribute exactly half of the net 92-row gain. Sonnet adds 11; GPT-5.5 and Gemini 3.8 Flash add nine each. Gemini Pro remains strongest and reaches 80.7% recall.

The largest regression is Gemini 3.7 Flash, down eight correct rows. Opus-5 loses four correct rows but its precision improves from 36.6% to 41.2%, as total Opus-5 predictions fall from 279 to 238. Its F1 therefore improves despite lower recall. Fable remains at 17/149 correct, GLM Flash at 20/150, and GLM slips from 27 to 26.

![Tuning and per-class gains](tuning_and_class_gains.png)

## Provider families and remaining confusion

| family | rows | baseline_family_recall | tuned_family_recall | baseline_exact_recall | tuned_exact_recall | net_correct_gain |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 749 | 66.5% | 67.0% | 33.6% | 35.5% | 14 |
| gemini | 600 | 95.2% | 94.5% | 48.2% | 49.5% | 8 |
| glm | 300 | 30.3% | 35.7% | 15.7% | 15.3% | -1 |
| gpt | 750 | 76.0% | 76.8% | 29.3% | 35.6% | 47 |
| kimi | 150 | 24.0% | 24.0% | 24.0% | 24.0% | 0 |
| qwen | 150 | 32.0% | 48.0% | 32.0% | 48.0% | 24 |

Overall family accuracy rises from 67.21% to 68.91%. Within-provider errors fall from 922 to 876; cross-provider errors also fall by 46, from 885 to 839. The improvement therefore addresses both kinds of error.

OpenAI exact accuracy rises from 29.3% to 35.6%, while its family recall moves only from 76.0% to 76.8%. Much of its improvement is discrimination within the family. Google gains only eight correct labels, reaching 49.5% exact accuracy, and family recall slips slightly to 94.5%. Its version confusion remains substantial.

GLM family recall improves from 30.3% to 35.7%, but exact accuracy slips from 15.7% to 15.3%. More GLM responses stay GLM, while more are assigned to the wrong GLM variant: GLM-to-GLM-Flash errors rise from 17 to 31. Family improvement does not necessarily translate into the competition metric.

| actual | predicted | baseline_errors | tuned_errors | change |
| --- | --- | --- | --- | --- |
| gemini-3.8-flash | gemini-3.7-flash | 54 | 46 | -8 |
| gemini-3.7-flash | gemini-3.8-flash | 36 | 45 | 9 |
| glm-5.3 | claude-opus-5 | 36 | 32 | -4 |
| gpt-5.6-terra | gpt-5.6-luna | 28 | 31 | 3 |
| glm-5.3 | glm-5.3-flash | 17 | 31 | 14 |
| gemini-3.6-flash | gemini-3.7-flash | 36 | 31 | -5 |
| glm-5.3-flash | glm-5.3 | 27 | 30 | 3 |
| gpt-5.6-sol | gpt-5.6-luna | 37 | 30 | -7 |
| gemini-3.6-flash | gemini-3.1-pro-preview | 27 | 29 | 2 |
| claude-fable-5 | claude-opus-5 | 31 | 27 | -4 |
| gpt-5.6-luna | gpt-6-astra | 28 | 26 | -2 |
| gemini-3.8-flash | gemini-3.6-flash | 27 | 26 | -1 |

Gemini 3.7/3.8 Flash bidirectional confusion is **91 rows**, compared with **90** before tuning: it has effectively not improved. The shift redistributes errors between the two labels. GLM 5.3 to Opus-5 remains common (32 rows), as do Terra-to-Luna (31) and Sol-to-Luna (30).

Distribution bias is reduced but persists: Opus-5 predictions fall 279 to 238, Luna 202 to 182, and Sol rises 87 to 100. Fable stays at 81. Total variation between actual and predicted class frequencies falls from 12.93% to 9.89%; this measures frequency mismatch, not classification accuracy. Distinct predicted labels per prompt rise only from 9.89 to 10.15.

## What the margins reveal

Top-1 accuracy is 36.46%, top-2 is **54.58%**, top-3 **65.73%**, and top-5 **79.81%**. The true label is runner-up in **489** of the 1,715 mistakes (28.5%). These are ranking opportunities, not accuracy achievable by automatically taking the second label.

| model | rows | top1 | top2 | top3 | median_true_rank | runner_up_rescues |
| --- | --- | --- | --- | --- | --- | --- |
| claude-fable-5 | 149 | 11.4% | 22.1% | 34.2% | 5.0 | 16 |
| claude-opus-4-6 | 150 | 46.7% | 62.7% | 72.7% | 2.0 | 24 |
| claude-opus-4-8 | 150 | 18.7% | 36.7% | 47.3% | 4.0 | 27 |
| claude-opus-5 | 150 | 65.3% | 75.3% | 82.0% | 1.0 | 15 |
| claude-sonnet-5 | 150 | 35.3% | 54.7% | 64.7% | 2.0 | 29 |
| gemini-3.1-pro-preview | 150 | 80.7% | 89.3% | 93.3% | 1.0 | 13 |
| gemini-3.6-flash | 150 | 44.0% | 61.3% | 78.7% | 2.0 | 26 |
| gemini-3.7-flash | 150 | 39.3% | 67.3% | 80.7% | 2.0 | 42 |
| gemini-3.8-flash | 150 | 34.0% | 66.0% | 80.7% | 2.0 | 48 |
| glm-5.3 | 150 | 17.3% | 32.0% | 46.7% | 4.0 | 22 |
| glm-5.3-flash | 150 | 13.3% | 26.0% | 44.0% | 4.0 | 19 |
| gpt-5.5 | 150 | 32.0% | 53.3% | 70.7% | 2.0 | 32 |
| gpt-5.6-luna | 150 | 37.3% | 53.3% | 64.0% | 2.0 | 24 |
| gpt-5.6-sol | 150 | 23.3% | 40.7% | 54.0% | 3.0 | 26 |
| gpt-5.6-terra | 150 | 24.0% | 46.0% | 54.7% | 3.0 | 33 |
| gpt-6-astra | 150 | 61.3% | 82.0% | 87.3% | 1.0 | 31 |
| kimi-k3 | 150 | 24.0% | 46.7% | 54.0% | 3.0 | 34 |
| qwen3.8-max | 150 | 48.0% | 66.7% | 73.3% | 2.0 | 28 |

Gemini 3.8 Flash has 34.0% top-1 versus 66.0% top-2; 3.7 Flash has 39.3% versus 67.3%. Their correct labels are often near the top, motivating a targeted version discriminator. In contrast, Fable reaches only 22.1% top-2 and has median true rank 5. Its weakness is broader than a close decision boundary.

Winning-gap quartiles have accuracies 23.6%, 29.9%, 35.9%, and 56.4%. Larger gaps are associated with better predictions, but even the largest-gap quartile is frequently wrong. SVC margins are uncalibrated and cannot be interpreted as probabilities.

## Important follow-up: extreme scaling of rare style features

The cached fold matrices expose extreme standardized values for rare punctuation:

- Row `df3804a2b27c`, actual/predicted Luna: backslash density scales to **1,206.1**, then **60.3** after the 0.05 block weight; winning margin **32.96**.
- Row `31d984e087bb`, actual Terra but predicted Luna: backslash density scales to **691.2**, then **34.6** after the block weight; winning margin **18.92**.
- Row `61d107cbe080`, actual/predicted Luna: backslash density scales to **346.4**, then **17.3** after weighting.

These are responses containing LaTeX notation. Parenthesis densities are also extreme. Because each TF-IDF block has unit row norm before weighting, these individual style values can dwarf the text blocks. The saved classifier coefficients are unavailable, so this analysis does not isolate each feature's exact contribution to the margins. Nevertheless, the scale mismatch is directly observed and is a concrete robustness concern in an otherwise useful feature block.

## Next experiments, in priority order

1. Preserve the current winner as the reference. Test bounded standardized style values, such as clipping at +/-5 or +/-10, applied identically to training and validation/test transforms. Compare overall, per-class, and rare-format performance. These are proposed experiments, not verified improvements.
2. Ablate punctuation/formatting, function words, sentence shape, and length/diversity as separate style groups. The combined block works; the present sweep does not identify which subgroups drive its generalizable gain.
3. Focus a soft Google specialist or pairwise discriminator on Gemini 3.7/3.8 Flash, retaining the global path and evaluating the full 18-class system. Its top-2 evidence is much stronger than Fable's.
4. Investigate Fable and GLM with additional representations. Their low top-2 recall makes small score offsets alone an incomplete approach.
5. Keep word features at weight 0.7 as the working reference. Defer a large C search: the useful style recipe already has a broad plateau. Combined style/character-range experiments remain untested.
6. Use separate prompt groups or nested evaluation before trusting improvements from repeated margin/offset tuning on these same OOF predictions.

Longer texts remain easier: accuracy by ascending length quarter is 28.0%, 34.0%, 38.2%, and 45.8%, versus 25.6%, 29.7%, 36.4%, and 40.6% before tuning. Every bucket improves, with the longest adding 35 correct labels. The short-text gap remains.

The original notebook and pulled results were left unchanged. Supporting CSV files in this analysis folder retain the paired class, family, prompt, score-rank, margin, and outlier diagnostics.
