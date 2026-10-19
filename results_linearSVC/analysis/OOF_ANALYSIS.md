# LinearSVC OOF prediction analysis

The classifier achieves 33.04% balanced accuracy on 2,699 OOF rows across 150 unseen prompt groups. It recognizes some model families well but struggles with model versions and has substantial class-specific prediction bias.

## Validation and scope

- All 2,699 training IDs occur exactly once. Labels and prompt IDs match train.csv by ID.
- All 18 predicted labels are valid; no missing predictions were found.
- Every prompt stays in a single validation fold. Fold metrics reproduce the saved CV scores.
- Each prompt contains one response per model, except one missing claude-fable-5 response. No exact duplicate texts occur in training data.
- These checks validate the saved export and fold assignments. They do not independently prove that the executed training pipeline used those folds without leakage.
- This export contains only hard labels. Margins, top-2 ranking, calibration, and confidence distributions cannot be reconstructed.

Sources: ../oof_predictions.csv, ../fold_assignments.csv, ../../train.csv. The notebook implementation is ../../simple_linearsvc.ipynb.

## Overall results

- Correct: 892; errors: 1,807.
- Accuracy: 33.05%; balanced accuracy: 33.04%; macro F1: 31.64%.
- Mean fold balanced accuracy: 33.04%; fold sample standard deviation: 1.73% (percentage points).
- Approximate 95% prompt-bootstrap interval: 31.45% to 34.56%. This resamples 150 prompt groups 5,000 times, keeping OOF fits fixed. It measures sensitivity to held-out prompt composition, not retraining variability or hidden-test uncertainty.
- A uniform random label has expected balanced accuracy 5.56%, so the model captures useful signal.

## Class distribution

Recall is the fraction of a model's actual rows found correctly. Precision is the fraction of predictions carrying its label that are correct.

| model | true_count | predicted_count | prediction_share | recall | precision | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| claude-opus-5 | 150 | 279 | 10.3% | 68.0% | 36.6% | 47.6% |
| gpt-5.6-luna | 150 | 202 | 7.5% | 33.3% | 24.8% | 28.4% |
| gemini-3.7-flash | 150 | 199 | 7.4% | 44.7% | 33.7% | 38.4% |
| gemini-3.1-pro-preview | 150 | 199 | 7.4% | 76.7% | 57.8% | 65.9% |
| gpt-6-astra | 150 | 192 | 7.1% | 46.7% | 36.5% | 40.9% |
| kimi-k3 | 150 | 171 | 6.3% | 24.0% | 21.1% | 22.4% |
| gemini-3.6-flash | 150 | 157 | 5.8% | 43.3% | 41.4% | 42.3% |
| gpt-5.5 | 150 | 147 | 5.4% | 26.0% | 26.5% | 26.3% |
| claude-sonnet-5 | 150 | 139 | 5.2% | 28.0% | 30.2% | 29.1% |
| claude-opus-4-6 | 150 | 139 | 5.2% | 44.0% | 47.5% | 45.7% |
| gpt-5.6-terra | 150 | 138 | 5.1% | 22.7% | 24.6% | 23.6% |
| gemini-3.8-flash | 150 | 132 | 4.9% | 28.0% | 31.8% | 29.8% |
| qwen3.8-max | 150 | 127 | 4.7% | 32.0% | 37.8% | 34.7% |
| glm-5.3 | 150 | 117 | 4.3% | 18.0% | 23.1% | 20.2% |
| glm-5.3-flash | 150 | 102 | 3.8% | 13.3% | 19.6% | 15.9% |
| claude-opus-4-8 | 150 | 91 | 3.4% | 16.7% | 27.5% | 20.7% |
| gpt-5.6-sol | 150 | 87 | 3.2% | 18.0% | 31.0% | 22.8% |
| claude-fable-5 | 149 | 81 | 3.0% | 11.4% | 21.0% | 14.8% |

![Class distribution](class_distribution.png)

The five most frequent predicted labels receive 39.7% of predictions, versus about 27.8% of actual rows. The five least frequent receive 17.7%. Predicted-label entropy is 4.096 bits versus 4.170 for a uniform distribution, equivalent to 17.1 equally frequent labels. Thus the classifier uses all classes broadly, despite meaningful individual biases.

The largest excess is claude-opus-5: 279 predictions for 150 actual examples, with 177 false positives. Sources include glm-5.3 (36), claude-fable-5 (31), glm-5.3-flash (22), and claude-opus-4-8 (20). Its 68.0% recall accompanies only 36.6% precision.

gpt-5.6-luna has 202 predictions but only 50 correct. Its 24.8% precision means roughly three quarters of luna predictions belong to another model. Conversely, gpt-5.6-sol receives only 87 predictions; 37 actual sol responses go to luna, exceeding its 27 correct predictions.

gemini-3.1-pro-preview is strongest by both recall (76.7%) and F1 (65.9%), although it also receives excess predictions. claude-fable-5 is weakest (17/149 correct, 11.4% recall). The six lowest-recall classes contribute 749 errors, or 41.5% of all mistakes.

## Confusion patterns

| model | prediction | count |
| --- | --- | --- |
| gemini-3.8-flash | gemini-3.7-flash | 54 |
| gpt-5.6-sol | gpt-5.6-luna | 37 |
| gemini-3.6-flash | gemini-3.7-flash | 36 |
| glm-5.3 | claude-opus-5 | 36 |
| gemini-3.7-flash | gemini-3.8-flash | 36 |
| claude-fable-5 | claude-opus-5 | 31 |
| gpt-5.6-terra | gpt-5.6-luna | 28 |
| gpt-5.6-luna | gpt-6-astra | 28 |
| gemini-3.6-flash | gemini-3.1-pro-preview | 27 |
| gpt-5.6-sol | gpt-5.6-terra | 27 |
| glm-5.3-flash | glm-5.3 | 27 |
| gemini-3.8-flash | gemini-3.6-flash | 27 |
| gpt-5.5 | kimi-k3 | 26 |
| gpt-5.6-terra | gpt-6-astra | 25 |
| kimi-k3 | gpt-5.5 | 25 |

The largest bidirectional pair is gemini-3.7-flash versus gemini-3.8-flash: 90 errors. In particular, an actual 3.8 Flash response is more often labeled 3.7 Flash (54 rows) than correctly labeled 3.8 Flash (42 rows). gpt-5.5 and kimi-k3 are confused 51 times in total, an important cross-family failure.

![Confusion matrix](confusion_matrix.png)

## Provider families

| family | classes | true_count | predicted_count | exact_accuracy | family_recall | within_family_errors | all_errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Anthropic | 5 | 749 | 729 | 33.6% | 66.5% | 246 | 497 |
| Google | 4 | 600 | 687 | 48.2% | 95.2% | 282 | 311 |
| Moonshot | 1 | 150 | 171 | 24.0% | 24.0% | 0 | 114 |
| OpenAI | 5 | 750 | 766 | 29.3% | 76.0% | 350 | 530 |
| Qwen | 1 | 150 | 127 | 32.0% | 32.0% | 0 | 102 |
| ZAI | 2 | 300 | 219 | 15.7% | 30.3% | 44 | 253 |

Collapsing predicted and true labels to provider gives 67.21% accuracy. Of all errors, 922 (51.0%) remain within the correct provider; 885 (49.0%) cross providers. Provider matching is an easier task with unequal group sizes and should not be compared directly to 18-class accuracy.

Google is well separated as a provider: 571/600 rows stay Google, but only 289/600 have the correct model. Of its 311 exact-label errors, 282 (90.7%) remain Google. OpenAI has 570/750 provider matches but 220 exact matches. ZAI has only 91/300 provider matches and 47 exact matches: 209/300 ZAI responses leave the provider entirely. Within-provider classifiers are therefore most clearly motivated for Google; a hard provider gate could damage classes with poor family recall.

Anthropic's aggregate predicted count (729 versus 749 actual) looks close to balanced, yet opus-5 absorbs predictions from its sibling models and other providers. Family totals conceal substantial subtype bias.

## Fold, prompt, and response-length variation

| fold | rows | prompts | correct | accuracy | balanced_accuracy | family_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 540 | 30 | 185 | 34.26% | 34.26% | 67.41% |
| 2 | 540 | 30 | 182 | 33.70% | 33.70% | 68.89% |
| 3 | 540 | 30 | 183 | 33.89% | 33.89% | 67.22% |
| 4 | 539 | 30 | 180 | 33.40% | 33.35% | 64.75% |
| 5 | 540 | 30 | 162 | 30.00% | 30.00% | 67.78% |

Fold 5 is lowest at 30.0%; the other four range from 33.35% to 34.26%. The lowest fold is not explained by class-count imbalance. Qwen recall falls to 16.7% versus 35.8% over folds 1-4; glm-5.3-flash reaches only 3.3% (one correct response). With about 30 examples per class per fold, individual class estimates are noisy. Gemini Pro remains strong across all folds (70.0%-83.3% recall).

Prompt accuracy ranges from 2/18 (11.1%) to 10/18 (55.6%), with median 6/18. Predictions use on average 9.89 distinct labels per prompt despite 17-18 distinct true labels. On p142, all 18 outputs receive just four labels: qwen3.8-max (6), gpt-6-astra (5), gemini-3.7-flash (4), and claude-sonnet-5 (3). On p084, ten responses receive gpt-5.6-luna. This suggests prompt-dependent concentration; the hard labels alone cannot identify which lexical features cause it.

| quartile | rows | min_words | max_words | accuracy | macro_recall_present_classes | classes_present |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 shortest | 683 | 36 | 64 | 25.6% | 25.5% | 18 |
| Q2 | 667 | 65 | 101 | 29.7% | 29.4% | 18 |
| Q3 | 676 | 102 | 157 | 36.4% | 36.0% | 18 |
| Q4 longest | 673 | 158 | 274 | 40.6% | 39.5% | 18 |

Longest-quarter accuracy exceeds shortest-quarter accuracy by 14.9 percentage points. Macro recall within each length bucket also rises from 25.5% to 39.5%, reducing concern that the aggregate trend is solely class composition. Fourteen of 18 classes improve from shortest to longest. The pattern is observational, and prompt/topic effects remain possible.

The trend reverses for gemini-3.8-flash (40.8% shortest versus 11.5% longest) and gemini-3.6-flash (48.4% versus 34.4%). It is especially strong for gpt-6-astra (25.0% versus 67.6%). Each class-length cell has only 22-52 rows, so treat these as diagnostics rather than rules. At prompt level, mean length and accuracy have almost no rank correlation (Spearman 0.038).

![Fold, prompt, and length results](fold_prompt_length.png)

## Experiments suggested by these results

1. Save OOF decision_function scores with explicit class order, row ID, and fold ID. These enable margin, runner-up, and bias analyses. LinearSVC margins are not calibrated probabilities.
2. Test class-specific score offsets for overselected opus-5/luna and underselected sol/fable/opus-4-8. Learn offsets on nested or separate held-out prompt groups; evaluating offsets on the same OOF rows used to choose them is optimistic. Equal class weights offer little leverage because the training classes are already balanced. Do not force uniform test prediction counts.
3. Test prompt-centered features or scores, function words, punctuation, sentence shape, and length-normalized stylistic features under the same grouped evaluation. Prompt-dependent label concentration motivates these tests but does not establish that they will improve performance.
4. Test a soft Google-family specialist for the Flash variants. Retain a global score path for cases whose provider is uncertain. Separately investigate cross-provider errors for GLM and the GPT-5.5/Kimi pair.
5. Compare candidate or ensemble gains by class and short-response performance, especially the six weakest classes. A ten-percentage-point recall improvement in each of those six would add 3.33 percentage points to balanced accuracy if other recalls held fixed.
6. The one-response-per-model pattern exists in this training set. Do not impose one-of-each assignment on test prompts without confirmed test grouping and guarantees about their class composition.

Supporting CSV files retain exact counts, per-class folds, prompt metrics, and row diagnostics for follow-up analysis. The original results and notebook were left unchanged.
