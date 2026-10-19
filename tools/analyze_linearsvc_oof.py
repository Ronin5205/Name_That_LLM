"""Analyze saved hard-label OOF predictions without retraining the model."""
from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results_linearSVC"
OUT = SRC / "analysis"
OUT.mkdir(exist_ok=True)

def family(label):
    return next(v for k, v in [("claude", "Anthropic"), ("gemini", "Google"),
        ("gpt", "OpenAI"), ("glm", "ZAI"), ("qwen", "Qwen"),
        ("kimi", "Moonshot")] if label.startswith(k))

def metrics(frame):
    cm = pd.crosstab(frame.model, frame.prediction).reindex(index=labels, columns=labels, fill_value=0)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = pd.Series(np.diag(cm), index=labels)
    result = pd.DataFrame({"true_count": support, "predicted_count": predicted, "correct": tp})
    result["false_positive"] = predicted - tp
    result["false_negative"] = support - tp
    result["prediction_share"] = predicted / len(frame)
    result["prediction_to_true_ratio"] = predicted / support
    result["recall"] = tp / support
    result["precision"] = tp / predicted.replace(0, np.nan)
    result["f1"] = 2 * tp / (support + predicted)
    result.index.name = "model"
    return cm, result

train = pd.read_csv(ROOT / "train.csv", dtype={"id": str})
oof = pd.read_csv(SRC / "oof_predictions.csv", dtype={"id": str})
folds = pd.read_csv(SRC / "fold_assignments.csv", dtype={"id": str})
labels = sorted(train.model.unique(), key=lambda x: (family(x), x))
assert train.id.is_unique and oof.id.is_unique and folds.id.is_unique
assert set(train.id) == set(oof.id) == set(folds.id)
assert oof.notna().all().all() and set(oof.prediction) <= set(labels)
df = oof.merge(train, on="id", validate="one_to_one", suffixes=("", "_train"))
assert (df.model == df.model_train).all() and (df.prompt_id == df.prompt_id_train).all()
df = df.drop(columns=["model_train", "prompt_id_train"])
df = df.merge(folds, on="id", validate="one_to_one", suffixes=("", "_fold"))
assert (df.model == df.model_fold).all() and (df.prompt_id == df.prompt_id_fold).all()
df = df.drop(columns=["model_fold", "prompt_id_fold"])
assert df.groupby("prompt_id").fold.nunique().eq(1).all()
assert not df.duplicated(["prompt_id", "model"]).any()
df["correct"] = df.model.eq(df.prediction)
df["family"] = df.model.map(family)
df["predicted_family"] = df.prediction.map(family)
df["family_correct"] = df.family.eq(df.predicted_family)
df["words"] = df.text.str.split().str.len()
df["characters"] = df.text.str.len()
cm, classes = metrics(df)
classes["family"] = classes.index.map(family)
classes["median_words"] = df.groupby("model").words.median()
classes["within_family_wrong"] = df.assign(flag=df.family_correct & ~df.correct).groupby("model").flag.sum()
classes["outside_family_wrong"] = df.assign(flag=~df.family_correct).groupby("model").flag.sum()
classes.to_csv(OUT / "class_distribution.csv")
cm.to_csv(OUT / "confusion_counts.csv")
cm.div(cm.sum(axis=1), axis=0).to_csv(OUT / "confusion_recall_normalized.csv")

wrong = df.loc[~df.correct]
confusions = wrong.groupby(["model", "prediction"]).size().rename("count").reset_index()
confusions["true_class_share"] = confusions["count"] / confusions.model.map(classes.true_count)
confusions["all_error_share"] = confusions["count"] / len(wrong)
confusions = confusions.sort_values("count", ascending=False)
confusions.to_csv(OUT / "confusion_pairs.csv", index=False)
pair_rows = []
for i, a in enumerate(labels):
    for b in labels[i+1:]:
        pair_rows.append({"class_a": a, "class_b": b, "a_to_b": int(cm.loc[a,b]),
            "b_to_a": int(cm.loc[b,a]), "total_errors": int(cm.loc[a,b] + cm.loc[b,a])})
pairs = pd.DataFrame(pair_rows).sort_values("total_errors", ascending=False)
pairs.to_csv(OUT / "bidirectional_confusions.csv", index=False)

fold_rows = []
class_fold = []
for fold, part in df.groupby("fold"):
    _, fm = metrics(part)
    fold_rows.append({"fold": int(fold), "rows": len(part), "prompts": part.prompt_id.nunique(),
        "correct": int(part.correct.sum()), "accuracy": float(part.correct.mean()),
        "balanced_accuracy": float(fm.recall.mean()), "family_accuracy": float(part.family_correct.mean())})
    class_fold.append(fm.recall.rename(f"fold_{fold}"))
fold_table = pd.DataFrame(fold_rows)
saved = pd.read_csv(SRC / "cv_scores.csv")
assert np.allclose(fold_table.balanced_accuracy, saved.balanced_accuracy, atol=1e-12)
fold_table.to_csv(OUT / "fold_metrics.csv", index=False)
class_fold = pd.concat(class_fold, axis=1)
class_fold.to_csv(OUT / "class_recall_by_fold.csv")

family_cm = pd.crosstab(df.family, df.predicted_family)
family_cm.to_csv(OUT / "family_confusion_counts.csv")
family_rows = []
for fam, part in df.groupby("family"):
    fam_wrong = part.loc[~part.correct]
    family_rows.append({"family": fam, "classes": part.model.nunique(), "true_count": len(part),
        "predicted_count": int(df.predicted_family.eq(fam).sum()),
        "exact_accuracy": float(part.correct.mean()), "family_recall": float(part.family_correct.mean()),
        "within_family_errors": int(fam_wrong.family_correct.sum()),
        "all_errors": len(fam_wrong)})
family_table = pd.DataFrame(family_rows)
family_table.to_csv(OUT / "family_metrics.csv", index=False)

prompts = df.groupby("prompt_id").agg(rows=("id", "size"), fold=("fold", "first"),
    correct=("correct", "sum"), accuracy=("correct", "mean"),
    unique_predictions=("prediction", "nunique"), mean_words=("words", "mean"))
prompts["largest_predicted_class"] = df.groupby("prompt_id").prediction.agg(lambda s: s.value_counts().index[0])
prompts["largest_predicted_class_count"] = df.groupby("prompt_id").prediction.agg(lambda s: s.value_counts().iloc[0])
prompts.sort_values("accuracy").to_csv(OUT / "prompt_metrics.csv")

df["length_quartile"] = pd.qcut(df.words, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
length_rows = []
for bucket, part in df.groupby("length_quartile", observed=True):
    _, lm = metrics(part)
    length_rows.append({"quartile": str(bucket), "rows": len(part), "min_words": int(part.words.min()),
        "max_words": int(part.words.max()), "accuracy": float(part.correct.mean()),
        "macro_recall_present_classes": float(lm.recall.mean()), "classes_present": part.model.nunique()})
length_table = pd.DataFrame(length_rows)
length_table.to_csv(OUT / "length_metrics.csv", index=False)
df.groupby(["model", "length_quartile"], observed=True).agg(rows=("id", "size"), recall=("correct", "mean")).to_csv(OUT / "class_length_metrics.csv")
df.drop(columns=["text"]).to_csv(OUT / "row_diagnostics.csv", index=False)

# Bootstrap prompt groups, keeping every response from a sampled prompt together.
# Fixed OOF fits: this quantifies held-out prompt composition, not training-run variability.
prompt_class_n = pd.crosstab(df.prompt_id, df.model).reindex(columns=labels, fill_value=0).to_numpy()
prompt_class_tp = pd.crosstab(df.loc[df.correct, "prompt_id"], df.loc[df.correct, "model"]).reindex(
    index=sorted(df.prompt_id.unique()), columns=labels, fill_value=0).to_numpy()
rng = np.random.default_rng(42)
boot = []
for _ in range(5000):
    idx = rng.integers(0, len(prompts), len(prompts))
    boot.append(np.mean(prompt_class_tp[idx].sum(axis=0) / prompt_class_n[idx].sum(axis=0)))
pred_p = classes.prediction_share.to_numpy()
entropy = float(-np.sum(pred_p[pred_p > 0] * np.log2(pred_p[pred_p > 0])))
summary = {"rows": len(df), "classes": len(labels), "prompts": len(prompts),
    "correct": int(df.correct.sum()), "errors": len(wrong), "accuracy": float(df.correct.mean()),
    "balanced_accuracy": float(classes.recall.mean()), "macro_f1": float(classes.f1.mean()),
    "mean_fold_balanced_accuracy": float(fold_table.balanced_accuracy.mean()),
    "fold_score_std_sample": float(fold_table.balanced_accuracy.std()),
    "prompt_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
    "prediction_entropy_bits": entropy, "maximum_entropy_bits": float(np.log2(len(labels))),
    "entropy_effective_classes": float(2 ** entropy),
    "family_accuracy": float(df.family_correct.mean()),
    "family_random_baseline_using_true_priors": float((df.family.value_counts(normalize=True) ** 2).sum()),
    "within_family_errors": int(wrong.family_correct.sum()),
    "cross_family_errors": int((~wrong.family_correct).sum()),
    "top5_prediction_share": float(classes.prediction_share.nlargest(5).sum()),
    "bottom5_prediction_share": float(classes.prediction_share.nsmallest(5).sum()),
    "distribution_total_variation": float(np.abs(classes.prediction_share - classes.true_count / len(df)).sum() / 2),
    "duplicate_exact_text_rows": int(train.text.duplicated(keep=False).sum()),
    "duplicate_exact_text_across_prompts": int(train.groupby("text").prompt_id.nunique().gt(1).sum()),
    "prompt_accuracy_quantiles": prompts.accuracy.quantile([0,.1,.25,.5,.75,.9,1]).to_dict(),
    "prompt_unique_predictions_mean": float(prompts.unique_predictions.mean()),
    "prompt_unique_predictions_range": [int(prompts.unique_predictions.min()),int(prompts.unique_predictions.max())],
    "prompt_largest_predicted_class_max": int(prompts.largest_predicted_class_count.max()),
    "prompt_length_accuracy_spearman": float(prompts[["mean_words", "accuracy"]].corr(method="spearman").iloc[0,1]),
    "class_length_recall_spearman": float(classes[["median_words", "recall"]].corr(method="spearman").iloc[0,1]),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

def markdown_table(table):
    """Small dependency-free Markdown table for the saved analysis report."""
    cols = list(table.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False, name=None))
    return "\n".join(lines)

display = classes.sort_values("predicted_count", ascending=False).reset_index()
display = display[["model", "true_count", "predicted_count", "prediction_share", "recall", "precision", "f1"]]
for col in ["prediction_share", "recall", "precision", "f1"]:
    display[col] = display[col].map(lambda value: f"{value:.1%}")
report = f"""# LinearSVC OOF prediction analysis

The classifier achieves {summary['balanced_accuracy']:.2%} balanced accuracy on {len(df):,} OOF rows across 150 unseen prompt groups. It recognizes some model families well but struggles with model versions and has substantial class-specific prediction bias.

## Validation and scope

- All {len(df):,} training IDs occur exactly once. Labels and prompt IDs match train.csv by ID.
- All 18 predicted labels are valid; no missing predictions were found.
- Every prompt stays in a single validation fold. Fold metrics reproduce the saved CV scores.
- Each prompt contains one response per model, except one missing claude-fable-5 response. No exact duplicate texts occur in training data.
- These checks validate the saved export and fold assignments. They do not independently prove that the executed training pipeline used those folds without leakage.
- This export contains only hard labels. Margins, top-2 ranking, calibration, and confidence distributions cannot be reconstructed.

Sources: ../oof_predictions.csv, ../fold_assignments.csv, ../../train.csv. The notebook implementation is ../../simple_linearsvc.ipynb.

## Overall results

- Correct: {summary['correct']:,}; errors: {summary['errors']:,}.
- Accuracy: {summary['accuracy']:.2%}; balanced accuracy: {summary['balanced_accuracy']:.2%}; macro F1: {summary['macro_f1']:.2%}.
- Mean fold balanced accuracy: {summary['mean_fold_balanced_accuracy']:.2%}; fold sample standard deviation: {summary['fold_score_std_sample']:.2%} (percentage points).
- Approximate 95% prompt-bootstrap interval: {summary['prompt_bootstrap_95ci'][0]:.2%} to {summary['prompt_bootstrap_95ci'][1]:.2%}. This resamples 150 prompt groups 5,000 times, keeping OOF fits fixed. It measures sensitivity to held-out prompt composition, not retraining variability or hidden-test uncertainty.
- A uniform random label has expected balanced accuracy 5.56%, so the model captures useful signal.

## Class distribution

Recall is the fraction of a model's actual rows found correctly. Precision is the fraction of predictions carrying its label that are correct.

{markdown_table(display)}

![Class distribution](class_distribution.png)

The five most frequent predicted labels receive {summary['top5_prediction_share']:.1%} of predictions, versus about 27.8% of actual rows. The five least frequent receive {summary['bottom5_prediction_share']:.1%}. Predicted-label entropy is {entropy:.3f} bits versus {np.log2(len(labels)):.3f} for a uniform distribution, equivalent to {2**entropy:.1f} equally frequent labels. Thus the classifier uses all classes broadly, despite meaningful individual biases.

The largest excess is claude-opus-5: 279 predictions for 150 actual examples, with 177 false positives. Sources include glm-5.3 (36), claude-fable-5 (31), glm-5.3-flash (22), and claude-opus-4-8 (20). Its 68.0% recall accompanies only 36.6% precision.

gpt-5.6-luna has 202 predictions but only 50 correct. Its 24.8% precision means roughly three quarters of luna predictions belong to another model. Conversely, gpt-5.6-sol receives only 87 predictions; 37 actual sol responses go to luna, exceeding its 27 correct predictions.

gemini-3.1-pro-preview is strongest by both recall (76.7%) and F1 (65.9%), although it also receives excess predictions. claude-fable-5 is weakest (17/149 correct, 11.4% recall). The six lowest-recall classes contribute 749 errors, or 41.5% of all mistakes.

## Confusion patterns

{markdown_table(confusions.head(15)[['model','prediction','count']])}

The largest bidirectional pair is gemini-3.7-flash versus gemini-3.8-flash: 90 errors. In particular, an actual 3.8 Flash response is more often labeled 3.7 Flash (54 rows) than correctly labeled 3.8 Flash (42 rows). gpt-5.5 and kimi-k3 are confused 51 times in total, an important cross-family failure.

![Confusion matrix](confusion_matrix.png)

## Provider families

{markdown_table(family_table.assign(exact_accuracy=family_table.exact_accuracy.map(lambda x:f'{x:.1%}'), family_recall=family_table.family_recall.map(lambda x:f'{x:.1%}')))}

Collapsing predicted and true labels to provider gives {summary['family_accuracy']:.2%} accuracy. Of all errors, 922 (51.0%) remain within the correct provider; 885 (49.0%) cross providers. Provider matching is an easier task with unequal group sizes and should not be compared directly to 18-class accuracy.

Google is well separated as a provider: 571/600 rows stay Google, but only 289/600 have the correct model. Of its 311 exact-label errors, 282 (90.7%) remain Google. OpenAI has 570/750 provider matches but 220 exact matches. ZAI has only 91/300 provider matches and 47 exact matches: 209/300 ZAI responses leave the provider entirely. Within-provider classifiers are therefore most clearly motivated for Google; a hard provider gate could damage classes with poor family recall.

Anthropic's aggregate predicted count (729 versus 749 actual) looks close to balanced, yet opus-5 absorbs predictions from its sibling models and other providers. Family totals conceal substantial subtype bias.

## Fold, prompt, and response-length variation

{markdown_table(fold_table.assign(accuracy=fold_table.accuracy.map(lambda x:f'{x:.2%}'), balanced_accuracy=fold_table.balanced_accuracy.map(lambda x:f'{x:.2%}'),family_accuracy=fold_table.family_accuracy.map(lambda x:f'{x:.2%}')))}

Fold 5 is lowest at 30.0%; the other four range from 33.35% to 34.26%. The lowest fold is not explained by class-count imbalance. Qwen recall falls to 16.7% versus 35.8% over folds 1-4; glm-5.3-flash reaches only 3.3% (one correct response). With about 30 examples per class per fold, individual class estimates are noisy. Gemini Pro remains strong across all folds (70.0%-83.3% recall).

Prompt accuracy ranges from 2/18 (11.1%) to 10/18 (55.6%), with median 6/18. Predictions use on average 9.89 distinct labels per prompt despite 17-18 distinct true labels. On p142, all 18 outputs receive just four labels: qwen3.8-max (6), gpt-6-astra (5), gemini-3.7-flash (4), and claude-sonnet-5 (3). On p084, ten responses receive gpt-5.6-luna. This suggests prompt-dependent concentration; the hard labels alone cannot identify which lexical features cause it.

{markdown_table(length_table.assign(accuracy=length_table.accuracy.map(lambda x:f'{x:.1%}'),macro_recall_present_classes=length_table.macro_recall_present_classes.map(lambda x:f'{x:.1%}')))}

Longest-quarter accuracy exceeds shortest-quarter accuracy by 14.9 percentage points. Macro recall within each length bucket also rises from 25.5% to 39.5%, reducing concern that the aggregate trend is solely class composition. Fourteen of 18 classes improve from shortest to longest. The pattern is observational, and prompt/topic effects remain possible.

The trend reverses for gemini-3.8-flash (40.8% shortest versus 11.5% longest) and gemini-3.6-flash (48.4% versus 34.4%). It is especially strong for gpt-6-astra (25.0% versus 67.6%). Each class-length cell has only 22-52 rows, so treat these as diagnostics rather than rules. At prompt level, mean length and accuracy have almost no rank correlation (Spearman {summary['prompt_length_accuracy_spearman']:.3f}).

![Fold, prompt, and length results](fold_prompt_length.png)

## Experiments suggested by these results

1. Save OOF decision_function scores with explicit class order, row ID, and fold ID. These enable margin, runner-up, and bias analyses. LinearSVC margins are not calibrated probabilities.
2. Test class-specific score offsets for overselected opus-5/luna and underselected sol/fable/opus-4-8. Learn offsets on nested or separate held-out prompt groups; evaluating offsets on the same OOF rows used to choose them is optimistic. Equal class weights offer little leverage because the training classes are already balanced. Do not force uniform test prediction counts.
3. Test prompt-centered features or scores, function words, punctuation, sentence shape, and length-normalized stylistic features under the same grouped evaluation. Prompt-dependent label concentration motivates these tests but does not establish that they will improve performance.
4. Test a soft Google-family specialist for the Flash variants. Retain a global score path for cases whose provider is uncertain. Separately investigate cross-provider errors for GLM and the GPT-5.5/Kimi pair.
5. Compare candidate or ensemble gains by class and short-response performance, especially the six weakest classes. A ten-percentage-point recall improvement in each of those six would add 3.33 percentage points to balanced accuracy if other recalls held fixed.
6. The one-response-per-model pattern exists in this training set. Do not impose one-of-each assignment on test prompts without confirmed test grouping and guarantees about their class composition.

Supporting CSV files retain exact counts, per-class folds, prompt metrics, and row diagnostics for follow-up analysis. The original results and notebook were left unchanged.
"""
(OUT / "OOF_ANALYSIS.md").write_text(report, encoding="utf-8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
ordered = classes.sort_values("predicted_count")
fig, axes = plt.subplots(1, 2, figsize=(16, 9), layout="constrained")
y = np.arange(len(ordered))
axes[0].barh(y-.18, ordered.true_count, .36, label="Actual", color="#cbd5e1")
axes[0].barh(y+.18, ordered.predicted_count, .36, label="Predicted", color="#2563eb")
axes[0].set(yticks=y, yticklabels=ordered.index, xlabel="OOF rows", title="Actual versus predicted class distribution")
axes[0].legend()
axes[1].barh(y-.18, ordered.recall*100, .36, label="Recall", color="#0f766e")
axes[1].barh(y+.18, ordered.precision*100, .36, label="Precision", color="#ea580c")
axes[1].set(yticks=y, yticklabels=ordered.index, xlabel="Percent", title="Class recall and precision", xlim=(0,100))
axes[1].legend()
fig.suptitle(f"LinearSVC: {len(df):,} out-of-fold predictions, balanced accuracy {summary['balanced_accuracy']:.2%}", fontsize=15)
fig.savefig(OUT / "class_distribution.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(15,13), layout="constrained")
norm = cm.div(cm.sum(axis=1),axis=0)*100
im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=80)
for i in range(len(labels)):
    for j in range(len(labels)):
        count = cm.iloc[i,j]
        if count:
            ax.text(j,i,str(count),ha="center",va="center",fontsize=8,color="white" if norm.iloc[i,j]>40 else "#172554")
ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
    xlabel="Predicted model", ylabel="Actual model", title="OOF confusion matrix: numbers are row counts, color is actual-class percent")
plt.setp(ax.get_xticklabels(),rotation=60,ha="right",rotation_mode="anchor")
fig.colorbar(im,ax=ax,shrink=.65,label="Percent of actual class")
fig.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1,3,figsize=(17,5),layout="constrained")
axes[0].bar(fold_table.fold,fold_table.balanced_accuracy*100,color="#2563eb")
axes[0].set(xlabel="Fold",ylabel="Balanced accuracy (%)",ylim=(0,50),title="Unseen-prompt performance by fold")
for r in fold_table.itertuples(): axes[0].text(r.fold,r.balanced_accuracy*100+.5,f"{r.balanced_accuracy:.1%}",ha="center")
axes[1].hist(prompts.correct,bins=np.arange(-.5,19.5),color="#0f766e",rwidth=.85)
axes[1].set(xlabel="Correct labels per prompt (17 or 18 rows)",ylabel="Prompts",title="Accuracy varies across held-out prompts",xticks=range(0,19,2))
axes[2].bar(range(4),length_table.accuracy*100,color="#7c3aed")
axes[2].set(xticks=range(4),xticklabels=[f"{r.min_words}-{r.max_words}\nwords" for r in length_table.itertuples()],
    ylabel="Accuracy (%)",ylim=(0,70),title="Longer responses are easier in these OOF data")
for i,r in enumerate(length_table.itertuples()): axes[2].text(i,r.accuracy*100+1,f"{r.accuracy:.1%}",ha="center")
fig.savefig(OUT / "fold_prompt_length.png",dpi=160)
plt.close(fig)

print("SUMMARY\n" + json.dumps(summary, indent=2))
for name, table in [("CLASS METRICS",classes.sort_values("recall",ascending=False)),
    ("TOP CONFUSIONS",confusions.head(20)),("TOP PAIRS",pairs.head(12)),
    ("FAMILY",family_table),("FOLDS",fold_table),("LENGTH",length_table),
    ("WORST PROMPTS",prompts.sort_values("accuracy").head(8)),
    ("BEST PROMPTS",prompts.sort_values("accuracy").tail(8)),("CLASS BY FOLD",class_fold)]:
    print("\n" + name + "\n" + table.to_string())
