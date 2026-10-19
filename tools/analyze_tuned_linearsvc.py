"""Audit pulled tuned LinearSVC exports and compare paired OOF predictions."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'results_TunedLinearSVC'
OUT = SRC/'analysis'
OUT.mkdir(exist_ok=True)
train = pd.read_csv(ROOT/'train.csv', dtype={'id': str}).set_index('id')
tuned = pd.read_csv(SRC/'oof_predictions.csv', dtype={'id': str}).set_index('id')
base = pd.read_csv(SRC/'baseline_oof_predictions.csv', dtype={'id': str}).set_index('id')
old = pd.read_csv(ROOT/'results_linearSVC/oof_predictions.csv', dtype={'id': str}).set_index('id')
folds = pd.read_csv(SRC/'fold_assignments.csv', dtype={'id': str}).set_index('id')
old_folds = pd.read_csv(ROOT/'results_linearSVC/fold_assignments.csv', dtype={'id': str}).set_index('id')
assert train.index.is_unique and tuned.index.is_unique and base.index.is_unique
assert set(train.index) == set(tuned.index) == set(base.index) == set(old.index) == set(folds.index)
idx = train.index
for data in [tuned, base, old, folds]:
    assert data.loc[idx, 'model'].equals(train.model)
    assert data.loc[idx, 'prompt_id'].equals(train.prompt_id)
assert base.loc[idx, 'prediction'].equals(old.loc[idx, 'prediction'])
assert folds.loc[idx, 'fold'].equals(old_folds.loc[idx, 'fold'])
assert folds.groupby('prompt_id').fold.nunique().eq(1).all()
df = train.copy()
df['prediction'] = tuned.loc[idx, 'prediction']
df['baseline'] = base.loc[idx, 'prediction']
df['fold'] = folds.loc[idx, 'fold']
df['correct'] = df.model.eq(df.prediction)
df['baseline_correct'] = df.model.eq(df.baseline)
df['gain'] = df.correct.astype(int)-df.baseline_correct.astype(int)
df['family'] = df.model.str.split('-').str[0].str.replace(r'3\..*', '', regex=True)
df['pred_family'] = df.prediction.str.split('-').str[0].str.replace(r'3\..*', '', regex=True)
df['base_family'] = df.baseline.str.split('-').str[0].str.replace(r'3\..*', '', regex=True)
classes = np.array(sorted(df.model.unique()))

def metrics(pred):
    cm = pd.crosstab(df.model, pred).reindex(index=classes, columns=classes, fill_value=0)
    count, picked, tp = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    table = pd.DataFrame(dict(true_count=count, predicted_count=picked, correct=tp,
        recall=tp/count, precision=tp/picked, f1=2*tp/(count+picked)))
    return cm, table

cm, ct = metrics(df.prediction)
bm, bt = metrics(df.baseline)
comparison = ct.add_prefix('tuned_').join(bt.add_prefix('baseline_'))
comparison['recall_gain_pp'] = (ct.recall-bt.recall)*100
comparison['net_correct_gain'] = ct.correct-bt.correct
comparison.to_csv(OUT/'class_comparison.csv')
fold_table = df.groupby('fold').agg(rows=('model','size'), baseline_accuracy=('baseline_correct','mean'),
    tuned_accuracy=('correct','mean'), fixed=('gain',lambda s: int((s==1).sum())),
    lost=('gain',lambda s: int((s==-1).sum())))
fold_table['net_gain'] = fold_table.fixed-fold_table.lost
fold_table.to_csv(OUT/'fold_comparison.csv')

family_rows = []
for fam, part in df.groupby('family'):
    family_rows.append(dict(family=fam, rows=len(part),
        baseline_family_recall=float(part.family.eq(part.base_family).mean()),
        tuned_family_recall=float(part.family.eq(part.pred_family).mean()),
        baseline_exact_recall=float(part.baseline_correct.mean()),
        tuned_exact_recall=float(part.correct.mean()), net_correct_gain=int(part.gain.sum())))
family_table = pd.DataFrame(family_rows)
family_table.to_csv(OUT/'family_comparison.csv', index=False)

scores_frame = pd.read_csv(SRC/'oof_decision_scores.csv', dtype={'id': str}).set_index('id').loc[idx]
base_scores_frame = pd.read_csv(SRC/'baseline_oof_decision_scores.csv', dtype={'id': str}).set_index('id').loc[idx]
assert np.array_equal(scores_frame.fold.to_numpy(), df.fold.to_numpy())
scores = scores_frame[classes].to_numpy()
base_scores = base_scores_frame[classes].to_numpy()
assert np.isfinite(scores).all() and np.isfinite(base_scores).all()
assert np.array_equal(classes[scores.argmax(axis=1)], df.prediction)
assert np.array_equal(classes[base_scores.argmax(axis=1)], df.baseline)
with np.load(SRC/'oof_decision_scores.npz', allow_pickle=False) as saved:
    saved_scores = pd.DataFrame(saved['scores'], index=saved['ids'], columns=saved['classes'])
    np.testing.assert_allclose(saved_scores.loc[idx,classes],scores,atol=1e-14)
positions = np.searchsorted(classes, df.model.to_numpy())
order = np.argsort(scores,axis=1)[:,::-1]
rank = (order == positions[:,None]).argmax(axis=1)+1
df['true_rank'] = rank
df['runner_up'] = classes[order[:,1]]
df['margin'] = np.take_along_axis(scores, order[:,:1], axis=1).ravel()-np.take_along_axis(scores, order[:,1:2],axis=1).ravel()
# Audit extreme decision gaps against the exact cached fold-scaled style values.
style_names = ['log_words','log_chars','mean_word_length','std_word_length','long_word_share',
    'mean_sentence_words','std_sentence_words','median_sentence_words','max_sentence_words',
    'sentences_per_word','type_token_ratio','hapax_per_word','repeat_probability',
    'uppercase_per_char','digits_per_char','newlines_per_char','paragraphs_per_word',
    'bullets_per_word','numbered_lists_per_word','headings_per_word','code_fences_per_word',
    'bold_per_word','contractions_per_word']
style_names += ['punct_'+repr(x) for x in [',',';',':','.','!','?','-',chr(8212),chr(8211),
    '(',')','[',']',chr(34),chr(8220),chr(8221),chr(39),chr(8217),'/',chr(92)]]
style_names += ['function_'+x for x in ('a an the and or but if while although because therefore however thus '
    'this that these those it its they their we our you your i my of to in on at by for from with as is are was were be been being '
    'can could may might must should would will not no').split()]
cache_dir = SRC/'cache'/json.loads((SRC/'run_settings.json').read_text())['run_hash']
outlier_rows=[]
for row_id, row in df.nlargest(6,'margin').iterrows():
    fold = int(row.fold)
    valid_ids = df.index[df.fold.eq(fold)]
    local = valid_ids.get_loc(row_id)
    path = cache_dir/f'fold_{fold}_style_0_0_valid.npz'
    if path.is_file():
        values = sparse.load_npz(path).getrow(local).toarray().ravel()
        assert len(values)==len(style_names)
        top = np.argsort(abs(values))[-3:][::-1]
        for feature in top:
            outlier_rows.append(dict(id=row_id, model=row.model, prediction=row.prediction,
                margin=float(row.margin), feature=style_names[feature],
                scaled_value=float(values[feature]), weighted_value=float(values[feature]*.05)))
outliers=pd.DataFrame(outlier_rows)
outliers.to_csv(OUT/'extreme_margin_style_features.csv',index=False)
rank_metrics = df.groupby('model').agg(rows=('model','size'), top1=('correct','mean'),
    top2=('true_rank', lambda r: float((r<=2).mean())),
    top3=('true_rank', lambda r: float((r<=3).mean())),
    median_true_rank=('true_rank','median'), runner_up_rescues=('true_rank',lambda r:int((r==2).sum())))
rank_metrics.to_csv(OUT/'rank_metrics_by_class.csv')
df['margin_quartile'] = pd.qcut(df.margin, 4, labels=['Q1 smallest','Q2','Q3','Q4 largest'])
margin_table = df.groupby('margin_quartile', observed=True).agg(rows=('model','size'),
    min_margin=('margin','min'), max_margin=('margin','max'), accuracy=('correct','mean'))
margin_table.to_csv(OUT/'margin_accuracy.csv')

pair_rows=[]
for a in classes:
    for b in classes:
        if a != b:
            pair_rows.append(dict(actual=a,predicted=b,baseline_errors=int(bm.loc[a,b]),
                                  tuned_errors=int(cm.loc[a,b]),change=int(cm.loc[a,b]-bm.loc[a,b])))
pair_table=pd.DataFrame(pair_rows)
pair_table.sort_values('tuned_errors',ascending=False).to_csv(OUT/'confusion_changes.csv',index=False)
df['words'] = df.text.str.split().str.len()
df['length_quartile']=pd.qcut(df.words,4,labels=['Q1 shortest','Q2','Q3','Q4 longest'])
length_table=df.groupby('length_quartile',observed=True).agg(rows=('model','size'),
    min_words=('words','min'),max_words=('words','max'), baseline_accuracy=('baseline_correct','mean'),
    tuned_accuracy=('correct','mean'), net_gain=('gain','sum'))
length_table.to_csv(OUT/'length_comparison.csv')
prompt_table=df.groupby('prompt_id').agg(rows=('model','size'), baseline_correct=('baseline_correct','sum'),
    tuned_correct=('correct','sum'), net_gain=('gain','sum'),
    baseline_unique_labels=('baseline','nunique'),tuned_unique_labels=('prediction','nunique'))
prompt_table.to_csv(OUT/'prompt_comparison.csv')

# Paired resampling preserves all rows belonging to each prompt, and class denominators.
prompt_ids=sorted(df.prompt_id.unique())
counts=pd.crosstab(df.prompt_id,df.model).reindex(index=prompt_ids,columns=classes,fill_value=0).to_numpy()
def prompt_tp(mask):
    return pd.crosstab(df.loc[mask,'prompt_id'],df.loc[mask,'model']).reindex(index=prompt_ids,columns=classes,fill_value=0).to_numpy()
tp_new, tp_old=prompt_tp(df.correct),prompt_tp(df.baseline_correct)
rng=np.random.default_rng(42)
boot=[]
for _ in range(10000):
    choice=rng.integers(0,len(prompt_ids),len(prompt_ids))
    denom=counts[choice].sum(axis=0)
    boot.append(np.mean((tp_new[choice].sum(axis=0)-tp_old[choice].sum(axis=0))/denom))

exp=pd.read_csv(SRC/'experiment_summary.csv')
fm=pd.read_csv(SRC/'experiment_fold_metrics.csv')
assert fm.converged.all()
assert np.isclose(ct.recall.mean(), exp.iloc[0].balanced_accuracy)
assert np.isclose(bt.recall.mean(),exp.set_index('name').loc['baseline','balanced_accuracy'])
fold_exp=fm.pivot(index='experiment',columns='fold',values='balanced_accuracy')
fold_exp.to_csv(OUT/'experiment_fold_scores.csv')

summary=dict(rows=len(df), baseline_matches_original_exactly=True, folds_match_original_exactly=True,
    baseline_correct=int(df.baseline_correct.sum()),tuned_correct=int(df.correct.sum()),
    baseline_ba=float(bt.recall.mean()),tuned_ba=float(ct.recall.mean()),
    ba_gain_pp=float((ct.recall.mean()-bt.recall.mean())*100),
    relative_ba_gain=float(ct.recall.mean()/bt.recall.mean()-1),
    relative_error_reduction=float(1-(~df.correct).sum()/(~df.baseline_correct).sum()),
    macro_f1_before=float(bt.f1.mean()),macro_f1_after=float(ct.f1.mean()),
    fixed=int((df.gain==1).sum()),lost=int((df.gain==-1).sum()),
    changed_predictions=int(df.prediction.ne(df.baseline).sum()),
    both_wrong_but_changed=int((~df.correct & ~df.baseline_correct & df.prediction.ne(df.baseline)).sum()),
    both_wrong=int((~df.correct & ~df.baseline_correct).sum()),
    both_correct=int((df.correct & df.baseline_correct).sum()),
    union_correct_oracle=float((df.correct | df.baseline_correct).mean()),
    topk_accuracy={k:float((rank<=k).mean()) for k in [1,2,3,5]},
    true_label_runner_up_count=int((rank==2).sum()),
    runner_up_share_of_errors=float((rank==2).sum()/(~df.correct).sum()),
    baseline_family_accuracy=float(df.family.eq(df.base_family).mean()),
    tuned_family_accuracy=float(df.family.eq(df.pred_family).mean()),
    within_family_errors_before=int((df.family.eq(df.base_family)&~df.baseline_correct).sum()),
    within_family_errors_after=int((df.family.eq(df.pred_family)&~df.correct).sum()),
    cross_family_errors_before=int(df.family.ne(df.base_family).sum()),
    cross_family_errors_after=int(df.family.ne(df.pred_family).sum()),
    paired_prompt_bootstrap_gain_95ci_pp=(np.quantile(boot,[.025,.975])*100).tolist(),
    prompts_improved=int(prompt_table.net_gain.gt(0).sum()),prompts_worse=int(prompt_table.net_gain.lt(0).sum()),
    prompts_tied=int(prompt_table.net_gain.eq(0).sum()),
    unique_labels_per_prompt_before=float(prompt_table.baseline_unique_labels.mean()),
    unique_labels_per_prompt_after=float(prompt_table.tuned_unique_labels.mean()),
    baseline_tv=float(np.abs(bt.predicted_count/len(df)-bt.true_count/len(df)).sum()/2),
    tuned_tv=float(np.abs(ct.predicted_count/len(df)-ct.true_count/len(df)).sum()/2),
    class_improved=int((ct.recall>bt.recall).sum()),class_worse=int((ct.recall<bt.recall).sum()),
    class_tied=int((ct.recall==bt.recall).sum()))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
df.drop(columns='text').to_csv(OUT/'row_comparison.csv')

def md_table(table):
    rows=['| '+' | '.join(map(str,table.columns))+' |',
          '| '+' | '.join(['---']*len(table.columns))+' |']
    rows += ['| '+' | '.join(map(str,row))+' |' for row in table.itertuples(index=False,name=None)]
    return '\n'.join(rows)

exp_display=exp[['name','C','word_weight','style_weight','balanced_accuracy','top2_accuracy']].copy()
for col in ['balanced_accuracy','top2_accuracy']:
    exp_display[col]=exp_display[col].map(lambda x:f'{x:.2%}')
class_display=comparison[['baseline_recall','tuned_recall','recall_gain_pp','tuned_predicted_count','tuned_precision']].sort_values('recall_gain_pp',ascending=False).reset_index(names='model')
for col in ['baseline_recall','tuned_recall','tuned_precision']:
    class_display[col]=class_display[col].map(lambda x:f'{x:.1%}')
class_display['recall_gain_pp']=class_display.recall_gain_pp.map(lambda x:f'{x:+.2f}')
fam_display=family_table.copy()
for col in fam_display.columns:
    if 'recall' in col:
        fam_display[col]=fam_display[col].map(lambda x:f'{x:.1%}')
fold_display=fold_exp.loc[['baseline','style_0.05','retune_style_0.05_C2','retune_style_0.05_C8']].copy()
fold_display=fold_display.map(lambda x:f'{x:.2%}').reset_index()
rank_display=rank_metrics.reset_index()
for col in ['top1','top2','top3']:
    rank_display[col]=rank_display[col].map(lambda x:f'{x:.1%}')
report=f"""# Tuned LinearSVC results review

The selected model improves pooled balanced accuracy from **{summary['baseline_ba']:.2%} to {summary['tuned_ba']:.2%}**, a **{summary['ba_gain_pp']:.2f} percentage-point** gain. It correctly labels **984 rather than 892** rows. The experiment evidence points to the small style-feature block as the main source of improvement.

## Export and comparison audit

All 2,699 training IDs occur once, ground-truth labels and prompt IDs match train.csv, and every prompt stays in one validation fold. The rerun baseline reproduces every original predicted label, and all saved fold assignments match the original run exactly. Predictions reconstructed from the 18 decision-score columns match the label CSV, and CSV and NPZ scores agree. All 80 candidate/fold fits report convergence. The final fit also reports convergence (73 iterations).

Sources: ../experiment_summary.csv, ../experiment_fold_metrics.csv, ../oof_predictions.csv, ../baseline_oof_predictions.csv, ../oof_decision_scores.csv/.npz, ../fold_assignments.csv, ../run_settings.json, ../final_fit.json; ../../train.csv and ../../results_linearSVC/oof_predictions.csv. Cached style matrices support the outlier audit.

These checks audit consistency of the saved exports. They do not independently prove the entire training process was leakage-free. The selected configuration used these same development folds for selection; it has not been evaluated on an independent holdout. The exported submission has only the three interactive example test rows.

## What won

Selected recipe: **C=2.0**, character **3-5 grams**, word **1-3 grams**, word weight **0.7**, style weight **0.05**. The original character and word representations remain unchanged; a lightly weighted standardized style block is added.

{md_table(exp_display)}

At the same C=0.5, adding style weight 0.05 raises balanced accuracy from 33.04% to 36.30%: **+3.26 pp**. Moving that style recipe to C=2 adds only **0.15 pp**, equivalent to four extra correct rows. Thus about 96% of the net gain is already present in the direct style ablation. C=2 without style actually scores 32.23%, worse than baseline.

The style recipe has a broad C plateau: 36.26%-36.45% for C=0.2, 0.5, 2, and 8. The evidence favors adding style; it does not establish C=2 as a precisely determined optimum. Style weight 0.15 is weaker (35.00%), so more style weight is not automatically better.

Removing word features (31.82%) or reducing word weight to 0.3 (31.93%) hurts. This rejects the initial hypothesis that simply reducing word influence would improve this baseline. Character 2-5 grams (33.41%) and word 1-2 grams (33.30%) give only small gains in the tested C=0.5, no-style setting. Their combinations with style were not tested, so the results do not rule out interactions.

## Fold and paired-row evidence

{md_table(fold_display)}

The selected model gains in all five folds, by roughly 2.96-4.07 pp. Fold 5 remains the lowest at 33.52%, but improves from 30.00%. Style at C=0.5 alone also improves all five folds. This is a distributed gain rather than one unusually favorable split.

The tuned model fixes 242 baseline mistakes and loses 150 baseline correct predictions, a net gain of 92. It changes 928 labels, including 536 cases where both predictions are wrong. Error count falls from 1,807 to 1,715 (5.09% relative reduction); macro F1 rises from 31.64% to 34.97%. Across prompts, 82 improve, 37 worsen, and 31 tie.

A paired bootstrap over 150 prompt groups, 10,000 resamples, gives an approximate **+{summary['paired_prompt_bootstrap_gain_95ci_pp'][0]:.2f} to +{summary['paired_prompt_bootstrap_gain_95ci_pp'][1]:.2f} pp** interval for the balanced-accuracy difference. It keeps the fitted OOF predictions and chosen configuration fixed. It does not account for selecting the winner among 16 configurations, retraining variability, or hidden-test distribution shift.

## Which classes improved

{md_table(class_display)}

Twelve classes improve, three decline, and three tie. Qwen (+24 correct) and Astra (+22) contribute exactly half of the net 92-row gain. Sonnet adds 11; GPT-5.5 and Gemini 3.8 Flash add nine each. Gemini Pro remains strongest and reaches 80.7% recall.

The largest regression is Gemini 3.7 Flash, down eight correct rows. Opus-5 loses four correct rows but its precision improves from 36.6% to 41.2%, as total Opus-5 predictions fall from 279 to 238. Its F1 therefore improves despite lower recall. Fable remains at 17/149 correct, GLM Flash at 20/150, and GLM slips from 27 to 26.

![Tuning and per-class gains](tuning_and_class_gains.png)

## Provider families and remaining confusion

{md_table(fam_display)}

Overall family accuracy rises from 67.21% to 68.91%. Within-provider errors fall from 922 to 876; cross-provider errors also fall by 46, from 885 to 839. The improvement therefore addresses both kinds of error.

OpenAI exact accuracy rises from 29.3% to 35.6%, while its family recall moves only from 76.0% to 76.8%. Much of its improvement is discrimination within the family. Google gains only eight correct labels, reaching 49.5% exact accuracy, and family recall slips slightly to 94.5%. Its version confusion remains substantial.

GLM family recall improves from 30.3% to 35.7%, but exact accuracy slips from 15.7% to 15.3%. More GLM responses stay GLM, while more are assigned to the wrong GLM variant: GLM-to-GLM-Flash errors rise from 17 to 31. Family improvement does not necessarily translate into the competition metric.

{md_table(pair_table.sort_values('tuned_errors',ascending=False).head(12))}

Gemini 3.7/3.8 Flash bidirectional confusion is **91 rows**, compared with **90** before tuning: it has effectively not improved. The shift redistributes errors between the two labels. GLM 5.3 to Opus-5 remains common (32 rows), as do Terra-to-Luna (31) and Sol-to-Luna (30).

Distribution bias is reduced but persists: Opus-5 predictions fall 279 to 238, Luna 202 to 182, and Sol rises 87 to 100. Fable stays at 81. Total variation between actual and predicted class frequencies falls from 12.93% to 9.89%; this measures frequency mismatch, not classification accuracy. Distinct predicted labels per prompt rise only from 9.89 to 10.15.

## What the margins reveal

Top-1 accuracy is 36.46%, top-2 is **54.58%**, top-3 **65.73%**, and top-5 **79.81%**. The true label is runner-up in **489** of the 1,715 mistakes (28.5%). These are ranking opportunities, not accuracy achievable by automatically taking the second label.

{md_table(rank_display)}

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
"""
(OUT/'TUNED_RESULTS_REVIEW.md').write_text(report,encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axes=plt.subplots(1,2,figsize=(17,8),layout='constrained')
order_cls=comparison.sort_values('recall_gain_pp').index
pos=np.arange(len(classes))
axes[0].barh(pos,comparison.loc[order_cls,'recall_gain_pp'],color=['#dc2626' if x<0 else '#0f766e' for x in comparison.loc[order_cls,'recall_gain_pp']])
axes[0].set(yticks=pos,yticklabels=order_cls,xlabel='Recall change (percentage points)',title='Where the tuned model gains and loses')
axes[0].axvline(0,color='#475569',linewidth=.8)
axes[0].set_xlim(comparison.recall_gain_pp.min()-1.8,comparison.recall_gain_pp.max()+1.8)
for i,label in enumerate(order_cls):
    value=comparison.loc[label,'recall_gain_pp']
    axes[0].text(value+(.2 if value>=0 else -.2),i,f'{value:+.1f}',va='center',ha='left' if value>=0 else 'right')
es=exp.sort_values('balanced_accuracy')
axes[1].barh(es.name,es.balanced_accuracy*100,color=['#0f766e' if x>0 else '#2563eb' for x in es.style_weight])
axes[1].set(xlabel='Development balanced accuracy (%)',xlim=(29,38),title='Style features produce the clearest gains')
axes[1].axvline(summary['baseline_ba']*100,color='#dc2626',linestyle='--',label='Original baseline')
axes[1].legend()
fig.savefig(OUT/'tuning_and_class_gains.png',dpi=160)
plt.close(fig)

for label,table in [('SUMMARY',summary),('CLASS COMPARISON',comparison.sort_values('net_correct_gain',ascending=False)),
    ('FAMILY',family_table),('FOLDS',fold_table),('RANKS',rank_metrics),('MARGINS',margin_table),
    ('LENGTH',length_table),('LARGEST REMAINING ERRORS',pair_table.sort_values('tuned_errors',ascending=False).head(15)),
    ('MOST REDUCED ERRORS',pair_table.sort_values('change').head(12)),
    ('MOST INCREASED ERRORS',pair_table.sort_values('change',ascending=False).head(10)),
    ('EXTREME MARGIN STYLE FEATURES',outliers),
    ('SELECTED EXPERIMENT FOLDS',fold_exp.loc[['baseline','style_0.05','retune_style_0.05_C2','retune_style_0.05_C8']])]:
    print('\n'+label+'\n'+(json.dumps(table,indent=2) if isinstance(table,dict) else table.to_string()))
