"""Build a standalone CPU tuning notebook for the saved LinearSVC baseline."""
from pathlib import Path
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n"})


def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": textwrap.dedent(source).strip() + "\n"})


md("""
# Tuned LinearSVC: Name That LLM

Run all cells on **CPU** in Kaggle. Attach the competition dataset and the five external
passage datasets listed in the configuration. No pretrained weights,
GPU, or internet access are needed. Local requirements: `numpy pandas scipy scikit-learn
matplotlib pyarrow`. If needed, install them in your notebook environment with
`%pip install numpy pandas scipy scikit-learn matplotlib pyarrow` before running.

This notebook compares **14 initial configurations over five official prompt folds**, including
the original baseline. It tests C, word-feature weight, character 2–5 grams, word 1–2
grams, and scaled style features. It then retunes C for the strongest feature recipe
(up to four additional configurations), selects the best development result, fits
all labeled data, and writes **`submission.parquet`**.

Fold features and completed prediction scores are cached on disk. Rerunning with the
same inputs/settings resumes completed work. Runtime and cache size depend on the CPU;
the notebook prints timings rather than assuming a fixed runtime. Keep the cache folder
available to resume; a fresh Kaggle session does not automatically restore its files.

The selected score is a **tuned development estimate**, not an independent assessment.
All candidates use identical official prompt folds; validation rows never fit features.
External passages are adapted from their actual column names, completion-filtered,
deduplicated, and checked for official passage/prompt overlap. The original-data baseline
is retained. Source-balanced sample weights keep external data from overwhelming a class.
No class offsets, forced class counts, or hard provider routing are applied.
""")

code(r'''
from pathlib import Path
import gc
import hashlib
import json
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt

try:
    import pyarrow
except ImportError as exc:
    raise ImportError('Install pyarrow before training: %pip install pyarrow') from exc

DATA_DIR = None                  # Or Path('/kaggle/input/competitions/name-that-llm')
OUTPUT_DIR = None                # Default: /kaggle/working, or ./linearsvc_tuned_output locally
SEED = 42
N_SPLITS = 5
C_VALUES = [0.5, 0.05, 0.2, 2.0, 8.0]
RUN_TUNING = True               # False: original baseline only, for a quick setup check
RETUNE_WINNER_C = True          # Recheck C after choosing a feature recipe
RESUME = True                  # Reuse validated feature and score cache files
CACHE_FEATURES = True           # False saves disk space; score checkpoints are still written
MAX_ITER = 10000
TFIDF_DTYPE = np.float64         # Matches the original vectorizer precision
CHAR_MAX_FEATURES = 250_000
WORD_MAX_FEATURES = 180_000
MIN_DF = 2
FEATURE_VERSION = 1             # Increment after editing the feature/helper implementation
EXTERNAL_ROOTS = None           # Kaggle: /kaggle/input; local: DATA_DIR/external_data
EXTERNAL_FILES = {}             # Override: {'owner/dataset-slug': ['/path/to/passages.csv']}
REQUIRE_ALL_EXTERNAL_SOURCES = True
EXTERNAL_SHARE = 0.5            # Per-class share of fitting loss assigned to external rows
EXTERNAL_MIN_WORDS = 30
EXTERNAL_MAX_WORDS = 300
EXCLUDE_MATCHING_OFFICIAL_PROMPT_IDS = True  # Conservative; independent ID banks may collide
SHAPE_MAX_FEATURES = 60_000
FUNCTION_MAX_FEATURES = 50_000

if DATA_DIR is None:
    candidates = [Path('/kaggle/input/competitions/name-that-llm'),
                  Path('/kaggle/input/name-that-llm'), Path.cwd(), Path.cwd().parent]
    DATA_DIR = next((p for p in candidates if (p/'train.csv').is_file()
                     and (p/'test.csv').is_file()), None)
    if DATA_DIR is None and Path('/kaggle/input').is_dir():
        matches = [p.parent for p in Path('/kaggle/input').rglob('train.csv')
                   if (p.parent/'test.csv').is_file()]
        if len(matches) == 1:
            DATA_DIR = matches[0]
    if DATA_DIR is None:
        raise FileNotFoundError('Set DATA_DIR to the folder containing train.csv and test.csv.')
DATA_DIR = Path(DATA_DIR)
OUTPUT_DIR = Path(OUTPUT_DIR) if OUTPUT_DIR is not None else (
    Path('/kaggle/working') if Path('/kaggle/working').is_dir()
    else Path.cwd()/'linearsvc_tuned_output')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print('Data:', DATA_DIR.resolve())
print('Output:', OUTPUT_DIR.resolve())
print('Python:', sys.version.split()[0], '| scikit-learn:', sklearn.__version__)
''')

code((ROOT/'src/linearsvc_external.py').read_text(encoding='utf-8'))
code("FROZEN_FOLDS_CSV = " + repr((ROOT/'results_TunedLinearSVC/fold_assignments.csv').read_text(encoding='utf-8')))

md("""
## 1. Read data and freeze prompt folds

The exact saved folds are embedded and joined by ID, so scikit-learn version changes
do not silently change the official validation splits. External examples are used only
for fitting. The schema audit shows the actual headers and selected fields for each
attached file. If independent prompt banks reuse official IDs, inspect the provenance
before changing `EXCLUDE_MATCHING_OFFICIAL_PROMPT_IDS` from its conservative default.
""")
code(r'''
train = pd.read_csv(DATA_DIR/'train.csv', dtype={'id': str, 'prompt_id': str})
test = pd.read_csv(DATA_DIR/'test.csv', dtype={'id': str})
assert {'id', 'prompt_id', 'text', 'model'} <= set(train.columns)
assert {'id', 'text'} <= set(test.columns)
assert train[['id', 'prompt_id', 'text', 'model']].notna().all().all()
assert test[['id', 'text']].notna().all().all()
assert len(train) and len(test) and train.id.is_unique and test.id.is_unique
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
texts = train.text.astype(str).to_numpy()
y = train.model.astype(str).to_numpy()
groups = train.prompt_id.to_numpy()
classes = np.array(sorted(np.unique(y)))
assert len(classes) == 18, f'Expected 18 classes, found {len(classes)}'
assert train.prompt_id.nunique() >= N_SPLITS

external_roots = EXTERNAL_ROOTS if EXTERNAL_ROOTS is not None else (
    [Path('/kaggle/input')] if Path('/kaggle/input').is_dir() else [DATA_DIR/'external_data'])
input_inventory = external_header_inventory(external_roots)
input_inventory.to_csv(OUTPUT_DIR/'external_input_inventory.csv', index=False)
print('Actual CSV column inventory:')
print(input_inventory.to_string(index=False))
external_data, external_schema_audit, external_filter_summary = load_external_data(
    train, external_roots, classes, overrides=EXTERNAL_FILES,
    require_all=REQUIRE_ALL_EXTERNAL_SOURCES, min_words=EXTERNAL_MIN_WORDS,
    max_words=EXTERNAL_MAX_WORDS,
    exclude_matching_prompt_ids=EXCLUDE_MATCHING_OFFICIAL_PROMPT_IDS)
external_schema_audit.to_csv(OUTPUT_DIR/'external_schema_audit.csv', index=False)
(OUTPUT_DIR/'external_filter_summary.json').write_text(json.dumps(external_filter_summary, indent=2))
external_data.to_parquet(OUTPUT_DIR/'external_cleaned.parquet', index=False)
external_data.groupby(['source', 'model']).size().rename('rows').to_csv(OUTPUT_DIR/'external_class_counts.csv')

cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
if FROZEN_FOLDS_CSV is not None:
    import io
    frozen = pd.read_csv(io.StringIO(FROZEN_FOLDS_CSV), dtype={'id': str, 'prompt_id': str})
    assert frozen.id.is_unique and set(frozen.id) == set(train.id), 'Frozen fold IDs differ from train.csv'
    frozen = frozen.set_index('id').loc[train.id]
    assert np.array_equal(frozen.prompt_id.to_numpy(), groups)
    assert np.array_equal(frozen.model.to_numpy(), y)
    assert set(frozen.fold) == set(range(1, N_SPLITS+1))
    splits = [(np.flatnonzero(frozen.fold.to_numpy() != f), np.flatnonzero(frozen.fold.to_numpy() == f))
              for f in range(1, N_SPLITS+1)]
    print('Using the exact embedded LinearSVC prompt folds.')
else:
    splits = list(cv.split(texts, y, groups))
fold_ids = np.full(len(train), -1, dtype=int)
fold_rows, count_rows = [], []
for fold, (fit_idx, valid_idx) in enumerate(splits, 1):
    assert set(groups[fit_idx]).isdisjoint(groups[valid_idx]), 'Prompt leakage'
    assert (fold_ids[valid_idx] == -1).all()
    fold_ids[valid_idx] = fold
    counts = pd.Series(y[valid_idx]).value_counts().reindex(classes, fill_value=0)
    assert counts.gt(0).all(), 'A validation fold is missing a class'
    count_rows.append(counts.rename(f'fold_{fold}'))
    fold_rows.append(dict(fold=fold, training_rows=len(fit_idx), validation_rows=len(valid_idx),
                          validation_prompts=len(set(groups[valid_idx])),
                          min_rows_per_class=int(counts.min()), max_rows_per_class=int(counts.max()),
                          overlapping_prompts=0))
assert (fold_ids > 0).all()
assignments = train[['id', 'prompt_id', 'model']].assign(fold=fold_ids)
fold_summary = pd.DataFrame(fold_rows)
fold_summary.to_csv(OUTPUT_DIR/'fold_summary.csv', index=False)
pd.DataFrame(count_rows).to_csv(OUTPUT_DIR/'fold_class_counts.csv')
assignments.to_csv(OUTPUT_DIR/'fold_assignments.csv', index=False)

for original_path in [DATA_DIR/'results_linearSVC/fold_assignments.csv',
                      Path.cwd()/'results_linearSVC/fold_assignments.csv']:
    if original_path.is_file():
        original = pd.read_csv(original_path, dtype={'id': str}).set_index('id')
        if set(original.index) == set(train.id):
            assert np.array_equal(original.loc[train.id, 'fold'].to_numpy(), fold_ids), (
                'Folds differ from the original export. Check data order / sklearn version.')
            print('Verified: fold assignments match the original export.')
            break

run_settings = dict(seed=SEED, n_splits=N_SPLITS, max_iter=MAX_ITER,
    char_max_features=CHAR_MAX_FEATURES, word_max_features=WORD_MAX_FEATURES,
    min_df=MIN_DF, dtype=np.dtype(TFIDF_DTYPE).name, feature_version=FEATURE_VERSION,
    sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
    python=sys.version.split()[0], feature_code='__FEATURE_CODE_HASH__',
    external_helper_code='__EXTERNAL_HELPER_HASH__',
    external_min_words=EXTERNAL_MIN_WORDS, external_max_words=EXTERNAL_MAX_WORDS,
    exclude_matching_official_prompt_ids=EXCLUDE_MATCHING_OFFICIAL_PROMPT_IDS,
    shape_max_features=SHAPE_MAX_FEATURES, function_max_features=FUNCTION_MAX_FEATURES,
    external_filter_summary=external_filter_summary)
digest = hashlib.sha256(json.dumps(run_settings, sort_keys=True).encode())
digest.update(pd.util.hash_pandas_object(train[['id', 'prompt_id', 'text', 'model']],
                                        index=False).to_numpy().tobytes())
digest.update(fold_ids.tobytes())
digest.update(pd.util.hash_pandas_object(external_data, index=False).to_numpy().tobytes())
RUN_HASH = digest.hexdigest()[:20]
CACHE_DIR = OUTPUT_DIR/'cache'/RUN_HASH
CACHE_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR/'run_settings.json').write_text(json.dumps(dict(run_settings, run_hash=RUN_HASH,
    train_rows=len(train), external_rows=len(external_data), test_rows=len(test), classes=classes.tolist()), indent=2))
print(f'{len(train):,} rows | {len(classes)} classes | {train.prompt_id.nunique()} prompts')
print(fold_summary.to_string(index=False))
print('Cache:', CACHE_DIR)
''')

md("""
## 2. Define stylistic features and candidate configurations

Each TF-IDF block is L2-normalized separately, as in the original notebook. Style
features are scaled using only training-fold means and standard deviations, then
given a small block weight. Common words, punctuation, and capitalization are preserved.

The feature tests change one component at `C=0.5`. After that comparison, a second
stage checks C for the strongest feature recipe. This is a bounded search, not an
exhaustive grid over every possible combination.
""")
code(r'''
FUNCTION_WORDS = ('a an the and or but if while although because therefore however thus '
                  'this that these those it its they their we our you your i my '
                  'of to in on at by for from with as is are was were be been being '
                  'can could may might must should would will not no').split()

class StyleFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            text = str(text)
            words = re.findall(r"\b\w+(?:['’]\w+)?\b", text.lower())
            n, nch = max(len(words), 1), max(len(text), 1)
            sentence_lengths = [len(re.findall(r'\b\w+\b', s))
                                for s in re.split(r'[.!?]+', text) if s.strip()]
            sl = np.asarray(sentence_lengths or [0], dtype=float)
            word_lengths = np.asarray([len(w) for w in words] or [0], dtype=float)
            frequencies = pd.Series(words, dtype=object).value_counts()
            lines = text.splitlines() or ['']
            row = [np.log1p(len(words)), np.log1p(len(text)), word_lengths.mean(),
                   word_lengths.std(), np.mean(word_lengths >= 8),
                   sl.mean(), sl.std(), float(np.median(sl)), sl.max(),
                   len(sl)/n, len(set(words))/n,
                   float((frequencies == 1).sum())/n,
                   float((frequencies * (frequencies-1)).sum())/max(n*(n-1), 1),
                   sum(c.isupper() for c in text)/nch,
                   sum(c.isdigit() for c in text)/nch,
                   text.count('\n')/nch, len(re.findall(r'\n\s*\n', text))/n,
                   sum(bool(re.match(r'^\s*[-*+•]\s+', line)) for line in lines)/n,
                   sum(bool(re.match(r'^\s*\d+[.)]\s+', line)) for line in lines)/n,
                   sum(bool(re.match(r'^\s*#{1,6}\s+', line)) for line in lines)/n,
                   text.count('```')/n, text.count('**')/n,
                   sum("'" in w or '’' in w for w in words)/n]
            row.extend(text.count(mark)/nch for mark in
                       [',', ';', ':', '.', '!', '?', '-', '—', '–', '(', ')',
                        '[', ']', '"', '“', '”', "'", '’', '/', '\\'])
            row.extend(float(frequencies.get(word, 0))/n for word in FUNCTION_WORDS)
            rows.append(row)
        values = np.asarray(rows, dtype=np.float64)
        assert np.isfinite(values).all()
        return values

def recipe(name, C=0.5, word_weight=0.7, char_range=(3, 5), word_range=(1, 3), style_weight=0.0,
           extra_share=EXTERNAL_SHARE, shape_weight=0.0, function_weight=0.0, weight_mode='source_share'):
    return dict(name=name, C=float(C), word_weight=float(word_weight),
                char_range=list(char_range), word_range=list(word_range),
                style_weight=float(style_weight), extra_share=float(extra_share),
                shape_weight=float(shape_weight), function_weight=float(function_weight), weight_mode=weight_mode)

experiments = [recipe('baseline', C=0.5, extra_share=0.0)]
if RUN_TUNING:
    experiments += [recipe('official_tuned', C=2.0, style_weight=0.05, extra_share=0.0),
                    recipe('pooled_baseline', C=0.5)]
    experiments += [recipe(f'baseline_C{c:g}', C=c) for c in C_VALUES if c != 0.5]
    experiments += [recipe(f'word_weight_{w:g}', word_weight=w) for w in [0.0, 0.3, 1.0]]
    experiments += [recipe('char_2_5', char_range=(2, 5)),
                    recipe('word_1_2', word_range=(1, 2)),
                    recipe('style_0.05', style_weight=0.05),
                    recipe('style_0.15', style_weight=0.15)]
assert len({e['name'] for e in experiments}) == len(experiments)
print(pd.DataFrame(experiments).to_string(index=False))
print('Initial classifier fits:', len(experiments)*N_SPLITS)
''')

code(r'''
TOKEN_PATTERN = r'(?u)\b\w+\b|[^\w\s]'

def make_vectorizer(kind, ngram_range):
    options = dict(ngram_range=tuple(ngram_range), lowercase=False, sublinear_tf=True,
                   min_df=MIN_DF, dtype=TFIDF_DTYPE, norm='l2', use_idf=True)
    if kind in ['char', 'shape']:
        return TfidfVectorizer(analyzer='char',
            max_features=CHAR_MAX_FEATURES if kind == 'char' else SHAPE_MAX_FEATURES,
            preprocessor=shape_view if kind == 'shape' else None, **options)
    return TfidfVectorizer(analyzer='word', token_pattern=TOKEN_PATTERN,
        max_features=FUNCTION_MAX_FEATURES if kind == 'function' else WORD_MAX_FEATURES,
        preprocessor=function_view if kind == 'function' else None, **options)

def fitting_data(fit_idx, extra_share, weight_mode='source_share'):
    official_texts, official_labels = texts[fit_idx], y[fit_idx]
    if extra_share == 0:
        return official_texts, official_labels, None
    if external_data.empty:
        raise ValueError('A pooled configuration requires external passages; inspect external_schema_audit.csv.')
    combined_texts = np.r_[official_texts, external_data.text.to_numpy()]
    combined_labels = np.r_[official_labels, external_data.model.to_numpy()]
    weights = external_sample_weights(official_labels, external_data.model.to_numpy(), extra_share, weight_mode)
    return combined_texts, combined_labels, weights

def signature(config):
    return hashlib.sha256(json.dumps({k:v for k,v in config.items() if k != 'name'},
                                    sort_keys=True).encode()).hexdigest()[:16]

def feature_block(fold, kind, ngram_range, fit_idx, valid_idx, memory, include_external=False):
    key = (kind, tuple(ngram_range), include_external)
    if key in memory:
        return memory[key]
    stem = f'fold_{fold}_external{int(include_external)}_{kind}_{ngram_range[0]}_{ngram_range[1]}'
    fit_texts = fitting_data(fit_idx, 0.5 if include_external else 0.0)[0]
    fit_path, valid_path = CACHE_DIR/f'{stem}_fit.npz', CACHE_DIR/f'{stem}_valid.npz'
    if RESUME and fit_path.is_file() and valid_path.is_file():
        fit, valid = sparse.load_npz(fit_path), sparse.load_npz(valid_path)
        assert fit.shape[0] == len(fit_texts) and valid.shape[0] == len(valid_idx)
        assert fit.shape[1] == valid.shape[1]
    else:
        started = time.perf_counter()
        if kind == 'style':
            extractor = StyleFeatures()
            fit_raw, valid_raw = extractor.transform(fit_texts), extractor.transform(texts[valid_idx])
            scaler = StandardScaler()
            fit = sparse.csr_matrix(scaler.fit_transform(fit_raw))
            valid = sparse.csr_matrix(scaler.transform(valid_raw))
        else:
            vectorizer = make_vectorizer(kind, ngram_range)
            fit = vectorizer.fit_transform(fit_texts).tocsr()
            valid = vectorizer.transform(texts[valid_idx]).tocsr()
        assert np.isfinite(fit.data).all() and np.isfinite(valid.data).all()
        if CACHE_FEATURES:
            sparse.save_npz(fit_path, fit)
            sparse.save_npz(valid_path, valid)
        print(f'  Features {kind} {ngram_range}: {fit.shape[1]:,} columns, '
              f'{time.perf_counter()-started:.1f}s', flush=True)
    memory[key] = (fit, valid)
    return fit, valid

def feature_spec(config):
    spec = [('char', config['char_range'], 1.0)]
    if config['word_weight']:
        spec.append(('word', config['word_range'], config['word_weight']))
    if config['style_weight']:
        spec.append(('style', [0, 0], config['style_weight']))
    if config['shape_weight']:
        spec.append(('shape', [2, 6], config['shape_weight']))
    if config['function_weight']:
        spec.append(('function', [1, 3], config['function_weight']))
    return spec

def combine_blocks(config, fold, fit_idx, valid_idx, memory):
    fit_parts, valid_parts = [], []
    for kind, span, weight in feature_spec(config):
        fit, valid = feature_block(fold, kind, span, fit_idx, valid_idx, memory,
                                  include_external=config['extra_share'] > 0)
        fit_parts.append(fit if weight == 1.0 else fit * weight)
        valid_parts.append(valid if weight == 1.0 else valid * weight)
    return sparse.hstack(fit_parts, format='csr'), sparse.hstack(valid_parts, format='csr')

def train_head(fit_features, fit_labels, C, sample_weight=None):
    model = LinearSVC(C=C, random_state=SEED, max_iter=MAX_ITER, dual=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(fit_features, fit_labels, sample_weight=sample_weight)
    convergence_messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn(str(w.message), w.category)
    if convergence_messages:
        print('  CONVERGENCE WARNING: increase MAX_ITER before trusting this fit.', flush=True)
    return model, convergence_messages

def aligned_scores(model, features):
    assert set(model.classes_) == set(classes)
    positions = [list(model.classes_).index(label) for label in classes]
    scores = np.asarray(model.decision_function(features))[:, positions]
    assert scores.shape == (features.shape[0], len(classes)) and np.isfinite(scores).all()
    return scores

oof_by_signature = {}
fold_records = []

def run_candidates(candidates):
    for config in candidates:
        oof_by_signature[signature(config)] = np.full((len(train), len(classes)), np.nan)
    for fold, (fit_idx, valid_idx) in enumerate(splits, 1):
        print(f'\nFold {fold}/{N_SPLITS}: {len(fit_idx)} train / {len(valid_idx)} validation', flush=True)
        memory = {}
        for config in candidates:
            key = signature(config)
            checkpoint = CACHE_DIR/f'fold_{fold}_scores_{key}.npz'
            resumed = RESUME and checkpoint.is_file()
            if resumed:
                with np.load(checkpoint, allow_pickle=False) as saved:
                    assert np.array_equal(saved['valid_idx'], valid_idx)
                    assert np.array_equal(saved['classes'], classes)
                    assert str(saved['config_json']) == json.dumps({k:v for k,v in config.items()
                                                                               if k != 'name'}, sort_keys=True)
                    scores = saved['scores']
                    seconds = float(saved['fit_seconds'])
                    n_features = int(saved['n_features'])
                    converged = bool(saved['converged'])
            else:
                started = time.perf_counter()
                fit, valid = combine_blocks(config, fold, fit_idx, valid_idx, memory)
                n_features = fit.shape[1]
                _, fit_labels, fit_weights = fitting_data(fit_idx, config['extra_share'], config['weight_mode'])
                model, messages = train_head(fit, fit_labels, config['C'], fit_weights)
                scores = aligned_scores(model, valid)
                converged = not messages
                seconds = time.perf_counter()-started
                np.savez_compressed(checkpoint, scores=scores, valid_idx=valid_idx, classes=classes,
                    fit_seconds=seconds, n_features=n_features, converged=converged,
                    config_json=json.dumps({k:v for k,v in config.items() if k != 'name'}, sort_keys=True))
                del fit, valid, model
            assert scores.shape == (len(valid_idx), len(classes)) and np.isfinite(scores).all()
            oof_by_signature[key][valid_idx] = scores
            prediction = classes[scores.argmax(axis=1)]
            score = balanced_accuracy_score(y[valid_idx], prediction)
            fold_records.append(dict(experiment=config['name'], fold=fold, balanced_accuracy=score,
                                     fit_seconds=seconds, n_features=n_features,
                                     converged=converged, resumed=resumed))
            pd.DataFrame(fold_records).to_csv(OUTPUT_DIR/'experiment_fold_metrics.csv', index=False)
            print(f"  {config['name']:<24} BA={score:.4f} | {seconds:.1f}s"
                  + (' | cached' if resumed else '') + ('' if converged else ' | NOT CONVERGED'), flush=True)
        del memory
        gc.collect()
    for config in candidates:
        assert np.isfinite(oof_by_signature[signature(config)]).all()

def leaderboard(configs):
    rows = []
    for config in configs:
        scores = oof_by_signature[signature(config)]
        predictions = classes[scores.argmax(axis=1)]
        fm = pd.DataFrame([r for r in fold_records if r['experiment'] == config['name']])
        true_positions = np.searchsorted(classes, y)
        top2 = np.argsort(scores, axis=1)[:, -2:]
        rows.append(dict(**config, balanced_accuracy=balanced_accuracy_score(y, predictions),
                         accuracy=float(np.mean(y == predictions)),
                         top2_accuracy=float(np.mean(np.any(top2 == true_positions[:, None], axis=1))),
                         mean_fold_score=float(fm.balanced_accuracy.mean()),
                         fold_score_std=float(fm.balanced_accuracy.std()),
                         all_converged=bool(fm.converged.all())))
    return pd.DataFrame(rows).sort_values('balanced_accuracy', ascending=False, kind='stable').reset_index(drop=True)
''')

md("""
## 3. Run the bounded search

Completed folds are written immediately. The same text blocks are reused between C
and block-weight experiments, avoiding repeated TF-IDF fitting for each classifier.
Changing data, folds, feature settings, or library versions uses a different cache.
If you edit feature implementation code in this notebook, increment `FEATURE_VERSION`.
""")
code(r'''
search_started = time.perf_counter()
run_candidates(experiments)
results = leaderboard(experiments)
results.to_csv(OUTPUT_DIR/'experiment_summary.csv', index=False)
print('\nInitial results:')
print(results[['name', 'C', 'word_weight', 'char_range', 'word_range', 'style_weight',
               'balanced_accuracy', 'top2_accuracy', 'all_converged']].to_string(index=False))
''')
code(r'''
if RUN_TUNING and RETUNE_WINNER_C:
    first_winner = next(e for e in experiments if e['name'] == results.iloc[0]['name'])
    seen = {signature(e) for e in experiments}
    extra = []
    for c in C_VALUES:
        candidate = dict(first_winner, C=float(c), name=f'retune_{first_winner["name"]}_C{c:g}')
        if signature(candidate) not in seen:
            extra.append(candidate)
            seen.add(signature(candidate))
    if extra:
        print(f'\nRetuning the strongest feature recipe: {len(extra)} extra configurations.', flush=True)
        run_candidates(extra)
        experiments.extend(extra)
    else:
        print('Strongest recipe already has the full C sweep.')
results = leaderboard(experiments)
results.to_csv(OUTPUT_DIR/'experiment_summary.csv', index=False)
best = next(e for e in experiments if e['name'] == results.iloc[0]['name'])
baseline = next(e for e in experiments if e['name'] == 'baseline')
(OUTPUT_DIR/'best_config.json').write_text(json.dumps(dict(best, classes=classes.tolist(),
    development_balanced_accuracy=float(results.iloc[0].balanced_accuracy), run_hash=RUN_HASH,
    selection_note='Selected on these same grouped development folds; score is not an independent estimate.'), indent=2))
print('\nFinal development leaderboard:')
print(results[['name', 'balanced_accuracy', 'top2_accuracy', 'fold_score_std', 'all_converged']].to_string(index=False))
print(f'\nSearch wall time: {(time.perf_counter()-search_started)/60:.1f} minutes')
print('Selected:', best)
print('Reminder: selection on these folds makes the winning score optimistic.')
if not results.iloc[0].all_converged:
    raise RuntimeError('Selected configuration did not converge in every fold. Increase MAX_ITER and rerun.')
''')

md("""
## 4. Export OOF predictions, all-class margins, and diagnostics

`oof_predictions.csv` preserves the original four columns for compatibility. Fold IDs,
winning margin, and top-two diagnostics are in `oof_diagnostics.csv`. Score columns in
`oof_decision_scores.csv` are exact class labels; they are **uncalibrated SVC margins**,
not probabilities. Original-baseline scores are also exported for direct comparison.
""")
code(r'''
best_scores = oof_by_signature[signature(best)]
baseline_scores = oof_by_signature[signature(baseline)]
best_prediction = classes[best_scores.argmax(axis=1)]
base_prediction = classes[baseline_scores.argmax(axis=1)]
train[['id', 'prompt_id', 'model']].assign(prediction=best_prediction).to_csv(
    OUTPUT_DIR/'oof_predictions.csv', index=False)
train[['id', 'prompt_id', 'model']].assign(prediction=base_prediction).to_csv(
    OUTPUT_DIR/'baseline_oof_predictions.csv', index=False)
for prefix, score_matrix in [('', best_scores), ('baseline_', baseline_scores)]:
    score_frame = pd.DataFrame(score_matrix, columns=classes)
    score_frame.insert(0, 'fold', fold_ids)
    score_frame.insert(0, 'id', train.id.to_numpy())
    score_frame.to_csv(OUTPUT_DIR/f'{prefix}oof_decision_scores.csv', index=False)
    np.savez_compressed(OUTPUT_DIR/f'{prefix}oof_decision_scores.npz',
                        scores=score_matrix, classes=classes, ids=train.id.to_numpy(dtype=str), fold=fold_ids)

ranking = np.argsort(best_scores, axis=1)
top1, top2 = ranking[:, -1], ranking[:, -2]
diagnostics = assignments.assign(prediction=best_prediction, baseline_prediction=base_prediction,
    correct=(best_prediction == y), words=train.text.str.split().str.len(),
    runner_up=classes[top2], winning_score=best_scores[np.arange(len(train)), top1],
    margin=best_scores[np.arange(len(train)), top1]-best_scores[np.arange(len(train)), top2])
diagnostics.to_csv(OUTPUT_DIR/'oof_diagnostics.csv', index=False)

def class_metrics(prediction):
    matrix = confusion_matrix(y, prediction, labels=classes)
    support, predicted, correct = matrix.sum(axis=1), matrix.sum(axis=0), np.diag(matrix)
    return pd.DataFrame(dict(model=classes, true_count=support, predicted_count=predicted,
        correct=correct, prediction_share=predicted/len(train), recall=correct/support,
        precision=np.divide(correct, predicted, out=np.zeros(len(classes), dtype=float), where=predicted != 0)))

class_table = class_metrics(best_prediction)
base_table = class_metrics(base_prediction)
class_table['baseline_recall'] = base_table.recall
class_table['recall_change'] = class_table.recall - base_table.recall
class_table.to_csv(OUTPUT_DIR/'class_distribution.csv', index=False)
matrix = pd.DataFrame(confusion_matrix(y, best_prediction, labels=classes), index=classes, columns=classes)
matrix.index.name = 'actual_model'
matrix.to_csv(OUTPUT_DIR/'confusion_counts.csv')
matrix.div(matrix.sum(axis=1), axis=0).to_csv(OUTPUT_DIR/'confusion_recall_normalized.csv')

def family(label):
    return label.split('-')[0].split('3.')[0]  # gpt, gemini, claude, glm, qwen, kimi

actual_family = np.array([family(label) for label in y])
predicted_family = np.array([family(label) for label in best_prediction])
pd.crosstab(pd.Series(actual_family, name='actual_family'),
            pd.Series(predicted_family, name='predicted_family')).to_csv(OUTPUT_DIR/'family_confusion_counts.csv')
diagnostics.groupby('prompt_id').agg(rows=('id', 'size'), correct=('correct', 'sum'),
    accuracy=('correct', 'mean'), unique_predictions=('prediction', 'nunique')).to_csv(OUTPUT_DIR/'prompt_metrics.csv')
selected_folds = pd.DataFrame([r for r in fold_records if r['experiment'] == best['name']])
selected_folds[['fold', 'balanced_accuracy']].to_csv(OUTPUT_DIR/'cv_scores.csv', index=False)

summary = dict(selected_experiment=best['name'], rows=len(train),
    balanced_accuracy=float(balanced_accuracy_score(y, best_prediction)),
    baseline_balanced_accuracy=float(balanced_accuracy_score(y, base_prediction)),
    accuracy=float(np.mean(y == best_prediction)),
    family_accuracy=float(np.mean(actual_family == predicted_family)),
    baseline_errors_fixed=int(np.sum((base_prediction != y) & (best_prediction == y))),
    baseline_correct_lost=int(np.sum((base_prediction == y) & (best_prediction != y))),
    evaluation='Grouped development CV used for configuration selection; not an independent holdout.')
(OUTPUT_DIR/'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print('\nPer-class changes:')
print(class_table.sort_values('recall_change', ascending=False).to_string(index=False))
print('\n', classification_report(y, best_prediction, labels=classes, zero_division=0, digits=3))

fig, axes = plt.subplots(1, 2, figsize=(16, 8), layout='constrained')
order = np.argsort(class_table.recall.to_numpy())
pos = np.arange(len(classes))
axes[0].barh(pos-.18, base_table.recall.to_numpy()[order]*100, .36, label='Original baseline')
axes[0].barh(pos+.18, class_table.recall.to_numpy()[order]*100, .36, label='Selected configuration')
axes[0].set(yticks=pos, yticklabels=classes[order], xlabel='Recall (%)', title='OOF recall by model')
axes[0].legend()
axes[1].barh(pos-.18, class_table.true_count.to_numpy()[order], .36, label='Actual')
axes[1].barh(pos+.18, class_table.predicted_count.to_numpy()[order], .36, label='Predicted')
axes[1].set(yticks=pos, yticklabels=classes[order], xlabel='Rows', title='Selected prediction distribution')
axes[1].legend()
fig.savefig(OUTPUT_DIR/'oof_comparison.png', dpi=150)
plt.show()
''')

md("""
## 5. Fit the selected recipe on all training rows and write the submission

TF-IDF vocabularies and style scaling are refitted using all official rows plus external
passages when the selected recipe uses them, with the selected sample-weight scheme.
Test text is transformed with those fitted objects. The submission keeps test IDs in
their original order and uses exactly the required `id, model` columns.
""")
code(r'''
final_started = time.perf_counter()
fit_parts, test_parts = [], []
test_texts = test.text.astype(str).to_numpy()
final_texts, final_labels, final_weights = fitting_data(np.arange(len(train)), best['extra_share'], best['weight_mode'])
for kind, span, weight in feature_spec(best):
    if kind == 'style':
        extractor = StyleFeatures()
        scaler = StandardScaler()
        fit = sparse.csr_matrix(scaler.fit_transform(extractor.transform(final_texts)))
        transformed_test = sparse.csr_matrix(scaler.transform(extractor.transform(test_texts)))
    else:
        vectorizer = make_vectorizer(kind, span)
        fit = vectorizer.fit_transform(final_texts)
        transformed_test = vectorizer.transform(test_texts)
    fit_parts.append(fit if weight == 1.0 else fit * weight)
    test_parts.append(transformed_test if weight == 1.0 else transformed_test * weight)
final_fit = sparse.hstack(fit_parts, format='csr')
final_test = sparse.hstack(test_parts, format='csr')
final_model, messages = train_head(final_fit, final_labels, best['C'], final_weights)
if messages:
    raise RuntimeError('Final fit did not converge. Increase MAX_ITER and rerun.')
test_scores = aligned_scores(final_model, final_test)
submission = pd.DataFrame({'id': test.id, 'model': classes[test_scores.argmax(axis=1)]})
assert list(submission.columns) == ['id', 'model']
assert len(submission) == len(test) and submission.id.equals(test.id)
assert submission.id.is_unique and submission.notna().all().all()
assert submission.model.isin(classes).all()
submission.to_parquet(OUTPUT_DIR/'submission.parquet', index=False)
score_frame = pd.DataFrame(test_scores, columns=classes)
score_frame.insert(0, 'id', test.id.to_numpy())
score_frame.to_csv(OUTPUT_DIR/'test_decision_scores.csv', index=False)
(OUTPUT_DIR/'final_fit.json').write_text(json.dumps(dict(config=best, classes=classes.tolist(),
    features=final_fit.shape[1], official_rows=len(train), fitting_rows=len(final_labels),
    external_rows=len(final_labels)-len(train), n_iter=int(final_model.n_iter_), converged=True,
    seconds=time.perf_counter()-final_started), indent=2))
readback = pd.read_parquet(OUTPUT_DIR/'submission.parquet')
pd.testing.assert_frame_equal(readback, submission)
print('Saved and verified:', (OUTPUT_DIR/'submission.parquet').resolve())
print(f'Final fit and export: {time.perf_counter()-final_started:.1f}s')
print(submission.head().to_string(index=False))
''')
md("""
## Output files

- `submission.parquet`: upload this submission, or set it as the notebook's competition output.
- `experiment_summary.csv` and `experiment_fold_metrics.csv`: compare candidates and convergence.
- `best_config.json`, `run_settings.json`, and `final_fit.json`: reproduce the selected recipe.
- `oof_predictions.csv`, `oof_decision_scores.csv/.npz`, and baseline counterparts: label and margin analysis.
- `class_distribution.csv`, confusion tables, `prompt_metrics.csv`, and `oof_comparison.png`: error patterns.
- `fold_assignments.csv`, `fold_summary.csv`, `fold_class_counts.csv`, and `cv_scores.csv`: split audit.
- `oof_diagnostics.csv`: runner-up, winning margin, correctness, fold, and length for every row.
- `test_decision_scores.csv`: all-class test margins. `cache/`: reusable feature and fold-score checkpoints.
- `external_schema_audit.csv`: actual input columns, adapter selections and kept rows per file.
- `external_filter_summary.json`, `external_class_counts.csv`, `external_cleaned.parquet`: external-data audit and retained pool.

The interactive competition test file may contain only three examples. The same code
handles the hidden test file during the scoring rerun. A larger development CV score
is a candidate improvement; confirm extensive tuning on separate prompt groups.
""")

# Bind cached features to the generated implementation. Manual notebook edits also
# require FEATURE_VERSION to change, as stated in the notebook.
feature_code = '\n'.join(c['source'] for c in cells if c['cell_type'] == 'code'
                         and ('class StyleFeatures' in c['source'] or 'def make_vectorizer' in c['source']))
feature_hash = hashlib.sha256(feature_code.encode()).hexdigest()
for index, cell in enumerate(cells):
    cell['id'] = f'tuned-linearsvc-{index:02}'
    cell['source'] = cell['source'].replace('__FEATURE_CODE_HASH__', feature_hash)
    cell['source'] = cell['source'].replace('__EXTERNAL_HELPER_HASH__',
        hashlib.sha256((ROOT/'src/linearsvc_external.py').read_bytes()).hexdigest())

notebook = dict(cells=cells, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python', version='3.11'),
    kaggle=dict(accelerator='none', isInternetEnabled=False)), nbformat=4, nbformat_minor=5)
target = ROOT/'src/tuned_linearsvc.ipynb'
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(target)


if __name__ == '__main__':
    for cell in cells:
        if cell['cell_type'] == 'code':
            compile(cell['source'], str(target), 'exec')
    print(f'Validated Python syntax in {sum(c["cell_type"] == "code" for c in cells)} code cells.')
