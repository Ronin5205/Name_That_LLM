"""Validate dataset adapters and both notebooks; --smoke runs real small SVC fits.

Fixtures exercise known and alternative schemas; they do not certify remote dataset
versions. Actual headers and filtering counts are exported by each notebook at runtime.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import tempfile

import nbformat
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('linearsvc_external', ROOT/'src/linearsvc_external.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)


def fixtures(work, train):
    classes = sorted(train.model.unique())
    paths = {}
    shared_conflict = 'Conflicting passage ' + 'common scientific words and sentences ' * 12
    for number, (source, settings) in enumerate(helpers.EXTERNAL_SOURCES.items()):
        folder = work/'external'/source.split('/')[-1]
        folder.mkdir(parents=True)
        rows = [dict(text=f'External source {number} author {label}. ' +
            'A careful explanation uses ordinary language and provides clear reasons for its conclusion. '*5,
            model=label, prompt_id=f'ext_{number}_{i}', finish_reason='stop')
            for i, label in enumerate(classes)]
        rows += [dict(text=shared_conflict, model=classes[number % 2],
                      prompt_id=f'conflict_{number}', finish_reason='stop')]
        if number == 0:
            rows += [dict(text=train.text.iloc[0], model=train.model.iloc[0], prompt_id='blocked', finish_reason='stop'),
                     dict(text='Another answer to a blocked prompt. '+ 'words in a complete passage '*12,
                          model=classes[1], prompt_id='blocked', finish_reason='stop'),
                     dict(text='Truncated response. '+'extra words '*40,
                          model=classes[0], prompt_id='bad_finish', finish_reason='length'),
                     dict(text='Unknown author response. '+'extra words '*40,
                          model='not-a-class', prompt_id='bad_label', finish_reason='stop')]
        if number == 1:
            rows += [dict(text='Literal official prompt ID collision. '+'extra words '*40,
                          model=classes[0], prompt_id=train.prompt_id.iloc[0], finish_reason='stop')]
        frame = pd.DataFrame(rows)
        if number == 0:
            frame = frame.rename(columns={'model': 'label'})
        elif number == 1:
            frame = frame.rename(columns={'model': 'label', 'text': 'response', 'finish_reason': 'finish'})
        elif number == 2:
            frame = frame.drop(columns='finish_reason')
        elif number == 3:
            frame = frame.rename(columns={'model': 'model_name', 'text': 'passage', 'prompt_id': 'question_id'})
        path = folder/settings['files'][0]
        frame.to_csv(path, index=False)
        paths[source] = [path]
        pd.DataFrame({'description': ['metadata only']}).to_csv(folder/'metadata.csv', index=False)
    return paths


def check_adapters(work, train):
    paths = fixtures(work, train)
    inventory = helpers.external_header_inventory([work/'external'])
    assert len(inventory) == 10 and inventory.error.eq('').all()
    classes = sorted(train.model.unique())
    external, audit, summary = helpers.load_external_data(train, [work/'external'], classes)
    assert set(external.source) == set(helpers.EXTERNAL_SOURCES)
    assert set(external.model) == set(classes)
    assert not external.text_hash.duplicated().any()
    assert not set(external.text_hash) & set(train.text.map(helpers.passage_fingerprint))
    assert 'blocked' not in set(external.prompt_id)
    assert not set(external.prompt_id) & set(train.prompt_id)
    assert summary['conflicting_external_labels'] == 5
    assert summary['raw_prompt_id_matches'] == 1
    assert len(audit) == 10 and set(audit.status) == {'Adapted', 'Skipped metadata file: no passage/author column pair'}
    assert helpers.canonical_label('openai/GPT-5.5', classes) == 'gpt-5.5'
    assert helpers.canonical_label('gpt-5.6', classes) is None
    for mode in ['source_share', 'pooled_balanced']:
        weights = helpers.external_sample_weights(train.model, external.model, .5, mode)
        assert len(weights) == len(train)+len(external) and np.isfinite(weights).all() and weights.min() > 0
        np.testing.assert_allclose(weights.sum(), len(train))
        if mode == 'source_share':
            for label in classes:
                off = weights[:len(train)][train.model.to_numpy() == label].sum()
                ext = weights[len(train):][external.model.to_numpy() == label].sum()
                np.testing.assert_allclose(off, ext)
    assert helpers.shape_view('Hello ABC 42!') == 'Xxxxx XXX 00!'
    assert helpers.function_view('The galaxies are vast!') == 'the CONTENT are CONTENT !'
    print('PASS: five schema fixtures, metadata skipping, author aliases, finish filtering,')
    print('official overlap/prompt-group removal, conflicting labels, weights and engineered views.')
    return paths


def smoke_notebook(path, work, sample, test, external_paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    nb = nbformat.read(path, as_version=4)
    cells = [cell.source for cell in nb.cells if cell.cell_type == 'code']
    output = work/path.stem
    ns = {'__name__': '__smoke__'}
    source = cells[0].replace('DATA_DIR = None', f'DATA_DIR = Path({str(work)!r})')
    source = source.replace('OUTPUT_DIR = None', f'OUTPUT_DIR = Path({str(output)!r})')
    preflight = "try:\n    import pyarrow\nexcept ImportError as exc:\n    raise ImportError('Install pyarrow before training: %pip install pyarrow') from exc"
    captured = {}
    original_write, original_read = pd.DataFrame.to_parquet, pd.read_parquet
    real_parquet = importlib.util.find_spec('pyarrow') is not None
    if not real_parquet:
        assert preflight in source
        source = source.replace(preflight, "print('SMOKE: Parquet IO isolated; actual encoding is not tested.')")
        pd.DataFrame.to_parquet = lambda self, path, index=False: captured.update({str(path): self.copy(deep=True)})
        pd.read_parquet = lambda path: captured[str(path)].copy(deep=True)
    old_show = plt.show
    plt.show = lambda: plt.close('all')
    try:
        exec(compile(source, '<setup>', 'exec'), ns)
        ns.update(N_SPLITS=3, C_VALUES=[.5, .2], RETUNE_WINNER_C=False,
                  EXTERNAL_ROOTS=[work/'external'], EXTERNAL_FILES=external_paths,
                  CHAR_MAX_FEATURES=2000, WORD_MAX_FEATURES=1200,
                  SHAPE_MAX_FEATURES=600, FUNCTION_MAX_FEATURES=600, MAX_ITER=20000)
        for source in cells[1:]:
            exec(compile(source, str(path), 'exec'), ns)
            if source.startswith('FROZEN_FOLDS_CSV ='):
                ns['FROZEN_FOLDS_CSV'] = None  # Reduced fixture has 18 official prompts, not the full 150.
        assert ns['results'].all_converged.all()
        assert ns['submission'].id.tolist() == test.id.tolist()
        assert ns['baseline']['extra_share'] == 0
        assert any(c['extra_share'] > 0 for c in ns['experiments'])
        assert len(ns['external_data']) > 0
        assert ns['best_scores'].shape == (len(sample), 18)
        # Official-only baseline must preserve the original FeatureUnion's predictions.
        fit_idx, valid_idx = ns['splits'][0]
        vectorizer = ns['make_vectorizer']
        reference = Pipeline([
            ('features', FeatureUnion([('char', vectorizer('char', (3, 5))),
                ('word', vectorizer('word', (1, 3)))], transformer_weights={'char': 1., 'word': .7})),
            ('classifier', LinearSVC(C=.5, random_state=42, max_iter=20000, dual=True))])
        reference.fit(ns['texts'][fit_idx], ns['y'][fit_idx])
        np.testing.assert_allclose(reference.decision_function(ns['texts'][valid_idx]),
                                   ns['baseline_scores'][valid_idx], atol=1e-6)
        before = ns['baseline_scores'].copy()
        ns['run_candidates']([ns['baseline']])
        np.testing.assert_array_equal(before, ns['oof_by_signature'][ns['signature'](ns['baseline'])])
        assert all(record['resumed'] for record in ns['fold_records'][-3:])
        # Verify feature fitting uses external rows only for the pooled recipe.
        off_texts, _, _ = ns['fitting_data'](fit_idx, 0)
        pooled_texts, pooled_labels, pooled_weights = ns['fitting_data'](fit_idx, .5)
        assert len(off_texts) == len(fit_idx)
        assert len(pooled_texts) == len(fit_idx)+len(ns['external_data'])
        np.testing.assert_allclose(pooled_weights.sum(), len(fit_idx))
        assert len(pooled_labels) == len(pooled_texts)
        if 'engineered' in path.name:
            assert any(c['shape_weight'] and c['function_weight'] for c in ns['experiments'])
        print('PASS:', path.name, '| actual grouped SVC fits, baseline equivalence,')
        print('source weighting, OOF/test score alignment, cached resume, final fit, and submission checks.')
    finally:
        pd.DataFrame.to_parquet, pd.read_parquet = original_write, original_read
        plt.show = old_show
        plt.close('all')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    options = parser.parse_args()
    notebooks = [ROOT/'src/tuned_linearsvc.ipynb', ROOT/'src/feature_engineered_linearsvc.ipynb']
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
                assert cell.execution_count is None and not cell.outputs
    train = pd.read_csv(ROOT/'train.csv', dtype={'id': str, 'prompt_id': str})
    prompts = train.prompt_id.drop_duplicates().iloc[:18]
    sample = train[train.prompt_id.isin(prompts)].reset_index(drop=True)
    test = pd.read_csv(ROOT/'test.csv', dtype={'id': str})
    with tempfile.TemporaryDirectory(prefix='.external_svc_check_', dir=ROOT) as temp:
        work = Path(temp).resolve()
        assert ROOT.resolve() in work.parents
        sample.to_csv(work/'train.csv', index=False)
        test.to_csv(work/'test.csv', index=False)
        paths = check_adapters(work, sample)
        if options.smoke:
            for path in notebooks:
                smoke_notebook(path, work, sample, test, paths)
    print('PASS: both notebook schemas and Python syntax.')
    if not options.smoke:
        print('NOT RUN: classifier training; use --smoke in an environment with sklearn/scipy/matplotlib.')
    print('NOT RUN: full-data training or live Kaggle dataset schema verification.')
