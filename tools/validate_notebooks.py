"""Dependency-light validation; explicitly does not claim a model-training smoke test."""
from pathlib import Path
import ast
import importlib.util
import json
import re
import tempfile
import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('build_notebooks', ROOT/'tools/build_notebooks.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def extract(source, names, namespace):
    tree = ast.parse(source)
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<selected-helpers>', 'exec'), namespace)


def main():
    files = sorted((ROOT/'notebooks'/'individual').glob('[0-9][0-9]_*.ipynb'))
    assert len(files) == 17
    count = 0
    for path in files:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        assert 'Compute:' in nb.cells[0].source
        for cell in nb.cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
                assert not cell.outputs and cell.execution_count is None
                count += 1
                for n in ast.walk(ast.parse(cell.source)):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ['findall','split','sub','contains','search']:
                        if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                            # Ignore ordinary str.split/sub; compiling its literal is harmless.
                            re.compile(n.args[0].value)
        cfg = {}
        exec(nb.cells[2].source, cfg)
        assert 'CFG' in cfg or 'RELATED_PROMPTS' in cfg

    class Estimator:
        def __init__(self, **kwargs):
            for k, v in kwargs.items(): setattr(self, k, v)

    class Transformer:
        pass

    train = pd.read_csv(ROOT/'train.csv', dtype={'id': str, 'prompt_id': str})
    test = pd.read_csv(ROOT/'test.csv', dtype={'id': str})
    labels = np.array(sorted(train.model.unique()))
    namespace = dict(np=np, pd=pd, re=re, BaseEstimator=Estimator, TransformerMixin=Transformer,
        FUNCTION_WORDS=builder.COMMON.split("FUNCTION_WORDS = '")[1].split("'.split()")[0].split(),
        K=len(labels), softmax=__import__('scipy.special', fromlist=['softmax']).softmax)
    extract(builder.COMMON, ['NormalizeText', 'StyleFeatures', 'probabilities', 'submission'], namespace)
    texts = train.text.tolist()+test.text.tolist()+['', '...', 'A\n\nB\n- list\n```x```', '∑ x² — “yes”']
    for length_only in [True, False]:
        values = namespace['StyleFeatures'](length_only=length_only).transform(texts)
        assert len(values) == len(texts) and values.dtype == np.float32 and np.isfinite(values).all()
        print('Style features', values.shape)
    for mode in ['preserve', 'lower', 'whitespace', 'no_punctuation']:
        result = namespace['NormalizeText'](mode).transform(texts)
        assert len(result) == len(texts)
    assert namespace['NormalizeText']('preserve').transform(texts) == texts

    class Head:
        classes_ = np.array([7, 2])
        def predict_proba(self, X): return np.tile([.7, .3], (len(X), 1))
    p = namespace['probabilities'](Head(), ['a', 'b'])
    assert p.shape == (2,18) and p[0,7] == .7 and p[0,2] == .3 and np.allclose(p.sum(1),1)
    namespace.update(test=test, LABELS=labels)
    # Capture the parquet write to test the actual submission validation without a parquet engine.
    captured = []
    original = pd.DataFrame.to_parquet
    try:
        pd.DataFrame.to_parquet = lambda self, path, index=False: captured.append(self.copy())
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            namespace['WORK'] = Path(tmp)
            good = np.ones((len(test),18))/18
            result = namespace['submission'](good)
            assert result.id.tolist() == test.id.tolist() and len(captured) == 1
            for bad in [np.ones((1,18)), np.full((len(test),18), np.nan)]:
                try: namespace['submission'](bad)
                except AssertionError: pass
                else: raise AssertionError('Invalid score matrix accepted')
    finally:
        pd.DataFrame.to_parquet = original
    print(f'PASS: {len(files)} schemas; {count} code cells; preprocessing, probability mapping and submission checks.')
    print('NOT RUN: model training, GPU execution, or actual parquet encoding (dependencies/weights unavailable).')


if __name__ == '__main__':
    main()
