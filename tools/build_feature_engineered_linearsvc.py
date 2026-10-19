"""Build the engineered variant from the same audited external-data pipeline."""
from pathlib import Path
import copy
import json
import runpy
import textwrap


ROOT = Path(__file__).resolve().parents[1]
builder = runpy.run_path(str(ROOT/'tools/build_tuned_linearsvc.py'))
cells = copy.deepcopy(builder['cells'])
cells[0]['source'] = textwrap.dedent('''
    # Feature-engineered LinearSVC with five external datasets

    Run on **CPU** with the official competition data and these five attached datasets:
    `abdullah1afify/ntl-generations`, `dophuchung/ntl-proxy-generations`,
    `seyitkaangunes/ntl-extra-api-passages`, `zbigniewkirchner/ntl-extra-gpt-passages`,
    and `prvsiyan/prvsiyans-extended-name-that-llm-dataset`.

    The loader inspects actual headers, maps `label`/`model` and passage aliases,
    filters incomplete generations and invalid labels, and exports a schema audit.
    It removes duplicate passages, label conflicts, official-text overlap and
    identified official-prompt overlap. Raw formatting is preserved for features.
    No network or pretrained models are required. Dependencies: numpy, pandas,
    scipy, scikit-learn, matplotlib and pyarrow.

    This separate experiment adds **word-shape and function-word TF-IDF** to raw
    character/word n-grams, optionally adding standardized stylometry. It compares
    C, external-source loss shares and pooled class balancing over the exact saved
    official prompt folds. Official-only baseline and tuned anchors are included.
    Float32 sparse features reduce memory use. No Sinkhorn or forced test priors.

    Completed fits are cached using data/settings/helper-code fingerprints. OOF
    metrics are computed only on official rows. These are tuned development scores;
    external prompt identifiers alone cannot prove semantic prompt disjointness.
    ''').strip()+'\n'

for cell in cells:
    if cell['cell_type'] == 'markdown' and cell['source'].startswith('## 2.'):
        cell['source'] = textwrap.dedent('''
            ## 2. Engineered features and candidate settings

            Character 3-5 grams and word/punctuation 1-3 grams are joined by shape 2-6
            grams (letters masked while retaining word lengths/case) and function-word
            1-3 grams (content words replaced by CONTENT). Each TF-IDF block is normalized
            separately. Optional style counts are standardized on fitting rows only.

            The bounded search compares C=0.2/0.5/2/8, external class-loss shares
            0.25/0.5/0.75, a style block weighted 0.05, and pooled inverse-class weighting.
            The strongest recipe can receive the configured C retune. Official-only
            anchors preserve comparison with the previous experiments.
            ''').strip()+'\n'
    if cell['cell_type'] != 'code':
        continue
    source = cell['source']
    if 'DATA_DIR = None' in source:
        source = source.replace("Path.cwd()/'linearsvc_tuned_output'", "Path.cwd()/'linearsvc_engineered_output'")
        source = source.replace("TFIDF_DTYPE = np.float64", "TFIDF_DTYPE = np.float32")
        source = source.replace("C_VALUES = [0.5, 0.05, 0.2, 2.0, 8.0]", "C_VALUES = [0.2, 0.5, 2.0, 8.0]")
    if "experiments = [recipe('baseline'" in source:
        start = source.index("experiments = [recipe('baseline'")
        end = source.index("assert len({e['name']", start)
        source = source[:start]+textwrap.dedent('''
            experiments = [recipe('baseline', C=0.5, extra_share=0.0)]
            if RUN_TUNING:
                experiments += [recipe('official_tuned', C=2.0, style_weight=0.05, extra_share=0.0),
                                recipe('pooled_tuned', C=2.0, style_weight=0.05)]
                engineered = dict(shape_weight=0.5, function_weight=0.5)
                experiments += [recipe(f'engineered_C{c:g}', C=c, **engineered) for c in C_VALUES]
                experiments += [recipe(f'engineered_share_{share:g}', extra_share=share, **engineered)
                                for share in [0.25, 0.75]]
                experiments += [recipe('engineered_style_0.05', style_weight=0.05, **engineered),
                                recipe('engineered_pooled_balanced', weight_mode='pooled_balanced', **engineered)]
            ''').lstrip()+source[end:]
    if 'run_settings = dict(seed=SEED,' in source:
        source = source.replace('run_settings = dict(seed=SEED,',
                                "run_settings = dict(notebook_variant='engineered_v1', seed=SEED,")
    cell['source'] = source

for index, cell in enumerate(cells):
    cell['id'] = f'engineered-linearsvc-{index:02d}'
    if cell['cell_type'] == 'code':
        compile(cell['source'], 'feature_engineered_linearsvc.ipynb', 'exec')
notebook = copy.deepcopy(builder['notebook'])
notebook['cells'] = cells
target = ROOT/'src/feature_engineered_linearsvc.ipynb'
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
print(target)
