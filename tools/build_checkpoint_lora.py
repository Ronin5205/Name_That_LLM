"""Extract the supplied reference code and build a standalone continuation notebook."""
from pathlib import Path
import ast
import hashlib
import json
import textwrap


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = ROOT/'src/0-600-teach-the-model-remove-the-prompt.ipynb'


def build_reference():
    notebook = json.loads(REFERENCE_PATH.read_text(encoding='utf-8'))
    source = ''.join(notebook['cells'][2]['source'])
    tree = ast.parse(source)
    functions = {'softmax', 'shape_text', 'function_text', 'load_trunk', 'merge_lora', 'lora_features',
        '_lse', 'log_softmax', '_lw_shrinkage', '_shrunk', '_two_way', 'fit', 'transform',
        '_inj_mask', 'singleton_ll', 'joint_terms', 'joint_table', 'exact_marginals',
        'em_marginals', 'lam_g', 'group_logpost', 'scores'}
    constants = {'FUNCTION_WORDS', 'VIEWS', 'LABELS', 'K', 'DEFAULT', '_MASK', 'LAM_DIFF'}
    selected = [node for node in tree.body if
        isinstance(node, ast.FunctionDef) and node.name in functions or
        isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in constants
                                           for target in node.targets)]
    assert {node.name for node in selected if isinstance(node, ast.FunctionDef)} == functions
    header = '''"""Selected code copied from the user-supplied Teach the Model notebook.

Credits: Nishant Dahal (two-stage LoRA), prvsiyan (shared-prompt Gaussian),
and upstream authors credited in the original notebook. The supplied inference
assets/pool are CC BY-SA 4.0; retain their attribution and share-alike terms.
The original numerical function bodies below are unchanged.
Transformer and safetensors globals are configured by the calling pipeline.
"""
import itertools
import json
import os
import re
import numpy as np
import pandas as pd
import torch
from torch import nn

'''
    extracted = header+'\n\n'.join(ast.get_source_segment(source, node) for node in selected)+'\n'
    # ast.get_source_segment starts at def, excluding decorators. Preserve no_grad.
    for name in ['merge_lora', 'lora_features']:
        extracted = extracted.replace(f'def {name}(', f'@torch.no_grad()\ndef {name}(')
    compile(extracted, 'teach_model_reference.py', 'exec')
    (ROOT/'src/teach_model_reference.py').write_text(extracted, encoding='utf-8')
    return extracted, hashlib.sha256(source.encode()).hexdigest()


def build():
    reference, reference_hash = build_reference()
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, id=f'checkpoint-lora-{len(cells):02d}',
                    source=textwrap.dedent(source).strip()+'\n')
        if kind == 'code':
            compile(cell['source'], 'checkpoint_lora_classifier.ipynb', 'exec')
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
        # Continue the released two-stage LoRA classifiers

        Uses **nishantdahal/ntl-two-stage-lora** and the supplied **Teach the Model**
        notebook's architecture and numerical inference code. Reads `keep`, `layers`,
        `max_len`, label order, adapter configuration and head tensors from the actual
        checkpoint files. No new classification head or randomly initialized adapter.

        Attach the competition, `nishantdahal/ntl-two-stage-lora`, exact
        **Qwen3-8B-Base and Qwen3-14B-Base** weights, and the five added passage
        datasets. Standard LoRA, unquantized BF16, one sufficiently large CUDA GPU.
        Keep Kaggle's supplied CUDA PyTorch installation. Install only the additional
        packages in requirements-checkpoint-lora.txt before running offline, then
        restart the kernel before importing torch. This notebook does not install packages.

        Default continuation: one epoch on the released pool plus the five datasets
        (deduplicated), then two epochs on official train, using the documented two-stage
        learning rates and same-prompt triplets. Both released adapters and both heads
        are loaded before training. Original checkpoints already saw official train;
        this notebook makes **no new official-fold CV claim**. Inference-only mode is
        available to use the supplied checkpoints without further training.

        The selected reference SVC, centered heads, 8B Gaussian head and final Sinkhorn
        are retained. The separate 15% legacy ensemble requires many other assets and
        is not included. This is not a claim to reproduce the full 0.600 ensemble score.
        ''')
    add('markdown', '''
        Check PyTorch before loading the embedded reference. If this import fails,
        restart the Kaggle kernel/session and run this cell first, before any package
        installation cells. Do not try to repair a failed torch import by deleting
        individual entries from sys.modules. If it fails in a fresh session, run the
        standard-library-only diagnostic cell described in the README.
        ''')
    add('code', '''
        import torch

        print('PyTorch:', torch.__version__)
        print('Loaded from:', torch.__file__)
        print('CUDA build:', torch.version.cuda)
        print('GPU available:', torch.cuda.is_available())
        assert hasattr(torch, 'library'), 'Incomplete PyTorch import; restart the kernel/session.'
        assert torch.ones(1).sum().item() == 1
        ''')
    add('code', 'import sys\nimport types\nREFERENCE = types.ModuleType("teach_model_reference")\n'
        + 'sys.modules[REFERENCE.__name__] = REFERENCE\n'
        + 'REFERENCE_SOURCE = '+repr(reference)+'\n'
        + 'exec(compile(REFERENCE_SOURCE, "teach_model_reference", "exec"), REFERENCE.__dict__)\n'
        + 'REFERENCE_SOURCE_SHA256 = '+repr(reference_hash))
    source = (ROOT/'src/checkpoint_lora_classifier.py').read_text(encoding='utf-8')
    for section in source.split('# %% ')[1:]:
        title, body = section.split('\n', 1)
        if title.startswith('CLI'):
            continue
        add('markdown', title)
        add('code', body)
        if title.startswith('Imports'):
            add('code', '''
                CFG = CheckpointConfig(
                    mode='continue_train',  # 'inference': original supplied checkpoints.
                    input_root='/kaggle/input',
                    asset_dir='',           # Auto-find the directory containing pool_v1.parquet and both LoRAs.
                    base_dirs={},           # Optional explicit {'lora8b_v1': '/path/to/8b-base', ...}.
                    output_dir='/kaggle/working',
                    extra_files={},         # Optional source -> actual passage file(s) or dataset directory.
                    column_overrides={},    # Per source: {'text': ..., 'model': ..., 'prompt': ...}.
                    external_epochs=1,
                    official_epochs=2,
                    triplets_per_batch=6,
                    seed=42,
                )
                ''')
    add('code', 'RUN_DIR = run_checkpoint_classifier(CFG, reference=REFERENCE)\nprint(RUN_DIR)')
    add('markdown', '''
        Outputs: `submission.parquet`, ordered test scores, actual CSV schema/filter
        reports, merged public pool, training histories and compatible continued
        `lora8b_v1/` and `lora14b_v1/` checkpoint folders. Finished stages can be reused.
        Interrupted stages restart from the last finished stage; original assets lack
        optimizer state, so continuation starts a new optimizer for each stage.

        Training requires actual prompt identifiers/text for every retained public row.
        Missing prompt metadata causes an explicit error instead of invented groups.
        Source-local prompt IDs are namespaced; raw IDs are never assumed to match
        official IDs. Ineligible groups with fewer than three distinct authors are
        counted and excluded from triplet training, while remaining available to SVC.

        Attribution: Nishant Dahal; prvsiyan; all upstream authors credited in the
        supplied reference. Dataset/checkpoint bundle: CC BY-SA 4.0. Preserve the
        attached attribution file when redistributing derived artifacts.
        ''')
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3',
        language='python', name='python3'), language_info=dict(name='python', version='3.11'),
        kaggle=dict(accelerator='gpu', isInternetEnabled=False)), nbformat=4, nbformat_minor=5)
    target = ROOT/'src/checkpoint_lora_classifier.ipynb'
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    build()
