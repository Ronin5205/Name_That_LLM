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
        datasets. Standard unquantized LoRA, with decoder layers split across all
        visible CUDA GPUs by default. Native BF16 is selected when supported by all
        selected GPUs; otherwise FP16 with gradient scaling is used (including T4s).
        Complete prompt triplets are accumulated in small microbatches to retain the
        effective batch size while reducing activation memory. Models train sequentially.
        Keep Kaggle's supplied CUDA PyTorch installation. Install only the additional
        packages in requirements-checkpoint-lora.txt before running offline, then
        restart the kernel before importing torch. This notebook does not install packages.
        For unquantized LoRA, a scoped compatibility fallback skips PEFT's optional
        torchao dispatch if its version probe rejects an unused torchao installation.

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
        print('Visible CUDA GPUs:', torch.cuda.device_count())
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            print(index, properties.name, round(properties.total_memory / 2**30, 2), 'GiB',
                  'compute capability:', torch.cuda.get_device_capability(index))
        from importlib.metadata import version, PackageNotFoundError
        for package in ['transformers', 'peft', 'torchao']:
            try:
                print(package + ':', version(package))
            except PackageNotFoundError:
                print(package + ': not installed')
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
                    micro_triplets_per_batch=1,  # Three passages at a time; same effective batch.
                    parallelism='auto',          # Split layers across all visible GPUs.
                    gpu_ids=(),                  # Or (0, 1) to select two GPUs explicitly.
                    precision='auto',            # BF16 on capable GPUs, otherwise scaled FP16.
                    gpu_memory_reserve_gib=3.0,   # Space per GPU beyond frozen base weights.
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
    # Expand definitions and execution into independently rerunnable cells. Keep the
    # source module's CLI wrapper, but expose its stages directly in the notebook.
    compact_cells = cells
    cells = []

    def step(title, body, role='pipeline-definition'):
        add('markdown', '### '+title)
        add('code', body)
        cells[-1]['metadata']['tags'] = [role]

    def exact_node(source, node):
        decorators = getattr(node, 'decorator_list', [])
        first = min([node.lineno]+[item.lineno for item in decorators])
        return '\n'.join(source.splitlines()[first-1:node.end_lineno])

    def emit_definitions(source, prefix, role):
        pending = []

        def flush():
            if pending:
                step(prefix+' imports / constants', '\n\n'.join(pending), role)
                pending.clear()

        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                flush()
                if node.name in ['run_checkpoint_classifier', 'reference_predict']:
                    continue  # Their execution is expanded below.
                detail = (ast.get_docstring(node) or '').split('\n')[0]
                title = prefix+': `'+node.name+'`'+(' — '+detail if detail else '')
                step(title, exact_node(source, node), role)
            else:
                pending.append(exact_node(source, node))
        flush()

    module_tree = ast.parse(source)
    run_function = next(node for node in module_tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'run_checkpoint_classifier')
    prediction_function = next(node for node in module_tree.body if isinstance(node, ast.FunctionDef)
                               and node.name == 'reference_predict')

    def assigned(node, name):
        return isinstance(node, ast.Assign) and any(isinstance(item, ast.Name) and item.id == name
            for target in node.targets for item in ast.walk(target))

    def code_for(nodes):
        return ast.unparse(ast.fix_missing_locations(ast.Module(body=copy_nodes(nodes), type_ignores=[])))

    def copy_nodes(nodes):
        import copy
        return copy.deepcopy(nodes)

    def helper(name, args, body):
        signature = ast.arguments(posonlyargs=[], args=[ast.arg(arg=value) for value in args],
            vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
        function = ast.FunctionDef(name=name, args=signature, body=copy_nodes(body), decorator_list=[])
        return code_for([function])

    # Split reference_predict at original statement boundaries, retaining its math.
    predict_body = prediction_function.body
    xt_index = next(i for i, node in enumerate(predict_body) if assigned(node, 'xt'))
    member_index = next(i for i, node in enumerate(predict_body)
                        if i > xt_index and isinstance(node, ast.For) and isinstance(node.target, ast.Tuple))
    probability_index = next(i for i, node in enumerate(predict_body) if assigned(node, 'probability'))
    imports = [node for node in predict_body if isinstance(node, (ast.Import, ast.ImportFrom))]
    inference_helpers = [
        ('Fit and score the reference SVC', helper('_notebook_svc',
            ['reference', 'train', 'test', 'public'], predict_body[:xt_index]+[ast.Return(value=ast.Name(id='logit', ctx=ast.Load()))])),
        ('Infer same-prompt test groups', helper('_notebook_groups', ['test', 'output_dir'],
            imports+predict_body[xt_index:member_index]+[ast.Return(value=ast.Tuple(elts=[
                ast.Name(id='groups', ctx=ast.Load()), ast.Name(id='rows', ctx=ast.Load())], ctx=ast.Load()))])),
        ('Score one LoRA member and its centered/Gaussian heads', helper('_notebook_lora_member',
            ['reference', 'name', 'checkpoints', 'base_dirs', 'train', 'test', 'groups', 'rows'],
            ast.parse("labels = reference.LABELS\ny = train.model.map({label: i for i, label in enumerate(labels)}).to_numpy()\n"
                "specification = MEMBERS[name]\nlogit = np.zeros((len(test), len(labels)))").body
            +predict_body[member_index].body+[ast.Return(value=ast.Name(id='logit', ctx=ast.Load()))])),
        ('Balance probabilities and export the submission', helper('_notebook_export',
            ['reference', 'logit', 'test', 'output_dir'], ast.parse('labels = reference.LABELS').body
            +predict_body[probability_index:])),
    ]

    run_body = run_function.body
    positions = {name: next(i for i, node in enumerate(run_body) if assigned(node, name))
                 for name in ['assets', 'data_dir', 'public', 'metadata', 'run_dir', 'official', 'checkpoints', 'submission']}
    member_loop = next(node for node in run_body[positions['checkpoints']+1:] if isinstance(node, ast.For))

    class MemberReturn(ast.NodeTransformer):
        def visit_Continue(self, node):
            return ast.copy_location(ast.Return(value=None), node)

    member_body = [MemberReturn().visit(node) for node in copy_nodes(member_loop.body)]

    for cell in compact_cells:
        body = cell['source']
        if cell['cell_type'] == 'markdown':
            add('markdown', body.replace('embedded reference', 'readable reference cells'))
        elif 'REFERENCE = types.ModuleType' in body:
            emit_definitions(reference, 'Copied reference', 'reference-definition')
            names = sorted({node.name for node in ast.parse(reference).body if isinstance(node, ast.FunctionDef)}
                | {target.id for node in ast.parse(reference).body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)})
            step('Collect the readable reference functions',
                'import sys\nimport types\nREFERENCE = types.ModuleType("teach_model_reference")\n'
                'sys.modules[REFERENCE.__name__] = REFERENCE\n'
                'REFERENCE.__dict__.update({name: globals()[name] for name in '+repr(names)+'})\n'
                'REFERENCE_SOURCE_SHA256 = '+repr(reference_hash), 'reference-definition')
        elif body.startswith('RUN_DIR = run_checkpoint_classifier'):
            add('markdown', '''
                ## Execute one stage at a time

                Run these cells in order. After fixing an input path, rerun the failed
                cell and those below it; the reference definitions do not need rerunning.
                Training cells reuse completed stages. After changing CFG, restart this
                execution section so paths, data and the run hash are refreshed together.
                ''')
            step('Execution 1 — runtime and checkpoint asset directory',
                'cfg = CFG\nreference = REFERENCE\n'+code_for(run_body[:positions['data_dir']]), 'execution')
            step('Execution 2 — read and validate official train/test',
                code_for(run_body[positions['data_dir']:positions['public']]), 'execution')
            step('Execution 3 — inspect supplemental schemas and merge public data',
                code_for(run_body[positions['public']:positions['metadata']]), 'execution')
            # Hash setup, then one independent checkpoint/base selection cell per model.
            metadata_loop_index = next(i for i, node in enumerate(run_body[positions['metadata']:], positions['metadata'])
                                       if isinstance(node, ast.For))
            step('Execution 4 — initialize checkpoint metadata',
                code_for([run_body[positions['metadata']]]), 'execution')
            for name in ['lora8b_v1', 'lora14b_v1']:
                step('Execution 5 — inspect '+name+' and locate its full Base weights',
                    'name = '+repr(name)+'\n'+code_for(run_body[metadata_loop_index].body[:-1]), 'execution')
            member_loop_index = run_body.index(member_loop)
            hash_loop = ast.For(target=ast.Name(id='name', ctx=ast.Store()),
                iter=ast.Name(id='MEMBERS', ctx=ast.Load()),
                body=copy_nodes([run_body[metadata_loop_index].body[-1]]), orelse=[])
            step('Execution 6 — create output directory and save audited inputs',
                code_for(run_body[positions['metadata']+1:metadata_loop_index]+[hash_loop]
                         +run_body[metadata_loop_index+1:member_loop_index]), 'execution')
            step('Continuation helper — one model, with finished-stage resume',
                helper('_continue_notebook_member', ['name'], member_body), 'workflow-helper')
            for name in ['lora8b_v1', 'lora14b_v1']:
                step('Execution 7 — continue '+name+' on public data, then official data',
                    '_continue_notebook_member('+repr(name)+')\nprint(checkpoints['+repr(name)+'])', 'execution')
            for title, function in inference_helpers:
                step('Inference helper — '+title, function, 'workflow-helper')
            step('Execution 8 — fit and score the four-view SVC',
                'SVC_LOGIT = _notebook_svc(reference, train, test, public)\nprint(SVC_LOGIT.shape)', 'execution')
            step('Execution 9 — infer test groups',
                'TEST_GROUPS, TWIN_ROWS = _notebook_groups(test, run_dir)\nprint("Grouped rows:", int(TWIN_ROWS.sum()))', 'execution')
            for name, variable in [('lora8b_v1', 'LORA8_LOGIT'), ('lora14b_v1', 'LORA14_LOGIT')]:
                step('Execution 10 — '+name+' prediction', variable+' = _notebook_lora_member(\n'
                    '    reference, '+repr(name)+', checkpoints, base_dirs, train, test, TEST_GROUPS, TWIN_ROWS\n'
                    ')\nprint('+variable+'.shape)', 'execution')
            step('Execution 11 — combine, balance and export',
                'submission = _notebook_export(reference, SVC_LOGIT + LORA8_LOGIT + LORA14_LOGIT, test, run_dir)\n'
                +code_for(run_body[positions['submission']+1:-1])+'\nRUN_DIR = run_dir\nprint(RUN_DIR)', 'execution')
        elif body.startswith('import torch'):
            step('Environment — PyTorch import check', body, 'environment')
        elif body.startswith('CFG = CheckpointConfig'):
            step('Configuration — edit input paths and training settings here', body, 'configuration')
        else:
            emit_definitions(body, 'Pipeline', 'pipeline-definition')

    # Config is defined before the helper functions. Insert the diagnostic immediately
    # before execution, after inspect_base_inputs has been defined.
    execution_start = next(i for i, cell in enumerate(cells) if cell['cell_type'] == 'code'
                           and cell['metadata'].get('tags') == ['execution'])
    inventory_cells = [
        dict(cell_type='markdown', metadata={}, source='### Input inventory — attached model configs\n'),
        dict(cell_type='code', metadata={'tags': ['diagnostic']}, execution_count=None, outputs=[],
             source='BASE_INPUT_INVENTORY = inspect_base_inputs(CFG.input_root)\nprint(json.dumps(BASE_INPUT_INVENTORY, indent=2))\n'),
    ]
    cells[execution_start-1:execution_start-1] = inventory_cells
    for index, cell in enumerate(cells):
        cell['id'] = f'checkpoint-lora-{index:03d}'
        if cell['cell_type'] == 'code':
            compile(cell['source'], 'checkpoint_lora_classifier.ipynb', 'exec')
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3',
        language='python', name='python3'), language_info=dict(name='python', version='3.11'),
        kaggle=dict(accelerator='gpu', isInternetEnabled=False)), nbformat=4, nbformat_minor=5)
    target = ROOT/'src/checkpoint_lora_classifier.ipynb'
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    build()
