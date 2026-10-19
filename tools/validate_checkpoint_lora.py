"""CPU checks for reference parity, data handling, triplets and the two-head loss.

Requires torch/numpy/pandas/nbformat; Gaussian tests additionally use sklearn.
Does not claim actual released-checkpoint loading or full GPU continuation.
"""
from pathlib import Path
import ast
import builtins
import dis
import inspect
import importlib.util
import json
import sys
import tempfile

import nbformat
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rejected(action):
    try:
        action()
    except (AssertionError, ValueError, FileNotFoundError):
        return
    raise AssertionError('Invalid input was accepted.')


def main():
    model = import_file('checkpoint_lora_cpu_checks', ROOT/'src/checkpoint_lora_classifier.py')
    reference = import_file('teach_model_reference_cpu_checks', ROOT/'src/teach_model_reference.py')
    labels = reference.LABELS
    notebook = nbformat.read(ROOT/'src/checkpoint_lora_classifier.ipynb', as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, 'checkpoint_lora_classifier.ipynb', 'exec')
            assert cell.execution_count is None and not cell.outputs
    original_nb = json.loads((ROOT/'src/0-600-teach-the-model-remove-the-prompt.ipynb').read_text(encoding='utf-8'))
    original = {node.name: node for node in ast.parse(''.join(original_nb['cells'][2]['source'])).body
                if isinstance(node, ast.FunctionDef)}
    copied = {node.name: node for node in ast.parse((ROOT/'src/teach_model_reference.py').read_text(encoding='utf-8')).body
              if isinstance(node, ast.FunctionDef)}
    for name, node in copied.items():
        assert ast.dump(node, include_attributes=False) == ast.dump(original[name], include_attributes=False), name
    print('PASS: every copied reference function has an identical AST, including decorators.')
    runtime_globals = {'AutoConfig', 'AutoModel', 'AutoTokenizer', 'load_file'}
    for name in copied:
        function = inspect.unwrap(getattr(reference, name))
        globals_used = {instruction.argval for instruction in dis.get_instructions(function)
                        if instruction.opname == 'LOAD_GLOBAL'}
        missing = globals_used-set(function.__globals__)-set(vars(builtins))-runtime_globals
        assert not missing, (name, missing)
    assert reference.shape_text('HELLO world!') == 'X x!'
    assert reference.function_text('The galaxies are vast!') == 'the CONTENT are CONTENT !'
    print('PASS: copied reference imports and runtime global dependencies, including re/json/os.')
    import types
    readable_module = types.ModuleType('checkpoint_readable_notebook_checks')
    sys.modules[readable_module.__name__] = readable_module
    embedded_namespace = readable_module.__dict__
    for cell in notebook.cells:
        if cell.cell_type == 'code' and set(cell.metadata.get('tags', [])) & {
                'reference-definition', 'pipeline-definition', 'configuration', 'workflow-helper'}:
            assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'exec'
                           for node in ast.walk(ast.parse(cell.source)))
            exec(compile(cell.source, '<readable-definition-cell>', 'exec'), embedded_namespace)
    embedded_reference = embedded_namespace['REFERENCE']
    assert sys.modules[embedded_reference.__name__] is embedded_reference
    assert embedded_reference.shape_text('HELLO world!') == 'X x!'
    assert embedded_reference.function_text('The galaxies are vast!') == 'the CONTENT are CONTENT !'
    assert '_continue_notebook_member' in embedded_namespace and '_notebook_export' in embedded_namespace
    print('PASS: all readable definition/config/helper cells execute; no embedded exec strings.')

    hidden, layers = 6, list(range(1, 9))
    heads = model.ReferenceHeads(hidden, layers, labels)
    metadata = dict(labels=labels, cfg=dict(keep=8, layers=layers, max_len=447))
    adapter = dict(r=16, lora_alpha=32, lora_dropout=.05, bias='none', task_type='FEATURE_EXTRACTION')
    shapes = {key: tuple(value.shape) for key, value in heads.state_dict().items()}
    assert model.validate_metadata(metadata, adapter, shapes, labels) == hidden
    rejected(lambda: model.validate_metadata(dict(metadata, labels=labels[::-1]), adapter, shapes, labels))
    rejected(lambda: model.validate_metadata(metadata, dict(adapter, r=8), shapes, labels))
    broken = dict(shapes, **{'plain.weight': (18, 47)})
    rejected(lambda: model.validate_metadata(metadata, adapter, broken, labels))
    assert model.adapter_key('base_model.model.layers.2.self_attn.q_proj.lora_A.weight') == (
        'layers.2.self_attn.q_proj.lora_A.weight')
    assert model.adapter_key('base_model.model.layers.2.self_attn.q_proj.lora_A.default.weight') == (
        'layers.2.self_attn.q_proj.lora_A.weight')
    print('PASS: metadata/head shape validation, label ordering and adapter key matching.')

    with tempfile.TemporaryDirectory(prefix='.base_input_checks_', dir=ROOT) as temp:
        work = Path(temp).resolve()
        assert ROOT.resolve() in work.parents
        arbitrary = work/'models'/'renamed-export'/'transformers'/'default'/'1'
        arbitrary.mkdir(parents=True)
        base_config = dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36,
                           _name_or_path='Qwen/Qwen3-8B-Base')
        (arbitrary/'config.json').write_text(json.dumps(base_config))
        (arbitrary/'model.safetensors').touch()  # Structural discovery only, not actual tensor loading.
        instructed = work/'post-trained-model'
        instructed.mkdir()
        (instructed/'config.json').write_text(json.dumps(dict(base_config, _name_or_path='Qwen/Qwen3-8B')))
        (instructed/'model.safetensors').touch()
        cfg = model.CheckpointConfig(input_root=str(work), output_dir=str(work/'output'))
        inventory = model.inspect_base_inputs(work)
        assert model.resolve_base_path(cfg, 'lora8b_v1', 4096, inventory) == arbitrary
        rejected(lambda: model.resolve_base_path(cfg, 'lora14b_v1', 5120, inventory))
        (arbitrary/'model.safetensors').unlink()
        inventory = model.inspect_base_inputs(work)
        rejected(lambda: model.resolve_base_path(cfg, 'lora8b_v1', 4096, inventory))
        cfg.base_dirs['lora8b_v1'] = str(arbitrary)
        rejected(lambda: model.resolve_base_path(cfg, 'lora8b_v1', 4096, inventory))
        (arbitrary/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'x': 'model-00001-of-00001.safetensors'}}))
        assert not model.base_weight_files_present(arbitrary)
        (arbitrary/'model-00001-of-00001.safetensors').touch()
        assert model.base_weight_files_present(arbitrary)
        assert model.resolve_base_path(cfg, 'lora8b_v1', 4096, inventory) == arbitrary
    print('PASS: model discovery under renamed folders, config identity, missing weights/shards and Base-vs-posttrained separation.')

    torch.manual_seed(42)
    states = tuple(torch.randn(18, 5, hidden, requires_grad=True) for _ in range(9))
    mask = torch.tensor([[1, 1, 1, 1, 0]]*18)
    before = heads.features(states, mask)
    changed = [value.detach().clone() for value in states]
    for value in changed:
        value[:, 0] += 999
        value[:, 4] -= 999
    torch.testing.assert_close(before, heads.features(changed, mask))
    targets = torch.arange(18)
    loss, plain, centered = heads.triplet_loss(before, targets)
    torch.testing.assert_close(loss, plain+centered)
    loss.backward()
    for layer in layers:
        assert states[layer].grad[:, 0].abs().sum().item() == 0
        assert states[layer].grad[:, 4].abs().sum().item() == 0
        assert states[layer].grad[:, 1:4].abs().sum().item() > 0
    for key, parameter in heads.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), key
    fixed = before.detach()
    optimizer = torch.optim.AdamW(heads.parameters(), lr=.03)
    initial = heads.triplet_loss(fixed, targets)[0].item()
    for _ in range(20):
        optimizer.zero_grad()
        value = heads.triplet_loss(fixed, targets)[0]
        value.backward()
        optimizer.step()
    assert heads.triplet_loss(fixed, targets)[0].item() < initial
    print('PASS: first-token/padding exclusion, eight-layer pooling, gradients and real two-head optimization.')

    frame = pd.DataFrame([dict(text=f'{group}-{index}', model=labels[index % count], prompt_key=group)
        for group, count, size in [('a', 5, 8), ('b', 3, 5), ('ineligible', 2, 4)] for index in range(size)])
    sampler = model.PromptTriplets(frame, triplets_per_batch=2, seed=42)
    batches = sampler.batches(0)
    assert batches == sampler.batches(0)
    seen = set()
    for batch in batches:
        assert len(batch) % 3 == 0 and len(batch) <= 6
        for start in range(0, len(batch), 3):
            rows = frame.iloc[batch[start:start+3]]
            assert rows.prompt_key.nunique() == 1 and rows.model.nunique() == 3
            seen.update(batch[start:start+3])
    assert seen == set(frame.index[frame.prompt_key.ne('ineligible')])
    rejected(lambda: model.PromptTriplets(frame[frame.prompt_key.eq('ineligible')].reset_index(drop=True)))
    print('PASS: deterministic same-prompt triplets, distinct authors, complete eligible-row coverage.')

    words = 'A clear response considers evidence and explains the reasoning behind each conclusion. '*5
    raw = pd.DataFrame(dict(text=[words, words, words, None], label=[labels[0], labels[1], 'unknown', labels[2]],
                            prompt_id=['p001', 'p001', 'p002', 'p003'], finish_reason=['stop', 'length', 'stop', 'stop']))
    a, report = model.read_passages(raw, 'source_a', labels, supplemental=True)
    b, _ = model.read_passages(raw, 'source_b', labels, supplemental=True)
    assert len(a) == 1 and report['label_column'] == 'label'
    assert a.prompt_key.iloc[0] != b.prompt_key.iloc[0]  # No assumed shared ID namespace.
    curated, _ = model.read_passages(raw.iloc[:2], 'released_pool', labels, supplemental=False)
    assert len(curated) == 2  # The already-curated pool is not finish-filtered again.
    rejected(lambda: model.read_passages(raw.rename(columns={'text': 'unmapped'}), 'bad', labels))
    print('PASS: actual-column adaptation, stop filter, invalid rows, explicit schema errors and source namespaces.')

    with tempfile.TemporaryDirectory(prefix='.checkpoint_lora_checks_', dir=ROOT) as temp:
        work = Path(temp).resolve()
        assert ROOT.resolve() in work.parents
        pool = pd.DataFrame([dict(text=f'Pool author {label}. '+words, model=label, prompt_id=f'pool_{i//6}')
                             for i, label in enumerate(labels)])
        extra_files = {}
        for source, filename in model.EXTRA_SPECS.items():
            folder = work/source.split('/')[-1]
            folder.mkdir()
            data = pd.DataFrame([dict(text=f'{source} author {label}. '+words, model=label, prompt_id='p001')
                                 for label in labels[:3]])
            if source.startswith(('abdullah', 'dophuchung')):
                data = data.rename(columns={'model': 'label'})
            path = folder/(filename or 'actual_export_with_an_unexpected_name.csv')
            data.to_csv(path, index=False)
            extra_files[source] = str(path)
            if source.startswith('zbigniewkirchner/'):
                pd.DataFrame({'description': ['not a passage file']}).to_csv(folder/'metadata.csv', index=False)
                del extra_files[source]  # Exercise actual-folder/column discovery, not a filename override.
        official = pd.DataFrame(dict(text=['Official passage. '+words], model=[labels[0]], prompt_id=['p001']))
        cfg = model.CheckpointConfig(input_root=str(work), extra_files=extra_files)
        old_read = pd.read_parquet
        try:
            pd.read_parquet = lambda path: pool.copy()  # Explicitly isolate unavailable Parquet IO.
            merged, audits = model.load_public_data(cfg, work, official, labels)
            assert len(merged) == 33 and len(audits) == 6
            assert set(merged.model) == set(labels) and merged.prompt_key.ne('').all()
            resolved = model.resolve_extra_files(cfg, 'zbigniewkirchner/ntl-extra-gpt-passages', None, labels)
            assert len(resolved) == 1 and resolved[0].name == 'actual_export_with_an_unexpected_name.csv'
            missing_prompt = pool.drop(columns='prompt_id')
            pd.read_parquet = lambda path: missing_prompt.copy()
            rejected(lambda: model.load_public_data(cfg, work, official, labels))
        finally:
            pd.read_parquet = old_read
    print('PASS: all five CSV ingestion paths, actual filename/column discovery, metadata-file skipping, and missing-prompt rejection.')

    # The copied Gaussian is executed on numerical fixtures, not supplied-checkpoint features.
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(18), 5)
    prompts = np.repeat(np.arange(5), 18)
    x = rng.normal(size=(90, 12))+rng.normal(size=(18, 12))[y]+rng.normal(size=(5, 12))[prompts]
    params = reference.fit(x, y, prompts, dict(d=6))
    probabilities = np.exp(reference.scores(x[:3], np.array([0, 0, 1]), params))
    assert probabilities.shape == (3, 18) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-10)
    print('PASS: copied Gaussian fit and exact grouped probabilities on numerical fixtures.')

    # Compare the split notebook inference against the source wrapper. LoRA features
    # are deterministic numerical fixtures; SVC/Gaussian/grouping/balancing execute.
    import hashlib
    with tempfile.TemporaryDirectory(prefix='.split_inference_checks_', dir=ROOT) as temp:
        work = Path(temp).resolve()
        assert ROOT.resolve() in work.parents
        original_out, split_out = work/'original', work/'split'
        original_out.mkdir()
        split_out.mkdir()
        official = pd.DataFrame([dict(id=f'o{prompt}_{i}', prompt_id=f'p{prompt}', model=label,
            text=f'Official author {label} prompt {prompt}. '+words) for prompt in range(5)
            for i, label in enumerate(labels)])
        public = pd.DataFrame([dict(text=f'Public author {label}. '+words, model=label) for label in labels])
        test = pd.DataFrame([dict(id=f't{i:03d}', text=(f'topic_{i//3} '*45)+f' response_{i}') for i in range(54)])
        checkpoints = {name: work/name for name in model.MEMBERS}
        bases = {name: work/(name+'_base') for name in model.MEMBERS}

        def numerical_features(folder, base, texts, batch_size):
            seed = 8 if Path(folder).name == 'lora8b_v1' else 14
            features = np.array([np.random.default_rng(int(hashlib.sha256(
                (str(seed)+text).encode()).hexdigest()[:12], 16)).normal(size=12) for text in texts], dtype=np.float32)
            rng = np.random.default_rng(seed)
            readouts = {name: rng.normal(scale=.1, size=shape).astype(np.float32) for name, shape in {
                'plain.weight': (18, 12), 'plain.bias': (18,),
                'centered.weight': (18, 12), 'centered.bias': (18,)}.items()}
            return features, readouts

        original_features = reference.lora_features
        original_write = pd.DataFrame.to_parquet
        try:
            reference.lora_features = numerical_features
            pd.DataFrame.to_parquet = lambda self, path, index=False: None  # Encoding is explicitly not tested.
            expected = model.reference_predict(reference, checkpoints, bases, official, test, public, original_out)
            svc_logit = embedded_namespace['_notebook_svc'](reference, official, test, public)
            groups, rows = embedded_namespace['_notebook_groups'](test, split_out)
            assert rows.all() and len(np.unique(groups)) == 18
            parts = [embedded_namespace['_notebook_lora_member'](reference, name, checkpoints, bases,
                official, test, groups, rows) for name in model.MEMBERS]
            actual = embedded_namespace['_notebook_export'](reference, svc_logit+parts[0]+parts[1], test, split_out)
            pd.testing.assert_frame_equal(expected, actual)
            expected_prob = pd.read_csv(original_out/'test_probabilities.csv')[labels].to_numpy()
            actual_prob = pd.read_csv(split_out/'test_probabilities.csv')[labels].to_numpy()
            np.testing.assert_allclose(expected_prob, actual_prob, atol=1e-10, rtol=1e-10)
        finally:
            reference.lora_features = original_features
            pd.DataFrame.to_parquet = original_write
    print('PASS: split inference matches original SVC/group/Gaussian/LoRA-head/Sinkhorn probabilities and labels on numerical fixtures.')
    print('NOT RUN: actual released assets, PEFT/base-model load, BF16 GPU training or real Parquet encoding.')


if __name__ == '__main__':
    main()
