"""Continue Nishant Dahal's released LoRAs using the supplied reference architecture.

Inference functions are copied separately by tools/build_checkpoint_lora.py.
No official-fold CV is claimed: the supplied checkpoints already trained on official data.
"""

# %% Imports and settings
from dataclasses import dataclass, field, asdict
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


@dataclass
class CheckpointConfig:
    mode: str = 'continue_train'
    input_root: str = '/kaggle/input'
    asset_dir: str = ''
    base_dirs: dict = field(default_factory=dict)
    output_dir: str = 'checkpoint_lora_output'
    data_dir: str = ''
    extra_files: dict = field(default_factory=dict)
    column_overrides: dict = field(default_factory=dict)
    external_epochs: int = 1
    official_epochs: int = 2
    triplets_per_batch: int = 6
    external_lora_lr: float = 1e-4
    external_head_lr: float = 1e-3
    official_lora_lr: float = 5e-5
    official_head_lr: float = 5e-4
    warmup_ratio: float = 0.10
    weight_decay: float = 0.01
    seed: int = 42
    device: str = 'cuda:0'
    parallelism: str = 'auto'  # Split decoder layers across all selected GPUs; 'single' disables it.
    gpu_ids: tuple = ()        # Empty selects every visible CUDA GPU.
    precision: str = 'auto'    # Native BF16 when all selected GPUs support it, otherwise FP16.
    gpu_memory_reserve_gib: float = 3.0  # Per-GPU space for activations, adapters and optimizer.
    micro_triplets_per_batch: int = 1   # Accumulate to triplets_per_batch before each optimizer step.
    gradient_checkpointing: bool = True
    verify_reference_parity: bool = True
    resume_finished_stages: bool = True


EXTRA_SPECS = {
    'abdullah1afify/ntl-generations': 'ntl_generations.csv',
    'dophuchung/ntl-proxy-generations': 'ntl_proxy_generations.csv',
    'seyitkaangunes/ntl-extra-api-passages': 'ntl_extra_passages_claude.csv',
    'zbigniewkirchner/ntl-extra-gpt-passages': None,  # Inspect its actual files; no verified fixed filename.
    'prvsiyan/prvsiyans-extended-name-that-llm-dataset': 'passages_clean.csv',
}
MEMBERS = {
    'lora8b_v1': dict(plain_weight=0.226, twin_weight=0.079, batch_size=16,
                      hidden_size=4096, full_layers=36, base_name='Qwen3-8B-Base'),
    'lora14b_v1': dict(plain_weight=0.429, twin_weight=0.150, batch_size=8,
                       hidden_size=5120, full_layers=40, base_name='Qwen3-14B-Base'),
}


# %% Inspect the actual assets and data schemas
def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require_unique(paths, description):
    paths = sorted(set(Path(p) for p in paths))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {description}; found {[str(p) for p in paths]}. Set its explicit path.')
    return paths[0]


def find_assets(cfg):
    if cfg.asset_dir:
        root = Path(cfg.asset_dir)
    else:
        root = require_unique([p.parent for p in Path(cfg.input_root).rglob('pool_v1.parquet')
            if all((p.parent/name/'meta.json').is_file() for name in MEMBERS)], 'checkpoint asset directory')
    for name in MEMBERS:
        for relative in ['meta.json', 'heads.safetensors', 'adapter/adapter_config.json',
                         'adapter/adapter_model.safetensors']:
            if not (root/name/relative).is_file():
                raise FileNotFoundError(root/name/relative)
    if not (root/'pool_v1.parquet').is_file():
        raise FileNotFoundError(root/'pool_v1.parquet')
    return root


def validate_metadata(meta, adapter, head_shapes, expected_labels):
    assert meta['labels'] == list(expected_labels), 'Checkpoint label order differs from the supplied reference.'
    settings = meta['cfg']
    for key in ['keep', 'layers', 'max_len']:
        assert key in settings, f'Missing required checkpoint metadata: {key}'
    layers = settings['layers']
    assert len(layers) == 8 and len(set(layers)) == 8
    assert all(isinstance(layer, int) and 0 < layer <= settings['keep'] for layer in layers)
    assert isinstance(settings['max_len'], int) and settings['max_len'] > 0
    assert adapter['r'] == 16 and adapter['lora_alpha'] == 32, 'Dataset description and adapter configuration disagree.'
    assert 'lora_dropout' in adapter, 'Read the actual adapter dropout instead of substituting a library default.'
    assert not adapter.get('use_dora', False) and not adapter.get('use_rslora', False)
    assert not adapter.get('rank_pattern') and not adapter.get('alpha_pattern')
    assert adapter.get('bias', 'none') == 'none'
    assert adapter.get('task_type') in [None, 'FEATURE_EXTRACTION'], (
        'Unexpected adapter task wrapper; inspect adapter_config.json rather than replacing the architecture.')
    assert head_shapes['plain.weight'][0] == len(expected_labels)
    hidden = head_shapes['plain.weight'][1] // len(layers)
    expected = {'plain.weight': (len(expected_labels), hidden*len(layers)),
                'plain.bias': (len(expected_labels),),
                'centered.weight': (len(expected_labels), hidden*len(layers)),
                'centered.bias': (len(expected_labels),)}
    for i in range(len(layers)):
        expected[f'norms.{i}.weight'] = (hidden,)
        expected[f'norms.{i}.bias'] = (hidden,)
    assert head_shapes == expected, f'Checkpoint head tensor layout differs: {head_shapes}'
    return hidden


def inspect_checkpoint(folder, labels):
    from safetensors import safe_open
    meta = read_json(folder/'meta.json')
    adapter = read_json(folder/'adapter/adapter_config.json')
    with safe_open(folder/'heads.safetensors', framework='pt', device='cpu') as weights:
        shapes = {key: tuple(weights.get_slice(key).get_shape()) for key in weights.keys()}
    hidden = validate_metadata(meta, adapter, shapes, labels)
    print(folder.name, json.dumps(dict(cfg=meta['cfg'], labels=meta['labels'], adapter=adapter,
                                      head_shapes=shapes), indent=2))
    return meta, hidden


def base_weight_files_present(folder):
    folder = Path(folder)
    for index_name in ['model.safetensors.index.json', 'pytorch_model.bin.index.json']:
        if (folder/index_name).is_file():
            index = read_json(folder/index_name)
            shards = set(index.get('weight_map', {}).values())
            return bool(shards) and all((folder/shard).is_file() for shard in shards)
    return (folder/'model.safetensors').is_file() or (folder/'pytorch_model.bin').is_file()


def inspect_base_inputs(input_root):
    inventory = []
    for path in sorted(Path(input_root).rglob('config.json')):
        try:
            data = read_json(path)
            inventory.append(dict(path=str(path.parent), model_type=data.get('model_type'),
                hidden_size=data.get('hidden_size'), num_hidden_layers=data.get('num_hidden_layers'),
                declared_name=data.get('_name_or_path', data.get('name_or_path', '')),
                quantized=bool(data.get('quantization_config')),
                weights_present=base_weight_files_present(path.parent)))
        except (ValueError, OSError, TypeError) as exc:
            inventory.append(dict(path=str(path.parent), error=str(exc)))
    return inventory


def resolve_base_path(cfg, name, hidden, inventory):
    specification = MEMBERS[name]
    if name in cfg.base_dirs:
        path = Path(cfg.base_dirs[name])
        data = read_json(path/'config.json')
        assert data.get('model_type') == 'qwen3' and data.get('hidden_size') == hidden
        assert data.get('num_hidden_layers') == specification['full_layers']
        assert not data.get('quantization_config'), 'Attach unquantized Base weights.'
        if not base_weight_files_present(path):
            raise FileNotFoundError(f'{path}: full model weights/shards are missing; adapters alone are insufficient.')
        return path
    matching = [row for row in inventory if row.get('model_type') == 'qwen3'
                and row.get('hidden_size') == hidden
                and row.get('num_hidden_layers') == specification['full_layers']
                and row.get('weights_present') and not row.get('quantized')]
    # Architecture does not distinguish pretrained Base from post-trained weights.
    # Automatic selection therefore also needs Base identity in the actual path/config.
    markers = [specification['base_name'].lower(), specification['base_name'].lower().replace('qwen3-', '')]
    candidates = [Path(row['path']) for row in matching if any(marker in
        (row['path']+' '+str(row.get('declared_name', ''))).lower().replace('_', '-') for marker in markers)]
    if len(candidates) == 1:
        return candidates[0]
    if not matching:
        message = (f'No complete unquantized Qwen3 model with hidden_size={hidden} and '
            f'{specification["full_layers"]} layers was found. Attach the full '
            f'{specification["base_name"]} Transformers weights, not just the LoRA adapter.')
    else:
        message = ('Matching architectures exist, but the exact Base model is unnamed or ambiguous. '
            'After confirming which attached input is the pretrained Base, set '
            f'CFG.base_dirs[{name!r}] to its actual printed directory. Candidates: {matching}')
    raise ValueError(message+' See the printed inventory and base_input_inventory.json.')


def find_base_checkpoint(cfg, name, hidden):
    from transformers import AutoConfig
    specification = MEMBERS[name]
    inventory = inspect_base_inputs(cfg.input_root)
    print('ACTUAL BASE-MODEL INPUTS:', json.dumps(inventory, indent=2))
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.output_dir)/'base_input_inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    path = resolve_base_path(cfg, name, hidden, inventory)
    base = AutoConfig.from_pretrained(path, local_files_only=True)
    assert base.model_type == 'qwen3' and base.hidden_size == hidden
    assert base.num_hidden_layers == specification['full_layers']
    assert not getattr(base, 'quantization_config', None), 'Attach the unquantized Base weights for ordinary LoRA.'
    print('Base checkpoint:', path)
    return path


def read_passages(frame, source, labels, override=None, supplemental=False):
    override = override or {}
    columns = list(frame.columns)
    text_column = override.get('text', 'text')
    if 'model' in override:
        label_column = override['model']
    else:
        candidates = [column for column in ['model', 'label'] if column in frame]
        if not candidates:
            raise ValueError(f'{source}: set column_overrides model field; actual columns: {columns}')
        label_column = max(candidates, key=lambda column: int(frame[column].isin(labels).sum()))
        for other in candidates:
            both = frame[other].isin(labels) & frame[label_column].isin(labels)
            assert frame.loc[both, other].equals(frame.loc[both, label_column]), f'{source}: conflicting model/label values'
    if text_column not in frame or label_column not in frame:
        raise ValueError(f'{source}: configured text/model columns missing; actual columns: {columns}')
    prompt_column = override.get('prompt')
    if prompt_column is None:
        prompt_column = next((column for column in ['prompt_key', 'prompt_id', 'prompt_text', 'prompt']
                              if column in frame), None)
    if prompt_column is not None and prompt_column not in frame:
        raise ValueError(f'{source}: configured prompt field {prompt_column!r} is absent; actual columns: {columns}')
    valid = frame[text_column].notna() & frame[label_column].isin(labels)
    finish_columns = [column for column in ['finish_reason', 'finish'] if column in frame] if supplemental else []
    for column in finish_columns:
        valid &= frame[column].eq('stop')  # Same completion filter as the supplied reference loader.
    text = frame[text_column].fillna('').astype(str)
    if supplemental:
        # Copied from the reference's supplemental-passage ingestion.
        text = text.map(lambda t: re.sub(r'\s+', ' ', re.sub(r'^\*\*(.*)\*\*$', r'\1', t.strip())).strip())
        valid &= text.str.split().str.len().between(30, 300)
    valid &= text.str.strip().ne('')
    out = pd.DataFrame({'text': text, 'model': frame[label_column], 'source': source})
    prompt = frame[prompt_column].fillna('').astype(str) if prompt_column else pd.Series('', index=frame.index)
    # Separate source-local ID namespaces; no claim that equal raw IDs identify equal prompts.
    out['prompt_key'] = [source+'::'+p if p.strip() else '' for p in prompt]
    out = out.loc[valid].reset_index(drop=True)
    report = dict(source=source, columns=columns, text_column=text_column, label_column=label_column,
                  prompt_column=prompt_column, finish_columns=finish_columns,
                  raw_rows=len(frame), kept_rows=len(out), missing_prompt_rows=int(out.prompt_key.eq('').sum()))
    print('DATA SCHEMA:', json.dumps(report))
    return out, report


def resolve_extra_files(cfg, source, expected_filename, labels):
    """Prefer explicit paths or source-owned folders; inspect actual passage columns."""
    root = Path(cfg.input_root)
    override = cfg.column_overrides.get(source, {})
    explicit = source in cfg.extra_files
    if explicit:
        supplied = cfg.extra_files[source]
        candidates = [Path(supplied)] if isinstance(supplied, (str, Path)) else [Path(p) for p in supplied]
        candidates = [child for path in candidates for child in (
            [path] if path.is_file() else sorted(path.rglob('*.csv'))+sorted(path.rglob('*.parquet'))
            if path.is_dir() else [])]
    else:
        slug = source.split('/')[-1]
        directories = ([root] if root.is_dir() and root.name == slug else [])
        directories += [path for path in root.rglob(slug) if path.is_dir()]
        candidates = [path for directory in directories
                      for path in sorted(directory.rglob('*.csv'))+sorted(directory.rglob('*.parquet'))]
        if not candidates and expected_filename:
            candidates = list(root.rglob(expected_filename))
    paths, inventory = [], []
    for path in sorted(set(candidates)):
        sample = pd.read_parquet(path).head(0) if path.suffix.lower() == '.parquet' else pd.read_csv(path, nrows=0)
        columns = list(sample.columns)
        text_column = override.get('text', 'text')
        label_columns = [override['model']] if 'model' in override else ['model', 'label']
        valid = text_column in sample and any(column in sample for column in label_columns)
        inventory.append(dict(file=str(path), columns=columns, usable_passages=bool(valid)))
        if valid:
            paths.append(path)
    print('SOURCE FILE INSPECTION:', source, json.dumps(inventory, indent=2))
    if not paths:
        all_csvs = [str(path) for path in root.rglob('*.csv')]
        raise ValueError(f'{source}: no passage file found in its attached dataset directory. '
            f'Inspected: {inventory}. Available CSVs: {all_csvs}. '
            f'Set CFG.extra_files[{source!r}] to the actual file or dataset directory; '
            'set column_overrides if its passage/author columns have different names.')
    if explicit and len(paths) != len(set(candidates)) and any(path.is_file() for path in candidates):
        print('Skipped explicit metadata/non-passage files:', [row for row in inventory if not row['usable_passages']])
    return paths


def load_public_data(cfg, assets, train, labels):
    frames, reports = [], []
    pool, report = read_passages(pd.read_parquet(assets/'pool_v1.parquet'), 'released_pool', labels,
                                cfg.column_overrides.get('released_pool'))
    frames.append(pool)
    reports.append(report)
    for source, filename in EXTRA_SPECS.items():
        paths = resolve_extra_files(cfg, source, filename, labels)
        for path in paths:
            raw = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)
            part, report = read_passages(raw, source, labels,
                cfg.column_overrides.get(source), supplemental=True)
            if part.empty:
                raise ValueError(f'{source}: no usable completed passages in {path}; schema/filter report: {report}')
            frames.append(part)
            reports.append(dict(report, file=str(path)))
    combined = pd.concat(frames, ignore_index=True)
    conflict = combined.groupby('text').model.transform('nunique').gt(1)
    if conflict.any():
        raise ValueError(f'{int(conflict.sum())} public rows have identical text and conflicting author labels. '
                         'Resolve their source labels before continuation.')
    # The reference pool excludes official text; apply the same condition to the added rows.
    official_clean = set(train.text.astype(str).map(
        lambda t: re.sub(r'\s+', ' ', re.sub(r'^\*\*(.*)\*\*$', r'\1', t.strip())).strip()))
    normalized = combined.text.map(lambda t: re.sub(r'\s+', ' ', t).strip())
    combined = combined.loc[~normalized.isin(official_clean)].copy()
    combined['_dedup'] = combined.text.map(lambda t: re.sub(r'\s+', ' ', t).strip())
    normalized_conflicts = combined.groupby('_dedup').model.transform('nunique').gt(1)
    if normalized_conflicts.any():
        raise ValueError('Whitespace-equivalent public passages have conflicting labels; inspect the input datasets.')
    combined = combined.drop_duplicates('_dedup').drop(columns='_dedup').reset_index(drop=True)
    if cfg.mode == 'continue_train' and combined.prompt_key.eq('').any():
        missing = combined.loc[combined.prompt_key.eq(''), 'source'].value_counts().to_dict()
        raise ValueError(f'Actual prompt metadata is required for reference triplet training: {missing}. '
                         'Set column_overrides[source]["prompt"] to the real prompt column; no artificial groups are made.')
    print('Merged public pool:', len(combined), '| retained rows by source:', combined.source.value_counts().to_dict())
    assert len(combined) and set(combined.model) == set(labels)
    return combined, reports


# %% Same-prompt triplets and the original two-head architecture
class PromptTriplets:
    """Cover eligible rows; fill incomplete triples only from the same actual prompt."""
    def __init__(self, frame, triplets_per_batch=6, seed=42):
        self.frame = frame.reset_index(drop=True)
        self.triplets_per_batch = triplets_per_batch
        self.seed = seed
        self.groups = [np.asarray(indices) for _, indices in self.frame.groupby('prompt_key', sort=False).groups.items()
                       if self.frame.loc[indices, 'model'].nunique() >= 3]
        if not self.groups:
            raise ValueError('No actual prompt groups have three distinct author labels for triplet training.')
        eligible = np.concatenate(self.groups)
        print('Triplet-eligible rows:', len(eligible), '/', len(frame),
              '| excluded (<3 distinct authors):', len(frame)-len(eligible))

    def batches(self, epoch):
        rng = np.random.default_rng(self.seed+epoch)
        triples = []
        for indices in self.groups:
            buckets = {}
            for index in rng.permutation(indices):
                buckets.setdefault(self.frame.model.iloc[index], []).append(int(index))
            all_rows = {label: list(values) for label, values in buckets.items()}
            while any(buckets.values()):
                available = [label for label, values in buckets.items() if values]
                rng.shuffle(available)
                selected = available[:3]
                fill = [label for label in buckets if label not in selected]
                rng.shuffle(fill)
                selected += fill[:3-len(selected)]
                triple = [buckets[label].pop() if buckets[label] else int(rng.choice(all_rows[label]))
                          for label in selected]
                assert len(triple) == 3
                triples.append(triple)
        rng.shuffle(triples)
        return [sum(triples[start:start+self.triplets_per_batch], [])
                for start in range(0, len(triples), self.triplets_per_batch)]


class TokenPassages(Dataset):
    def __init__(self, frame, tokenizer, max_length, labels):
        self.frame = frame.reset_index(drop=True)
        self.label_to_id = {label: i for i, label in enumerate(labels)}
        ids = tokenizer(self.frame.text.tolist(), add_special_tokens=False,
                        truncation=True, max_length=max_length)['input_ids']
        assert tokenizer.eos_token_id is not None
        self.ids = [row+[tokenizer.eos_token_id] for row in ids]

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        return dict(input_ids=self.ids[index], label=self.label_to_id[self.frame.model.iloc[index]],
                    prompt=self.frame.prompt_key.iloc[index])


def collate_triplets(rows, tokenizer):
    assert len(rows) % 3 == 0
    for start in range(0, len(rows), 3):
        triple = rows[start:start+3]
        assert len({row['prompt'] for row in triple}) == 1
        assert len({row['label'] for row in triple}) == 3
    batch = tokenizer.pad({'input_ids': [row['input_ids'] for row in rows]}, return_tensors='pt')
    batch['labels'] = torch.tensor([row['label'] for row in rows], dtype=torch.long)
    return batch


class ReferenceHeads(nn.Module):
    def __init__(self, hidden, layers, labels):
        super().__init__()
        self.layers = list(layers)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in layers])
        self.plain = nn.Linear(hidden*len(layers), len(labels))
        self.centered = nn.Linear(hidden*len(layers), len(labels))

    def features(self, hidden_states, attention_mask):
        masks, features = {}, []
        for layer, norm in zip(self.layers, self.norms):
            state = hidden_states[layer]
            if state.device not in masks:
                mask = attention_mask.to(state.device).unsqueeze(-1).float().clone()
                mask[:, 0] = 0  # Identical to the supplied reference.
                masks[state.device] = (mask, mask.sum(1).clamp(min=1))
            mask, denominator = masks[state.device]
            pooled = (state.float()*mask).sum(1)/denominator
            # Transfer only pooled vectors; .to preserves gradients across devices.
            features.append(norm(pooled.to(norm.weight.device)))
        return torch.cat(features, dim=-1)

    def triplet_loss(self, features, labels, class_weights=None):
        grouped = features.reshape(-1, 3, features.shape[1])
        centered = (grouped-grouped.mean(1, keepdim=True)).reshape_as(features)
        plain_loss = F.cross_entropy(self.plain(features), labels, weight=class_weights)
        center_loss = F.cross_entropy(self.centered(centered), labels, weight=class_weights)
        return plain_loss+center_loss, plain_loss, center_loss


def adapter_key(key):
    for kind in ['lora_A', 'lora_B']:
        marker = f'.{kind}.'
        if marker in key:
            module = key.split(marker)[0]
            if 'layers.' not in module:
                raise ValueError(f'Unexpected adapter target outside decoder layers: {key}')
            return module[module.index('layers.'):]+f'.{kind}.weight'
    return None


def verify_loaded_adapter(model, path):
    from safetensors.torch import load_file
    saved = load_file(str(path/'adapter_model.safetensors'))
    expected = {adapter_key(key): value for key, value in saved.items()}
    assert None not in expected and len(expected) == len(saved), 'Unsupported additional adapter tensors.'
    loaded = {adapter_key(key): value for key, value in model.named_parameters() if adapter_key(key) is not None}
    assert set(expected) == set(loaded), 'PEFT adapter keys do not match the released checkpoint.'
    for key, value in expected.items():
        actual = loaded[key].detach().cpu()
        torch.testing.assert_close(actual, value.to(actual.dtype), rtol=0, atol=0)


def training_devices(cfg):
    """Select visible GPUs in a stable order, with cfg.device as the primary GPU."""
    if cfg.parallelism not in ['auto', 'single']:
        raise ValueError('parallelism must be auto or single.')
    count = torch.cuda.device_count()
    primary = torch.device(cfg.device)
    if primary.type != 'cuda' or count == 0:
        raise ValueError('Training requires at least one CUDA GPU.')
    primary = primary.index if primary.index is not None else torch.cuda.current_device()
    if not 0 <= primary < count:
        raise ValueError(f'Invalid primary CUDA device: {cfg.device}')
    devices = list(cfg.gpu_ids) if cfg.gpu_ids else list(range(count))
    if len(set(devices)) != len(devices) or any(type(i) is not int or not 0 <= i < count for i in devices):
        raise ValueError(f'gpu_ids must be unique visible CUDA indices; found {devices}, visible count {count}.')
    if cfg.parallelism == 'single':
        devices = [devices[0] if cfg.gpu_ids else primary]
    elif primary in devices:
        devices = [primary]+[i for i in devices if i != primary]
    if any(not 0 <= i < count for i in devices):
        raise ValueError(f'Invalid primary CUDA device: {cfg.device}')
    return devices


def training_dtype(cfg, devices):
    """Choose native BF16 or scaled FP16, including older Kaggle CUDA GPUs."""
    if cfg.precision not in ['auto', 'bf16', 'fp16']:
        raise ValueError('precision must be auto, bf16 or fp16.')
    native_bf16 = all(torch.cuda.get_device_capability(i)[0] >= 8 for i in devices)
    if cfg.precision == 'bf16' and not native_bf16:
        raise ValueError('Selected GPUs lack native BF16; use precision=auto or fp16.')
    return torch.bfloat16 if cfg.precision != 'fp16' and native_bf16 else torch.float16


def qwen_training_device_map(config, devices, free_bytes, reserve_gib):
    """Balance whole decoder layers by weight bytes, reserving training memory."""
    if reserve_gib < 0 or not devices or len(set(devices)) != len(devices):
        raise ValueError('Expected distinct GPU indices and a nonnegative memory reserve.')
    hidden = config.hidden_size
    head_dim = getattr(config, 'head_dim', None) or hidden//config.num_attention_heads
    layer_parameters = (2*hidden*config.num_attention_heads*head_dim
        + 2*hidden*config.num_key_value_heads*head_dim
        + 3*hidden*config.intermediate_size + 2*hidden + 2*head_dim)
    if getattr(config, 'attention_bias', False):
        layer_parameters += (config.num_attention_heads+2*config.num_key_value_heads)*head_dim+hidden
    layer_bytes = 2*layer_parameters  # BF16 and FP16 both use two bytes per frozen weight.
    budgets = {i: int(free_bytes[i]-reserve_gib*2**30) for i in devices}
    used = {i: 0 for i in devices}
    used[devices[0]] = 2*config.vocab_size*hidden
    if any(budgets[i] <= 0 or used[i] > budgets[i] for i in devices):
        raise ValueError('Insufficient free GPU memory for embeddings and the training reserve.')
    counts = {i: 0 for i in devices}
    for _ in range(config.num_hidden_layers):
        candidates = [i for i in devices if used[i]+layer_bytes <= budgets[i]]
        if not candidates:
            raise ValueError('Frozen model weights do not fit on the selected GPUs after reserving '
                             'training memory. Use more/larger GPUs or review gpu_memory_reserve_gib.')
        chosen = min(candidates, key=lambda i: (used[i]+layer_bytes)/budgets[i])
        counts[chosen] += 1
        used[chosen] += layer_bytes
    mapping = {'embed_tokens': devices[0], 'rotary_emb': devices[0]}
    offset = 0
    for device in devices:
        for layer in range(offset, offset+counts[device]):
            mapping[f'layers.{layer}'] = device
        offset += counts[device]
    mapping['norm'] = mapping[f'layers.{config.num_hidden_layers-1}']
    return mapping


def move_training_tensors(value, device):
    """Recursively transfer decoder inputs without detaching the autograd graph."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(move_training_tensors(item, device) for item in value)
    if isinstance(value, list):
        return [move_training_tensors(item, device) for item in value]
    if isinstance(value, dict):
        return {key: move_training_tensors(item, device) for key, item in value.items()}
    return value


def move_decoder_inputs(module, args, kwargs):
    device = next(module.parameters()).device
    return move_training_tensors(args, device), move_training_tensors(kwargs, device)


def install_training_device_hooks(model):
    """Replace checkpoint-loader dispatch hooks with differentiable layer transfers."""
    from accelerate.hooks import remove_hook_from_module
    remove_hook_from_module(model, recurse=True)
    for handle in getattr(model, '_training_device_handles', []):
        handle.remove()
    model._training_device_handles = [layer.register_forward_pre_hook(move_decoder_inputs, with_kwargs=True)
                                      for layer in model.layers]


def checkpoint_training_layer(function, *args, device, **kwargs):
    """Move inputs before checkpointing so dropout RNG is saved on the layer's GPU."""
    from torch.utils.checkpoint import checkpoint
    return checkpoint(function, *move_training_tensors(args, device), use_reentrant=False,
                      **move_training_tensors(kwargs, device))


def configure_training_checkpointing(trunk, enabled):
    if enabled:
        from functools import partial
        trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        trunk.enable_input_require_grads()
        for layer in trunk.get_base_model().layers:
            layer._gradient_checkpointing_func = partial(checkpoint_training_layer,
                                                        device=next(layer.parameters()).device)


def load_dense_peft_adapter(trunk, adapter_dir):
    """Load dense LoRA despite an incompatible, unused optional torchao install."""
    from contextlib import nullcontext
    from unittest.mock import patch
    import warnings
    from peft import PeftModel
    from peft.tuners.lora import torchao as torchao_backend

    if getattr(trunk, 'is_quantized', False) or getattr(trunk.config, 'quantization_config', None):
        raise ValueError('This loader requires an unquantized base model.')
    backend_context = nullcontext()
    try:
        torchao_backend.is_torchao_available()
    except ImportError as exc:
        if 'Found an incompatible version of torchao' not in str(exc):
            raise
        warnings.warn(f'{exc}. Skipping optional torchao dispatch for unquantized LoRA.',
                      RuntimeWarning, stacklevel=2)
        # PEFT's dispatcher imports this function by name; patch that local binding.
        # Restore it even if adapter loading fails. Do not change torch or torchao.
        backend_context = patch.object(torchao_backend, 'is_torchao_available', return_value=False)
    with backend_context:
        return PeftModel.from_pretrained(trunk, adapter_dir, is_trainable=True, local_files_only=True)


def load_trainable_checkpoint(folder, base_dir, cfg):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    meta = read_json(folder/'meta.json')
    settings, labels = meta['cfg'], meta['labels']
    config = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    hidden = config.hidden_size
    config.num_hidden_layers, config.use_cache = settings['keep'], False
    if getattr(config, 'layer_types', None) is not None:
        config.layer_types = config.layer_types[:settings['keep']]
    devices = training_devices(cfg)
    dtype = training_dtype(cfg, devices)
    gc.collect()
    torch.cuda.empty_cache()
    mapping = qwen_training_device_map(config, devices,
        {i: torch.cuda.mem_get_info(i)[0] for i in devices}, cfg.gpu_memory_reserve_gib)
    print('Training precision:', dtype, 'device map:', json.dumps(mapping), flush=True)
    # An explicit GPU-only map streams weights directly to their target GPUs.
    # Remove loader hooks before training; our layer hooks preserve autograd.
    trunk = AutoModel.from_pretrained(base_dir, config=config, torch_dtype=dtype,
        local_files_only=True, attn_implementation='sdpa', device_map=mapping, low_cpu_mem_usage=True)
    from accelerate.hooks import remove_hook_from_module
    remove_hook_from_module(trunk, recurse=True)
    trunk.norm = nn.Identity()  # Checkpoint was trained with its final RMSNorm disabled.
    trunk = load_dense_peft_adapter(trunk, folder/'adapter')
    verify_loaded_adapter(trunk, folder/'adapter')
    trainable = [name for name, value in trunk.named_parameters() if value.requires_grad]
    assert trainable and all('lora_A.' in name or 'lora_B.' in name for name in trainable)
    install_training_device_hooks(trunk.get_base_model())
    configure_training_checkpointing(trunk, cfg.gradient_checkpointing)
    heads = ReferenceHeads(hidden, settings['layers'], labels).float().to(f'cuda:{devices[0]}')
    heads.load_state_dict(load_file(str(folder/'heads.safetensors')), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id is not None
    return trunk, heads, tokenizer, meta


@torch.no_grad()
def peft_features(trunk, heads, tokenizer, texts, max_length, device):
    trunk.eval()
    heads.eval()
    ids = tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=max_length)['input_ids']
    ids = [row+[tokenizer.eos_token_id] for row in ids]
    batch = tokenizer.pad({'input_ids': ids}, return_tensors='pt').to(trunk.get_input_embeddings().weight.device)
    hidden = trunk(**batch, output_hidden_states=True, use_cache=False).hidden_states
    return heads.features(hidden, batch['attention_mask']).cpu().numpy()


# %% Continuation with the documented two-stage loss and learning rates
def train_stage(trunk, heads, tokenizer, meta, frame, cfg, phase):
    from transformers import get_cosine_schedule_with_warmup
    external = phase == 'external'
    epochs = cfg.external_epochs if external else cfg.official_epochs
    assert epochs > 0
    sampler = PromptTriplets(frame, cfg.triplets_per_batch, cfg.seed)
    epoch_batches = [sampler.batches(epoch) for epoch in range(epochs)]
    dataset = TokenPassages(frame, tokenizer, meta['cfg']['max_len'], meta['labels'])
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in trunk.parameters() if p.requires_grad],
             lr=cfg.external_lora_lr if external else cfg.official_lora_lr),
        dict(params=heads.parameters(), lr=cfg.external_head_lr if external else cfg.official_head_lr),
    ], weight_decay=cfg.weight_decay)
    steps = sum(map(len, epoch_batches))
    scheduler = get_cosine_schedule_with_warmup(optimizer,
        num_warmup_steps=int(steps*cfg.warmup_ratio), num_training_steps=steps)
    dtype = training_dtype(cfg, training_devices(cfg))
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    input_device = trunk.get_input_embeddings().weight.device
    head_device = heads.plain.weight.device
    if cfg.micro_triplets_per_batch < 1:
        raise ValueError('micro_triplets_per_batch must be positive.')
    class_weights = None
    if external:
        eligible = np.unique(np.concatenate(sampler.groups))
        counts = frame.iloc[eligible].model.value_counts().reindex(meta['labels'], fill_value=0).to_numpy()
        if (counts == 0).any():
            raise ValueError('A model class is absent from eligible external triplets; inspect source prompt metadata.')
        class_weights = torch.tensor(len(eligible)/(len(counts)*counts), dtype=torch.float32, device=head_device)
    history = []
    for epoch, batches in enumerate(epoch_batches, 1):
        loader = DataLoader(dataset, batch_sampler=batches, num_workers=0,
                            collate_fn=lambda rows: collate_triplets(rows, tokenizer))
        trunk.train()
        heads.train()
        sums = np.zeros(3)
        for step, batch in enumerate(loader, 1):
            # Keep the effective batch on CPU; only one or more complete triplets
            # occupy activation memory at a time. Centering never splits a triplet.
            labels = batch.pop('labels').to(head_device)
            total_weight = class_weights[labels].sum() if class_weights is not None else len(labels)
            optimizer.zero_grad(set_to_none=True)
            batch_losses = np.zeros(3)
            micro_size = 3*cfg.micro_triplets_per_batch
            for start in range(0, len(labels), micro_size):
                stop = min(start+micro_size, len(labels))
                micro_labels = labels[start:stop]
                micro = {key: value[start:stop].to(input_device) for key, value in batch.items()}
                # Padding length need only cover this microbatch, not the whole effective batch.
                length = int(micro['attention_mask'].sum(1).max().item())
                micro = {key: value[:, :length] for key, value in micro.items()}
                with torch.autocast(device_type='cuda', dtype=dtype):
                    hidden = trunk(**micro, output_hidden_states=True, use_cache=False).hidden_states
                features = heads.features(hidden, micro['attention_mask'])
                loss, plain, centered = heads.triplet_loss(features, micro_labels, class_weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss in {phase}, epoch {epoch}, step {step}')
                weight = (class_weights[micro_labels].sum()/total_weight if class_weights is not None
                          else (stop-start)/total_weight)
                scaler.scale(loss*weight).backward()
                factor = float(weight)
                batch_losses += factor*np.array([loss.item(), plain.item(), centered.item()])
                del hidden, features, loss, plain, centered, micro, micro_labels, weight
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:  # Do not advance after an FP16 overflow skip.
                scheduler.step()
            sums += batch_losses
            if step == 1 or step % 25 == 0 or step == len(batches):
                print(f'{phase} epoch {epoch}/{epochs} step {step}/{len(batches)} '
                      f'loss={batch_losses[0]:.5f}', flush=True)
            del batch, labels, total_weight
        history.append(dict(phase=phase, epoch=epoch, steps=len(batches),
            loss=float(sums[0]/len(batches)), plain_loss=float(sums[1]/len(batches)),
            centered_loss=float(sums[2]/len(batches))))
    del optimizer, scheduler, scaler
    return history


def save_checkpoint(folder, trunk, heads, tokenizer, meta, history):
    from safetensors.torch import save_file, load_file
    folder.mkdir(parents=True, exist_ok=True)
    trunk.save_pretrained(folder/'adapter', safe_serialization=True)
    tensors = {key: value.detach().cpu().contiguous() for key, value in heads.state_dict().items()}
    save_file(tensors, str(folder/'heads.safetensors'))
    for key, value in load_file(str(folder/'heads.safetensors')).items():
        torch.testing.assert_close(value, tensors[key], rtol=0, atol=0)
    verify_loaded_adapter(trunk, folder/'adapter')
    tokenizer.save_pretrained(folder/'tokenizer')
    updated = copy.deepcopy(meta)
    updated['continuation'] = dict(source='nishantdahal/ntl-two-stage-lora', history=history,
        device_map=getattr(trunk, 'hf_device_map', {}),
        precision=str(trunk.get_input_embeddings().weight.dtype),
        evaluation='No independent official CV: released checkpoints already trained on all official rows.')
    (folder/'meta.json').write_text(json.dumps(updated, indent=2), encoding='utf-8')
    (folder/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


# %% Copied reference inference: SVC, LoRA heads, Gaussian groups, and Sinkhorn
def reference_predict(reference, checkpoints, base_dirs, train, test, public, output_dir):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    labels = reference.LABELS
    label_to_id = {label: i for i, label in enumerate(labels)}
    y = train.model.map(label_to_id).to_numpy()
    fit_texts = train.text.astype(str).tolist()+public.text.tolist()
    fit_y = np.r_[y, public.model.map(label_to_id).to_numpy()]
    a, b = [], []
    for view, lo, hi, max_features, weight in reference.VIEWS:
        prep = reference.shape_text if view == 'shape' else reference.function_text if view == 'function' else lambda s: s
        analyzer = 'char' if view == 'shape' else 'word' if view == 'function' else view
        options = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True,
                       min_df=2, max_features=max_features, dtype=np.float32)
        if analyzer == 'word':
            options['token_pattern'] = r'(?u)\b\w+\b|[^\w\s]'
        vectorizer = TfidfVectorizer(**options)
        a.append(vectorizer.fit_transform([prep(t) for t in fit_texts])*weight)
        b.append(vectorizer.transform([prep(t) for t in test.text])*weight)
    svc = LinearSVC(C=.5, random_state=42, max_iter=5000, class_weight='balanced').fit(hstack(a, format='csr'), fit_y)
    assert svc.classes_.tolist() == list(range(len(labels)))
    logit = 1.021*np.log(np.clip(reference.softmax(svc.decision_function(hstack(b, format='csr'))), 1e-9, 1))
    del a, b, svc
    gc.collect()
    xt = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(test.text.tolist())
    distance = np.clip(1-(xt@xt.T).toarray(), 0, None)
    np.fill_diagonal(distance, 0)
    groups = fcluster(linkage(squareform(distance, checks=False), method='average'), .85,
                      criterion='distance') if len(test) >= 2 else np.ones(len(test), dtype=int)
    size = np.bincount(groups)[groups]
    rows = (size >= 2) & (size <= 18)
    pd.DataFrame(dict(id=test.id, inferred_group=groups, group_size=size, centered_head=rows)).to_csv(
        output_dir/'inferred_test_groups.csv', index=False)
    for name, specification in MEMBERS.items():
        texts = test.text.tolist()+train.text.astype(str).tolist() if name == 'lora8b_v1' else test.text.tolist()
        features, heads = reference.lora_features(str(checkpoints[name]), str(base_dirs[name]), texts, specification['batch_size'])
        z = features[:len(test)]
        if name == 'lora8b_v1':
            params = reference.fit(features[len(test):], y, train.prompt_id.to_numpy(),
                dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4,
                     n_exact=3, inj=True, iters=5, repel=True, sp_scale=1.0))
            params['T1'] = params['Tg'] = 3.0
            if rows.any():
                lp = reference.scores(z[rows], np.unique(groups[rows], return_inverse=True)[1], params)
                assert np.isfinite(lp).all()
                logit[rows] += .10*lp
        plain = z@heads['plain.weight'].T+heads['plain.bias']
        logit += specification['plain_weight']*np.log(np.clip(reference.softmax(plain), 1e-9, 1))
        if rows.any():
            centered = z.copy()
            for group in np.unique(groups[rows]):
                centered[groups == group] -= centered[groups == group].mean(0)
            logits = centered[rows]@heads['centered.weight'].T+heads['centered.bias']
            logit[rows] += specification['twin_weight']*np.log(np.clip(reference.softmax(logits), 1e-9, 1))
        del features, heads, z
        gc.collect()
    probability = reference.softmax(logit)
    if len(test) >= 50:
        target = np.full(len(labels), len(test)/len(labels))
        for _ in range(100):
            probability *= target/probability.sum(0)
            probability /= probability.sum(1, keepdims=True)
    assert probability.shape == (len(test), len(labels)) and np.isfinite(probability).all()
    pd.DataFrame(probability, columns=labels).assign(id=test.id.to_numpy()).to_csv(output_dir/'test_probabilities.csv', index=False)
    result = pd.DataFrame({'id': test.id.astype(str), 'model': np.array(labels)[probability.argmax(1)]})
    assert result.id.is_unique and result.notna().all().all()
    assert result.id.tolist() == test.id.astype(str).tolist() and result.model.isin(labels).all()
    result.to_parquet(output_dir/'submission.parquet', index=False)
    return result


# %% Run the checkpoint-based classifier
ATTRIBUTION = '''Derived from nishantdahal/ntl-two-stage-lora and the supplied Teach the Model notebook.
Checkpoint/pool bundle: CC BY-SA 4.0. Base models: Qwen3-8B-Base, Qwen3-14B-Base (Apache 2.0).
Pool contributors: seyitkaangunes, willrice, lxdlxdlxd, prvsiyan, alperen5252525,
haileycheng, kaplinskiy, lucasboesen, abdullah1afify, dophuchung, ziyuzhou1207,
keshavatearth, michaelsemenoff. Includes CC BY-SA material from prvsiyan/ntl-own-prompt-generations-v1.
Additional requested data: zbigniewkirchner/ntl-extra-gpt-passages and the five sources recorded in data_schema_audit.json.
Gaussian shared-prompt code: prvsiyan. LoRA24 and centering ideas: original authors credited in the supplied notebook.
Retain original source attribution and applicable licenses when redistributing derived artifacts.
'''


def run_checkpoint_classifier(cfg, reference=None):
    from transformers import AutoConfig, AutoModel, AutoTokenizer, set_seed
    from safetensors.torch import load_file
    if reference is None:
        import teach_model_reference as reference
    assert cfg.mode in ['continue_train', 'inference']
    assert cfg.triplets_per_batch > 0 and 0 <= cfg.warmup_ratio < 1
    if cfg.mode == 'continue_train':
        assert cfg.external_epochs > 0 and cfg.official_epochs > 0
    if not torch.cuda.is_available():
        raise RuntimeError('Run this checkpoint pipeline in a CUDA GPU environment.')
    runtime = None
    if cfg.mode == 'continue_train':
        devices = training_devices(cfg)
        dtype = training_dtype(cfg, devices)
        if cfg.micro_triplets_per_batch < 1:
            raise ValueError('micro_triplets_per_batch must be positive.')
        runtime = dict(precision=str(dtype), parallelism=cfg.parallelism,
            devices=[dict(index=i, name=torch.cuda.get_device_name(i),
                          total_gib=torch.cuda.get_device_properties(i).total_memory/2**30) for i in devices])
        print('TRAINING RUNTIME:', json.dumps(runtime, indent=2))
    reference.AutoConfig, reference.AutoModel, reference.AutoTokenizer = AutoConfig, AutoModel, AutoTokenizer
    reference.load_file = load_file
    set_seed(cfg.seed)
    assets = find_assets(cfg)
    data_dir = Path(cfg.data_dir) if cfg.data_dir else require_unique([p for p in [
        Path(cfg.input_root)/'competitions/name-that-llm', Path(cfg.input_root)/'name-that-llm']
        if (p/'train.csv').is_file()], 'competition data directory')
    train = pd.read_csv(data_dir/'train.csv', dtype={'id': str, 'prompt_id': str})
    test = pd.read_csv(data_dir/'test.csv', dtype={'id': str})
    assert len(train) and len(test) and train.id.is_unique and test.id.is_unique
    assert train[['id', 'prompt_id', 'text', 'model']].notna().all().all()
    assert test[['id', 'text']].notna().all().all() and test.text.str.strip().ne('').all()
    assert set(train.model) == set(reference.LABELS)
    public, schema_reports = load_public_data(cfg, assets, train, reference.LABELS)
    metadata, base_dirs = {}, {}
    digest = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode())
    digest.update(b'checkpoint-continuation-v2-model-parallel')
    for name in MEMBERS:
        metadata[name], hidden = inspect_checkpoint(assets/name, reference.LABELS)
        assert hidden == MEMBERS[name]['hidden_size']
        base_dirs[name] = find_base_checkpoint(cfg, name, hidden)
        for relative in ['meta.json', 'heads.safetensors', 'adapter/adapter_config.json', 'adapter/adapter_model.safetensors']:
            with (assets/name/relative).open('rb') as handle:
                for block in iter(lambda: handle.read(1024*1024), b''):
                    digest.update(block)
    for frame in [train, test, public]:
        digest.update(frame.to_csv(index=False).encode())
    run_dir = Path(cfg.output_dir)/'checkpoint_runs'/digest.hexdigest()[:20]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir/'ATTRIBUTION.txt').write_text(ATTRIBUTION, encoding='utf-8')
    (run_dir/'data_schema_audit.json').write_text(json.dumps(schema_reports, indent=2), encoding='utf-8')
    (run_dir/'run_settings.json').write_text(json.dumps(dict(config=asdict(cfg), source_assets=str(assets),
        base_dirs={key: str(value) for key, value in base_dirs.items()},
        runtime=runtime,
        evaluation='Continuation from checkpoints already trained on all official rows; no independent official CV.'), indent=2), encoding='utf-8')
    public.to_parquet(run_dir/'pool_v1.parquet', index=False)
    official = train[['text', 'model']].assign(source='official', prompt_key='official::'+train.prompt_id.astype(str))
    checkpoints = {}
    for name in MEMBERS:
        source = assets/name
        if cfg.mode == 'inference':
            checkpoints[name] = source
            continue
        final = run_dir/name
        external_folder = run_dir/'external_stage'/name
        if cfg.resume_finished_stages and (final/'COMPLETE.json').is_file():
            checkpoints[name] = final
            continue
        initial = external_folder if cfg.resume_finished_stages and (external_folder/'COMPLETE.json').is_file() else source
        expected = None
        if cfg.verify_reference_parity:
            expected = reference.lora_features(str(initial), str(base_dirs[name]), train.text.iloc[:3].tolist(), 3)[0]
        trunk, heads, tokenizer, meta = load_trainable_checkpoint(initial, base_dirs[name], cfg)
        if expected is not None:
            actual = peft_features(trunk, heads, tokenizer, train.text.iloc[:3], meta['cfg']['max_len'], cfg.device)
            relative_error = float(np.abs(actual-expected).mean()/(np.abs(expected).mean()+1e-9))
            print('Reference merged vs trainable adapter feature parity:', relative_error)
            assert relative_error < .02, 'Checkpoint forward pass differs from the supplied reference.'
        history = read_json(initial/'history.json') if (initial/'history.json').is_file() else []
        if initial == source:
            (external_folder/'COMPLETE.json').unlink(missing_ok=True)
            history += train_stage(trunk, heads, tokenizer, meta, public, cfg, 'external')
            save_checkpoint(external_folder, trunk, heads, tokenizer, meta, history)
            (external_folder/'COMPLETE.json').write_text(json.dumps({'phase': 'external'}))
        (final/'COMPLETE.json').unlink(missing_ok=True)
        history += train_stage(trunk, heads, tokenizer, meta, official, cfg, 'official')
        save_checkpoint(final, trunk, heads, tokenizer, meta, history)
        (final/'COMPLETE.json').write_text(json.dumps({'phase': 'official'}))
        checkpoints[name] = final
        del trunk, heads, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    submission = reference_predict(reference, checkpoints, base_dirs, train, test, public, run_dir)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    submission.to_parquet(Path(cfg.output_dir)/'submission.parquet', index=False)
    print('Saved submission:', Path(cfg.output_dir)/'submission.parquet')
    return run_dir


# %% CLI
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', help='JSON object with CheckpointConfig fields.')
    options = parser.parse_args()
    config = CheckpointConfig(**read_json(options.config)) if options.config else CheckpointConfig()
    run_checkpoint_classifier(config)
