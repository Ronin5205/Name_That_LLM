"""CPU checks for placement, accumulation and real tiny Qwen3/PEFT checkpoints.

Pass --gpu-smoke on a machine with at least two CUDA GPUs to additionally run the
production sharded loader and scaled training loop across the available GPUs.
"""
import argparse
from contextlib import nullcontext
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, BatchEncoding, Qwen3Config


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('checkpoint_multigpu_checks', ROOT/'src/checkpoint_lora_classifier.py')
model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = model
spec.loader.exec_module(model)


def rejects(action, error=ValueError):
    try:
        action()
    except error:
        return
    raise AssertionError('Expected failure did not occur.')


class TinyTokenizer:
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, texts, max_length, **kwargs):
        return {'input_ids': [[2+ord(character) % 50 for character in text[:max_length]] for text in texts]}

    def pad(self, data, **kwargs):
        width = max(map(len, data['input_ids']))
        rows = data['input_ids']
        return BatchEncoding(dict(input_ids=torch.tensor([row+[0]*(width-len(row)) for row in rows]),
            attention_mask=torch.tensor([[1]*len(row)+[0]*(width-len(row)) for row in rows])))

    def save_pretrained(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)


def check_placement():
    cfg = model.CheckpointConfig()
    with patch.object(torch.cuda, 'device_count', return_value=4):
        assert model.training_devices(cfg) == [0, 1, 2, 3]
        cfg.gpu_ids = (3, 1)
        assert model.training_devices(cfg) == [3, 1]
        cfg.parallelism = 'single'
        assert model.training_devices(cfg) == [3]
        cfg.gpu_ids, cfg.device = (), 'cuda:2'
        assert model.training_devices(cfg) == [2]
        cfg.device = 'cuda:9'
        rejects(lambda: model.training_devices(cfg))
        cfg.device, cfg.parallelism, cfg.gpu_ids = 'cuda:0', 'auto', (0, 0)
        rejects(lambda: model.training_devices(cfg))
    cfg = model.CheckpointConfig()
    with patch.object(torch.cuda, 'get_device_capability', side_effect=lambda i: (7 if i == 1 else 8, 0)):
        assert model.training_dtype(cfg, [0]) == torch.bfloat16
        assert model.training_dtype(cfg, [0, 1]) == torch.float16
        cfg.precision = 'bf16'
        rejects(lambda: model.training_dtype(cfg, [0, 1]))
        cfg.precision = 'fp16'
        assert model.training_dtype(cfg, [0]) == torch.float16
    for count in [1, 2, 4]:
        config = SimpleNamespace(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
            head_dim=128, intermediate_size=12288, num_hidden_layers=24, vocab_size=151936)
        devices = list(range(count))
        mapping = model.qwen_training_device_map(config, devices, {i: 15*2**30 for i in devices}, 3)
        layers = [mapping[f'layers.{i}'] for i in range(24)]
        assert set(layers) == set(devices) and layers == sorted(layers)
        assert mapping['embed_tokens'] == mapping['rotary_emb'] == devices[0]
        assert mapping['norm'] == layers[-1]
    rejects(lambda: model.qwen_training_device_map(config, [0, 1], {0: 4*2**30, 1: 4*2**30}, 3))
    tensor = torch.randn(2, requires_grad=True)
    moved = model.move_training_tensors({'rope': (tensor, [tensor*2]), 'none': None}, 'cpu')
    (moved['rope'][0].sum()+moved['rope'][1][0].sum()).backward()
    torch.testing.assert_close(tensor.grad, torch.full_like(tensor, 3))
    print('PASS: one/two/four-GPU maps, selection, precision, capacity rejection and nested autograd transfers.')


def gradients(trunk):
    return {key: value.grad.detach().clone() for key, value in trunk.named_parameters() if value.requires_grad}


def check_training(work, gpu_smoke):
    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, attention_dropout=0,
        pad_token_id=0, eos_token_id=1, use_cache=False)
    config._attn_implementation = 'sdpa'
    base = AutoModel.from_config(config)
    base_dir = work/'base'
    base.save_pretrained(base_dir)
    base.norm = torch.nn.Identity()
    trunk = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=.1,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for name, parameter in trunk.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=.01)
    labels = [f'label_{i}' for i in range(18)]
    heads = model.ReferenceHeads(32, list(range(1, 9)), labels)
    tokenizer = TinyTokenizer()
    inputs = tokenizer.pad({'input_ids': [[2, 3, 1], [4, 5, 6, 1], [7, 8, 1]]})
    plain, checkpointed = copy.deepcopy(trunk), copy.deepcopy(trunk)
    model.install_training_device_hooks(checkpointed.get_base_model())
    model.configure_training_checkpointing(checkpointed, True)
    for candidate in [plain, checkpointed]:
        candidate.train()
        torch.manual_seed(91)
        states = candidate(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        loss = heads.features(states, inputs['attention_mask']).square().mean()
        loss.backward()
    expected, actual = gradients(plain), gradients(checkpointed)
    assert expected.keys() == actual.keys()
    for key in expected:
        assert torch.isfinite(actual[key]).all(), key
        torch.testing.assert_close(actual[key], expected[key], atol=1e-6, rtol=1e-4)
    print('PASS: real Qwen3/LoRA checkpoint recomputation preserves adapter gradients with dropout.')

    # Run the production optimizer loop twice, including unequal external class weights.
    # The CPU execution uses FP32, while the production CUDA path keeps AMP/scaling.
    for module in trunk.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0
    frame = pd.DataFrame([dict(text=f'passage {i}', model=label, prompt_key='shared')
                          for i, label in enumerate(labels+labels[:6])])
    meta = dict(cfg=dict(keep=8, layers=list(range(1, 9)), max_len=12), labels=labels)
    histories, captures = [], []
    for micro_triplets in [6, 1]:
        candidate, candidate_heads = copy.deepcopy(trunk), copy.deepcopy(heads)
        cfg = model.CheckpointConfig(micro_triplets_per_batch=micro_triplets, external_epochs=1)
        records = []
        original_step = torch.optim.AdamW.step

        def recording_step(optimizer, *args, **kwargs):
            records.append([p.grad.detach().clone() for group in optimizer.param_groups for p in group['params']])
            return original_step(optimizer, *args, **kwargs)

        with patch.object(model, 'training_devices', return_value=[0]), \
             patch.object(model, 'training_dtype', return_value=torch.bfloat16), \
             patch.object(torch, 'autocast', side_effect=lambda **kwargs: nullcontext()), \
             patch.object(torch.optim.AdamW, 'step', new=recording_step):
            histories.append(model.train_stage(candidate, candidate_heads, tokenizer, meta, frame, cfg, 'external'))
        captures.append(records)
    # Compare the first optimizer step before any parameter-update roundoff compounds.
    for large, small in zip(captures[0][0], captures[1][0]):
        torch.testing.assert_close(large, small, atol=2e-6, rtol=3e-4)
    assert histories[0][0]['steps'] == histories[1][0]['steps']
    assert abs(histories[0][0]['loss']-histories[1][0]['loss']) < 1e-3
    print('PASS: production microbatch loop preserves class-weighted effective-batch gradients and step count.')

    folder = work/'checkpoint'
    model.save_checkpoint(folder, trunk, heads, tokenizer, meta, [])
    reloaded_base = AutoModel.from_pretrained(base_dir, local_files_only=True)
    reloaded_base.norm = torch.nn.Identity()
    restored = model.load_dense_peft_adapter(reloaded_base, folder/'adapter')
    model.verify_loaded_adapter(restored, folder/'adapter')
    trunk.eval()
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(trunk(**inputs).last_hidden_state, restored(**inputs).last_hidden_state)
    print('PASS: real PEFT adapter/head checkpoint save and adapter reload round-trip.')

    if gpu_smoke:
        if torch.cuda.device_count() < 2:
            raise RuntimeError('--gpu-smoke requires at least two visible CUDA GPUs.')
        cfg = model.CheckpointConfig(external_epochs=1, official_epochs=1)
        # Use the real production loader, substituting only the toy tokenizer.
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=SimpleNamespace(
                padding_side='right', pad_token='pad', pad_token_id=0)):
            sharded, gpu_heads, _, gpu_meta = model.load_trainable_checkpoint(folder, base_dir, cfg)
        assert len({p.device for p in sharded.parameters()}) >= 2
        model.train_stage(sharded, gpu_heads, tokenizer, gpu_meta, frame, cfg, 'external')
        adapter_devices = {p.device for p in sharded.parameters() if p.requires_grad and p.grad is not None}
        assert len(adapter_devices) >= 2
        assert all(torch.isfinite(p.grad).all() for p in sharded.parameters() if p.requires_grad)
        model.save_checkpoint(work/'gpu_checkpoint', sharded, gpu_heads, tokenizer, gpu_meta, [])
        print('PASS: production CUDA loader, cross-GPU backward, optimizer step and checkpoint export.')
    else:
        print('NOT RUN: actual multi-GPU transfers, FP16 CUDA scaling or released 8B/14B memory fit. '
              'Run with --gpu-smoke on a CUDA machine.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_placement()
    with tempfile.TemporaryDirectory(prefix='.multigpu_checks_', dir=ROOT) as directory:
        check_training(Path(directory), args.gpu_smoke)


if __name__ == '__main__':
    main()
