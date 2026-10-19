"""Check C3/C4 batch planning; optionally check pooling/gradients with local PyTorch.

Run on a two-GPU machine to also check DataParallel output and gradient parity.
No checkpoint downloads or package changes are performed.
"""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('builder', ROOT/'tools/build_notebooks.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
NB = json.loads((ROOT/'notebooks/C4_decoder_research.ipynb').read_text(encoding='utf-8'))
FIRST = ''.join(NB['cells'][1]['source'])
PLAN = ''.join(NB['cells'][-1]['source'])


class BatchPlanning(unittest.TestCase):
    def plan(self, visible, use_two=True, quantize=False, bundle='C4'):
        ns = {'torch': SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: visible))}
        nb = NB if bundle == 'C4' else json.loads((ROOT/'notebooks/C3_encoder_and_contrastive.ipynb').read_text(encoding='utf-8'))
        first, plan = ''.join(nb['cells'][1]['source']), ''.join(nb['cells'][-1]['source'])
        # Evaluate settings and batch checks without preflight imports or pip.
        tree = ast.parse(first)
        selected = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in [
                'ENABLED', 'HIDDEN_BATCH_PER_GPU', 'LORA_BATCH_PER_GPU',
                'ATTENTION', 'CHECKPOINT_GRADIENTS',
                'CE_BATCH_PER_GPU', 'CONTRASTIVE_BATCH_PER_GPU',
                'CE_CHECKPOINT_GRADIENTS', 'CONTRASTIVE_CHECKPOINT_GRADIENTS',
            ] for t in node.targets):
                selected.append(node)
        exec(compile(ast.Module(body=selected, type_ignores=[]), '<settings>', 'exec'), ns)
        ns.update(USE_TWO_GPUS=use_two, QUANTIZE=quantize, MODELS={'encoder':'model', 'decoder':'model'}, EXTRA_INPUTS={})
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == bundle+'_GPU_COUNT' for t in n.targets))
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<gpu-count>', 'exec'), ns)
        ns.update(MANIFEST=None, WORK=Path('.'),
                  load_manifest=lambda _: SimpleNamespace(to_csv=lambda *a, **k: None),
                  base_cfg=lambda name: {'name': name}, cluster_run=lambda plan: None)
        exec(plan, ns)
        return {cfg['name']: cfg for cfg, _ in ns['plan']}

    def test_batch_size_and_accumulation(self):
        for visible, use_two, quantize, used in [
            (1, True, False, 1), (2, True, False, 2),
            (4, True, False, 2), (2, False, False, 1),
            (2, True, True, 1),
        ]:
            with self.subTest(visible=visible, use_two=use_two, quantize=quantize):
                cfgs = self.plan(visible, use_two, quantize)
                hidden, lora = cfgs['decoder_hidden'], cfgs['decoder_lora']
                self.assertEqual(hidden['batch_size'], 16*used)
                self.assertEqual(lora['gpu_count'], used)
                self.assertEqual(lora['batch_size'], 4*used)
                self.assertEqual(lora['batch_size']*lora['grad_accum'], 8)
                self.assertFalse(lora['gradient_checkpointing'])

    def test_c3_objectives_and_effective_batch(self):
        for visible, use_two, used in [(1, True, 1), (2, True, 2), (4, True, 2), (2, False, 1)]:
            with self.subTest(visible=visible, use_two=use_two):
                cfgs = self.plan(visible, use_two, bundle='C3')
                for key, per_gpu, checkpoint, objective in [
                    ('encoder_ce', 8, False, 'ce'),
                    ('encoder_same_prompt', 4, True, 'contrastive'),
                ]:
                    cfg = cfgs[key]
                    self.assertEqual(cfg['gpu_count'], used)
                    self.assertEqual(cfg['batch_size'], per_gpu*used)
                    self.assertEqual(cfg['batch_size']*cfg['grad_accum'], 16)
                    self.assertEqual(cfg['gradient_checkpointing'], checkpoint)
                    self.assertEqual(cfg['objective'], objective)
                    self.assertEqual(cfg['negative_mode'], 'same_prompt')
                    self.assertEqual(cfg['attn_implementation'], 'sdpa')


HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'PyTorch is not installed locally')
class PoolingAndGradients(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        ns = {}
        tree = ast.parse(builder.NEURAL)
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                    n.name in ['masked_pool', 'pooled_backbone']]
        exec(compile(ast.Module(body=selected, type_ignores=[]), '<pooling>', 'exec'), ns)
        self.wrap = ns['pooled_backbone']

        class TinyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(use_cache=True)
                self.embedding = torch.nn.Embedding(16, 4)
            def forward(self, input_ids, attention_mask, **kwargs):
                assert kwargs['use_cache'] is False
                h = self.embedding(input_ids)
                return SimpleNamespace(last_hidden_state=h, hidden_states=(h*2, h)
                                       if kwargs['output_hidden_states'] else None)
        self.model = TinyBackbone()

    def test_masked_pool_layer_selection_and_saved_weights(self):
        torch = self.torch
        ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        original = self.model.state_dict()
        for pooling, layer in [('mean', -1), ('last', -1), ('mean', 0)]:
            cfg = dict(pooling=pooling, layer=layer, gpu_count=1)
            wrapped = self.wrap(self.model, cfg)
            actual = wrapped(input_ids=ids, attention_mask=mask)
            h = self.model.embedding(ids)
            expected = torch.stack([h[0, :2].mean(0), h[1].mean(0)]) if pooling == 'mean' else h[torch.arange(2), torch.tensor([1, 2])]
            if layer == 0: expected = expected*2
            torch.testing.assert_close(actual, expected)
            self.model.zero_grad()
            actual.sum().backward()
            self.assertIsNotNone(self.model.embedding.weight.grad)
            self.assertEqual(set(original), set(self.model.state_dict()))
            self.assertFalse(any(k.startswith('module.') for k in self.model.state_dict()))

    def test_two_gpu_output_and_gradient_parity(self):
        torch = self.torch
        if torch.cuda.device_count() < 2:
            self.skipTest('Two CUDA GPUs required')
        self.model.cuda()
        for size in [1, 3, 8]:
            ids = (torch.arange(size*3).reshape(size, 3) % 16).cuda()
            mask = torch.ones_like(ids)
            batch = dict(input_ids=ids, attention_mask=mask)
            for layer in [-1, 0]:
                self.model.zero_grad()
                single = self.wrap(self.model, dict(gpu_count=1, layer=layer))(**batch)
                single.sum().backward()
                expected_grad = self.model.embedding.weight.grad.clone()
                self.model.zero_grad()
                parallel = self.wrap(self.model, dict(gpu_count=2, layer=layer))(**batch)
                parallel.sum().backward()
                torch.testing.assert_close(parallel, single)
                torch.testing.assert_close(self.model.embedding.weight.grad, expected_grad)


if __name__ == '__main__':
    unittest.main()
