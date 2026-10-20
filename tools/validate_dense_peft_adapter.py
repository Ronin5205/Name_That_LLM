"""Dependency-free regression checks for the optional torchao/PEFT fallback.

Uses a simulated dispatcher; real model/GPU loading is not exercised.
"""
import ast
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import warnings


ROOT = Path(__file__).resolve().parents[1]


def main():
    source = (ROOT/'src/checkpoint_lora_classifier.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    node = next(item for item in tree.body
                if isinstance(item, ast.FunctionDef) and item.name == 'load_dense_peft_adapter')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<dense-loader>', 'exec'), namespace)
    loader = namespace[node.name]
    notebook = json.loads((ROOT/'src/checkpoint_lora_classifier.ipynb').read_text(encoding='utf-8'))
    definitions = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            text = ''.join(cell['source'])
            compile(text, '<notebook-cell>', 'exec')
            definitions.extend(item for item in ast.parse(text).body
                               if isinstance(item, ast.FunctionDef) and item.name == node.name)
    assert len(definitions) == 1 and ast.dump(definitions[0]) == ast.dump(node)

    modules = {name: ModuleType(name) for name in
               ['peft', 'peft.tuners', 'peft.tuners.lora', 'peft.tuners.lora.torchao']}
    backend = modules['peft.tuners.lora.torchao']
    calls = []
    failure = None

    def from_pretrained(trunk, directory, **kwargs):
        calls.append((directory, kwargs, backend.is_torchao_available()))
        if failure:
            raise failure
        return trunk

    modules['peft'].PeftModel = SimpleNamespace(from_pretrained=from_pretrained)
    trunk = SimpleNamespace(config=SimpleNamespace())

    with patch.dict(sys.modules, modules):
        for available in [False, True]:
            probe = lambda: available
            backend.is_torchao_available = probe
            with warnings.catch_warnings(record=True) as caught:
                assert loader(trunk, Path('adapter')) is trunk
            assert not caught and calls[-1][2] is available
            assert backend.is_torchao_available is probe

        def incompatible():
            raise ImportError('Found an incompatible version of torchao. Found version 0.10.0, '
                              'but only versions above 0.16.0 are supported')

        backend.is_torchao_available = incompatible
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            assert loader(trunk, Path('adapter')) is trunk
            assert len(caught) == 1 and 'Skipping optional torchao dispatch' in str(caught[0].message)
            assert calls[-1] == (Path('adapter'), dict(is_trainable=True, local_files_only=True), False)
            assert backend.is_torchao_available is incompatible
            failure = RuntimeError('adapter shape mismatch')
            try:
                loader(trunk, Path('adapter'))
            except RuntimeError as exc:
                assert exc is failure
            else:
                raise AssertionError('Adapter error was swallowed.')
            assert backend.is_torchao_available is incompatible

        def unrelated():
            raise ImportError('unrelated dependency error')

        backend.is_torchao_available = unrelated
        count = len(calls)
        try:
            loader(trunk, Path('adapter'))
        except ImportError as exc:
            assert str(exc) == 'unrelated dependency error'
        else:
            raise AssertionError('Unrelated import error was swallowed.')
        for quantized in [SimpleNamespace(config=SimpleNamespace(), is_quantized=True),
                          SimpleNamespace(config=SimpleNamespace(quantization_config={'quant_method': 'torchao'}))]:
            try:
                loader(quantized, Path('adapter'))
            except ValueError:
                pass
            else:
                raise AssertionError('Quantized model accepted.')
        assert len(calls) == count
    print('PASS: notebook code compiles and contains the current dense adapter loader.')
    print('PASS: compatible/absent backend, incompatible-version fallback, restoration on success/failure, '
          'unrelated-error propagation and quantized-model rejection.')
    print('NOT RUN: real PEFT dispatch, released checkpoints or GPU continuation.')


if __name__ == '__main__':
    main()
