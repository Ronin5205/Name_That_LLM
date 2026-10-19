"""Validate notebook/data plumbing; --model-smoke also runs real tiny CPU Qwen3 training.

The optional smoke test requires requirements-qwen3-lora.txt and downloads no weights.
It tests PEFT head persistence, frozen backbone weights, optimizer groups, best-checkpoint
loading and prediction equality after adapter reload. It is not a full-size GPU test.
"""
from pathlib import Path
import argparse
import ast
import importlib.util
import io
import json
import sys
import tempfile

import nbformat
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/qwen3_lora.py"


def expect_rejection(action):
    try:
        action()
    except (AssertionError, ValueError):
        return
    raise AssertionError("Invalid input was accepted.")


def check_data_and_notebook():
    source = SOURCE.read_text(encoding="utf-8")
    compile(source, str(SOURCE), "exec")
    notebook = nbformat.read(ROOT / "src/qwen3_lora.ipynb", as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "qwen3_lora.ipynb", "exec")
            assert cell.execution_count is None and not cell.outputs
    namespace = dict(np=np, pd=pd, Path=Path)
    names = {"read_data", "align_folds", "validate_scores", "classification_metrics", "save_submission"}
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pipeline-data-helpers>", "exec"), namespace)
    train, test = namespace["read_data"](ROOT)
    exported = pd.read_csv(ROOT / "results_TunedLinearSVC/fold_assignments.csv", dtype={"id": str})
    frozen_cell = next(cell.source for cell in notebook.cells if cell.cell_type == "code"
                       and cell.source.startswith("FROZEN_FOLDS_CSV ="))
    frozen = {}
    exec(frozen_cell, frozen)
    embedded = pd.read_csv(io.StringIO(frozen["FROZEN_FOLDS_CSV"]), dtype={"id": str})
    pd.testing.assert_frame_equal(embedded, exported)
    aligned = namespace["align_folds"](train, exported.sample(frac=1, random_state=7))
    assert aligned.id.tolist() == train.id.tolist()
    assert aligned.groupby("prompt_id").fold.nunique().eq(1).all()
    broken = exported.copy()
    broken.loc[0, "fold"] = int(broken.loc[0, "fold"]) % 5 + 1
    expect_rejection(lambda: namespace["align_folds"](train, broken))
    broken = exported.copy()
    broken.loc[0, "model"] = "wrong-model"
    expect_rejection(lambda: namespace["align_folds"](train, broken))
    expect_rejection(lambda: namespace["align_folds"](train, exported.iloc[:-1]))
    y = np.tile(np.arange(18), 2)
    logits = np.zeros((36, 18), dtype=np.float32)
    logits[np.arange(18), np.arange(18)] = 1
    logits[np.arange(18, 36), (np.arange(18) + 1) % 18] = 1
    assert namespace["classification_metrics"](y, logits) == dict(balanced_accuracy=.5, accuracy=.5)
    expect_rejection(lambda: namespace["validate_scores"](np.full((3, 18), np.nan), 3, 18))
    expect_rejection(lambda: namespace["validate_scores"](np.zeros((2, 18)), 3, 18))
    classes = sorted(train.model.unique())
    if importlib.util.find_spec("pyarrow") is not None:
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / "submission.parquet"
            actual = namespace["save_submission"](test, np.ones((len(test), 18)), classes, path)
            pd.testing.assert_frame_equal(pd.read_parquet(path), actual)
        print("PASS: real Parquet submission round trip.")
    else:
        print("SKIP: actual Parquet encoding; pyarrow is not installed.")
    print(f"PASS: notebook schema/syntax, {len(train)} embedded fold assignments, ID alignment,")
    print("prompt leakage/stale-export rejection, balanced-accuracy calculation, score validation.")


def model_smoke():
    import copy
    import torch
    from transformers import Qwen3Config, Qwen3ForSequenceClassification, TrainingArguments, set_seed
    from peft import PeftModel

    spec = importlib.util.spec_from_file_location("qwen3_lora_smoke", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    set_seed(42)
    tiny_config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=64, num_labels=18, pad_token_id=0, use_cache=False)
    reference = Qwen3ForSequenceClassification(tiny_config)
    module.load_backbone = lambda *args: copy.deepcopy(reference)
    cfg = module.Config(gradient_checkpointing=True)
    model = module.make_lora_model(cfg, tiny_config, "unused")
    before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    frozen_before = model.base_model.model.model.embed_tokens.weight.detach().clone()
    rng = np.random.default_rng(42)
    encoding = dict(input_ids=rng.integers(1, 64, size=(36, 8)).tolist(),
                    attention_mask=np.ones((36, 8), dtype=int).tolist())
    labels = np.tile(np.arange(18), 2)
    fit = module.PassageDataset(encoding, labels, np.arange(18))
    valid = module.PassageDataset(encoding, labels, np.arange(18, 36))

    def collate(items):
        return {key: torch.tensor([item[key] for item in items]) for key in items[0]}

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        args = TrainingArguments(output_dir=temp, use_cpu=True, num_train_epochs=2,
            per_device_train_batch_size=9, per_device_eval_batch_size=9,
            learning_rate=1e-3, report_to="none", eval_strategy="epoch",
            save_strategy="epoch", load_best_model_at_end=True, save_total_limit=1,
            metric_for_best_model="balanced_accuracy", greater_is_better=True,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False, label_names=["labels"], save_only_model=True)
        trainer = module.ClassificationTrainer(model=model, args=args,
            head_learning_rate=5e-3, train_dataset=fit, eval_dataset=valid,
            data_collator=collate, compute_metrics=module.compute_metrics)
        trainer.create_optimizer()
        assert {group["lr"] for group in trainer.optimizer.param_groups} == {1e-3, 5e-3}
        trainer.train()
        assert trainer.state.best_model_checkpoint
        assert any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()
                   if n in before and "lora_" in n)
        assert any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()
                   if n in before and "score.modules_to_save" in n)
        torch.testing.assert_close(model.base_model.model.model.embed_tokens.weight, frozen_before)
        expected = trainer.predict(valid).predictions
        adapter_path = Path(temp) / "adapter"
        trainer.save_model(str(adapter_path))
        adapter_config = json.loads((adapter_path / "adapter_config.json").read_text())
        assert "score" in adapter_config["modules_to_save"]
        restored = PeftModel.from_pretrained(copy.deepcopy(reference), adapter_path).eval()
        with torch.no_grad():
            batch = collate([valid[i] for i in range(len(valid))])
            actual = restored(**batch).logits.float().numpy()
        np.testing.assert_allclose(expected, actual, atol=2e-5, rtol=2e-5)
    print("PASS: tiny real CPU Qwen3 + LoRA optimization, frozen backbone, best-checkpoint")
    print("selection, classifier head persistence, and equal logits after adapter reload.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-smoke", action="store_true")
    options = parser.parse_args()
    check_data_and_notebook()
    if options.model_smoke:
        model_smoke()
    else:
        print("NOT RUN: real model training/reload or full-size GPU execution. Use --model-smoke for CPU integration.")
