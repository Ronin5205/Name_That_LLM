"""Qwen3 sequence classification with ordinary LoRA and frozen prompt folds.

Run this file directly, or generate the standalone Kaggle notebook with
``python tools/build_qwen3_lora.py``. No quantization is used.
"""

# %% Imports and configuration
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import io
import json
import platform

import numpy as np
import pandas as pd
import torch
import transformers
import peft
import accelerate
from packaging.version import Version
from torch.utils.data import Dataset
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
    DataCollatorWithPadding, Trainer, TrainingArguments, set_seed,
)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model


PIPELINE_VERSION = 1  # Increment after manually changing training/preprocessing code.


@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-4B"  # Also accepts a local checkpoint directory.
    revision: str = "main"           # Resolved to a commit for remote checkpoints.
    local_files_only: bool = True    # False only for initial online preparation.
    data_dir: str = ""               # Auto-detect competition data or project root.
    output_dir: str = ""             # /kaggle/working or ./qwen3_lora_output.
    folds_path: str = ""             # Existing exported fold_assignments.csv.
    folds: tuple = (1, 2, 3, 4, 5)    # (1,) for a first-fold development run.
    max_length: int = 1024
    train_batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    epochs: int = 3
    learning_rate: float = 1e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    precision: str = "bf16"          # fp16 is an explicit fallback for older GPUs.
    gradient_checkpointing: bool = True
    seed: int = 42
    resume_completed_folds: bool = True


# %% Data, folds, and score validation
def read_data(data_dir):
    train = pd.read_csv(Path(data_dir) / "train.csv", dtype={"id": str, "prompt_id": str})
    test = pd.read_csv(Path(data_dir) / "test.csv", dtype={"id": str})
    for frame, required in [(train, ["id", "prompt_id", "text", "model"]),
                            (test, ["id", "text"])]:
        assert set(required) <= set(frame.columns), f"Missing columns: {required}"
        assert len(frame) and frame[required].notna().all().all()
        assert frame.id.is_unique and frame.text.str.len().gt(0).all()
    assert train.model.nunique() == 18
    return train.reset_index(drop=True), test.reset_index(drop=True)


def align_folds(train, assignments):
    """Join by ID; reject stale exports and prompt leakage before training."""
    required = ["id", "prompt_id", "model", "fold"]
    assert set(required) <= set(assignments.columns)
    assert assignments[required].notna().all().all() and assignments.id.is_unique
    assert set(assignments.id) == set(train.id), "Fold export has different training IDs."
    aligned = assignments.set_index("id").loc[train.id].reset_index()
    assert np.array_equal(aligned.prompt_id.to_numpy(), train.prompt_id.to_numpy())
    assert np.array_equal(aligned.model.to_numpy(), train.model.to_numpy())
    assert aligned.fold.isin([1, 2, 3, 4, 5]).all()
    assert set(aligned.fold) == {1, 2, 3, 4, 5}
    assert aligned.groupby("prompt_id").fold.nunique().eq(1).all(), "Prompt leakage."
    labels = set(train.model)
    for fold in range(1, 6):
        valid = aligned.fold.eq(fold)
        assert set(train.loc[valid, "model"]) == labels
        assert set(train.loc[~valid, "model"]) == labels
    return aligned


def validate_scores(scores, rows, classes):
    scores = np.asarray(scores, dtype=np.float32)
    assert scores.shape == (rows, classes), f"Invalid score shape: {scores.shape}"
    assert np.isfinite(scores).all(), "Non-finite logits."
    return scores


def classification_metrics(y_true, logits):
    logits = validate_scores(logits, len(y_true), logits.shape[1])
    y_true = np.asarray(y_true, dtype=int)
    predicted = logits.argmax(axis=1)
    counts = np.bincount(y_true, minlength=logits.shape[1])
    assert counts.min() > 0, "Balanced-accuracy evaluation requires every class."
    correct = np.bincount(y_true[y_true == predicted], minlength=logits.shape[1])
    return {"balanced_accuracy": float(np.mean(correct / counts)),
            "accuracy": float(np.mean(predicted == y_true))}


def save_submission(test, logits, classes, path):
    logits = validate_scores(logits, len(test), len(classes))
    frame = pd.DataFrame({"id": test.id, "model": np.asarray(classes)[logits.argmax(1)]})
    assert frame.columns.tolist() == ["id", "model"]
    assert frame.notna().all().all() and frame.id.is_unique
    assert frame.id.tolist() == test.id.tolist() and frame.model.isin(classes).all()
    frame.to_parquet(path, index=False)
    return frame


def find_data_dir(value):
    if value:
        return Path(value)
    candidates = [Path("/kaggle/input/competitions/name-that-llm"),
                  Path("/kaggle/input/name-that-llm"), Path.cwd(), Path.cwd().parent]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    for path in candidates:
        if (path / "train.csv").is_file() and (path / "test.csv").is_file():
            return path
    raise FileNotFoundError("Set Config.data_dir to the directory containing train.csv and test.csv.")


def read_fold_export(cfg, data_dir, frozen_folds_csv=None):
    if cfg.folds_path:
        return pd.read_csv(cfg.folds_path, dtype={"id": str, "prompt_id": str})
    if frozen_folds_csv is not None:
        return pd.read_csv(io.StringIO(frozen_folds_csv), dtype={"id": str, "prompt_id": str})
    candidates = [data_dir / "results_TunedLinearSVC/fold_assignments.csv",
                  data_dir / "results_linearSVC/fold_assignments.csv"]
    for path in candidates:
        if path.is_file():
            return pd.read_csv(path, dtype={"id": str, "prompt_id": str})
    raise FileNotFoundError("Set Config.folds_path to the original fold_assignments.csv.")


class PassageDataset(Dataset):
    def __init__(self, encodings, labels=None, indices=None):
        self.encodings = encodings
        self.labels = labels
        self.indices = np.arange(len(encodings["input_ids"])) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        item = {key: values[row] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[row])
        return item


def tokenize_passages(tokenizer, texts, max_length):
    # Preserve original formatting. Tokenize once so truncation is measured exactly.
    encodings = tokenizer(texts.tolist(), add_special_tokens=True, truncation=False,
                          padding=False, return_token_type_ids=False)
    lengths = np.array([len(ids) for ids in encodings["input_ids"]])
    assert lengths.min() > 0
    print("Token length quantiles:", np.quantile(lengths, [0, .5, .9, .95, .99, 1]))
    print(f"Truncated at {max_length} tokens: {(lengths > max_length).sum()}/{len(lengths)}")
    return {key: [value[:max_length] for value in values] for key, values in encodings.items()}


# %% Standard LoRA model and optimizer
def preflight(cfg):
    assert Version("4.51") <= Version(transformers.__version__) < Version("5"), (
        "Use transformers>=4.51,<5; see requirements-qwen3-lora.txt.")
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3 LoRA training requires a CUDA GPU in this pipeline.")
    assert cfg.precision in {"bf16", "fp16"}
    if cfg.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16. Explicitly set precision='fp16'.")
    assert cfg.max_length > 0 and cfg.epochs >= 1
    assert cfg.train_batch_size > 0 and cfg.eval_batch_size > 0
    assert cfg.gradient_accumulation_steps > 0 and cfg.lora_rank > 0
    assert cfg.folds and len(set(cfg.folds)) == len(cfg.folds)
    assert set(cfg.folds) <= {1, 2, 3, 4, 5}
    print("GPU:", torch.cuda.get_device_name(0), "| precision:", cfg.precision)
    print("Ordinary LoRA: unquantized backbone; trainable adapters and classification head.")


def load_backbone(cfg, base_config, resolved_revision):
    return AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, config=copy.deepcopy(base_config), revision=resolved_revision,
        local_files_only=cfg.local_files_only, trust_remote_code=False,
        torch_dtype=torch.bfloat16 if cfg.precision == "bf16" else torch.float16,
        attn_implementation="sdpa",
    )  # No device_map='auto': Trainer/Accelerate controls device placement.


def make_lora_model(cfg, base_config, resolved_revision):
    model = load_backbone(cfg, base_config, resolved_revision)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout, bias="none", modules_to_save=["score"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    ))
    if cfg.gradient_checkpointing:
        model.enable_input_require_grads()
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert any("lora_" in name for name in trainable)
    assert any("score.modules_to_save" in name for name in trainable)
    assert all("lora_" in name or "score.modules_to_save" in name for name in trainable)
    model.print_trainable_parameters()
    return model


class ClassificationTrainer(Trainer):
    def __init__(self, *args, head_learning_rate, **kwargs):
        self.head_learning_rate = head_learning_rate
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            groups = []
            for head in [False, True]:
                for decay in [False, True]:
                    params = [p for name, p in self.model.named_parameters()
                              if p.requires_grad
                              and ("score.modules_to_save" in name) == head
                              and (p.ndim > 1) == decay]
                    if params:
                        groups.append(dict(params=params,
                            lr=self.head_learning_rate if head else self.args.learning_rate,
                            weight_decay=self.args.weight_decay if decay else 0.0))
            self.optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        return self.optimizer


def compute_metrics(prediction):
    return classification_metrics(prediction.label_ids, prediction.predictions)


def train_fold(cfg, base_config, resolved_revision, tokenizer, train_set, valid_set,
               test_set, fold_dir, fold):
    set_seed(cfg.seed + fold)
    model = make_lora_model(cfg, base_config, resolved_revision)
    args = TrainingArguments(
        output_dir=str(fold_dir / "checkpoints"), num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio, lr_scheduler_type="cosine",
        bf16=cfg.precision == "bf16", fp16=cfg.precision == "fp16",
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", logging_steps=10,
        load_best_model_at_end=True, metric_for_best_model="balanced_accuracy",
        greater_is_better=True, save_total_limit=1, save_only_model=True,
        report_to="none", seed=cfg.seed + fold, data_seed=cfg.seed + fold,
        remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
    )
    trainer = ClassificationTrainer(model=model, args=args,
        head_learning_rate=cfg.head_learning_rate, train_dataset=train_set,
        eval_dataset=valid_set, processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(fold_dir / "adapter"))  # Best checkpoint, including score head.
    history = dict(best_metric=trainer.state.best_metric,
                   best_checkpoint=trainer.state.best_model_checkpoint,
                   log_history=trainer.state.log_history)
    (fold_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    # Test data has no labels; Trainer skips compute_metrics for test prediction.
    valid_logits = validate_scores(trainer.predict(valid_set).predictions, len(valid_set), 18)
    test_logits = validate_scores(trainer.predict(test_set).predictions, len(test_set), 18)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return valid_logits, test_logits


# %% Cross-validation, artifacts, and offline inference
def run_training(cfg, frozen_folds_csv=None):
    preflight(cfg)
    data_dir = find_data_dir(cfg.data_dir)
    output_dir = Path(cfg.output_dir) if cfg.output_dir else (
        Path("/kaggle/working") if Path("/kaggle/working").is_dir()
        else Path.cwd() / "qwen3_lora_output")
    train, test = read_data(data_dir)
    assignments = align_folds(train, read_fold_export(cfg, data_dir, frozen_folds_csv))
    classes = sorted(train.model.unique().tolist())
    label2id = {label: index for index, label in enumerate(classes)}
    y = train.model.map(label2id).to_numpy()
    base_config = AutoConfig.from_pretrained(cfg.model_name, revision=cfg.revision,
        local_files_only=cfg.local_files_only, trust_remote_code=False)
    assert base_config.model_type == "qwen3", "Choose a dense Qwen3 checkpoint."
    resolved_revision = getattr(base_config, "_commit_hash", None) or cfg.revision
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, revision=resolved_revision,
        local_files_only=cfg.local_files_only, trust_remote_code=False, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id is not None
    base_config.num_labels = len(classes)
    base_config.id2label = dict(enumerate(classes))
    base_config.label2id = label2id
    base_config.pad_token_id = tokenizer.pad_token_id
    base_config.problem_type = "single_label_classification"
    base_config.use_cache = False
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "peft": peft.__version__,
                "accelerate": accelerate.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    local_model = Path(cfg.model_name)
    model_files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                   for p in sorted(local_model.iterdir()) if p.is_file()] if local_model.is_dir() else []
    identity = dict(config=asdict(cfg), pipeline_version=PIPELINE_VERSION, versions=versions,
                    resolved_revision=resolved_revision, local_model_files=model_files, classes=classes)
    # Which folds to execute and output locations do not change learned weights.
    for key in ["folds", "output_dir", "data_dir", "folds_path", "resume_completed_folds"]:
        identity["config"].pop(key)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for frame in [train, test, assignments]:
        digest.update(frame.to_csv(index=False).encode("utf-8"))
    run_hash = digest.hexdigest()[:20]
    run_dir = output_dir / "runs" / run_hash
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(identity, config=asdict(cfg), run_hash=run_hash)
    (run_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (run_dir / "labels.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    assignments.to_csv(run_dir / "fold_assignments.csv", index=False)
    tokenizer.save_pretrained(run_dir / "tokenizer")
    base_config.save_pretrained(run_dir / "base_config")
    print("Run artifacts:", run_dir.resolve())
    print("Effective batch size per training process:", cfg.train_batch_size * cfg.gradient_accumulation_steps)
    train_encoding = tokenize_passages(tokenizer, train.text, cfg.max_length)
    test_encoding = tokenize_passages(tokenizer, test.text, cfg.max_length)
    test_set = PassageDataset(test_encoding)
    oof = np.full((len(train), len(classes)), np.nan, dtype=np.float32)
    test_scores, records = [], []
    for fold in cfg.folds:
        valid_idx = np.flatnonzero(assignments.fold.to_numpy() == fold)
        train_idx = np.flatnonzero(assignments.fold.to_numpy() != fold)
        fold_dir = run_dir / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        score_path, marker = fold_dir / "scores.npz", fold_dir / "complete.json"
        if cfg.resume_completed_folds and marker.is_file() and score_path.is_file():
            metadata = json.loads(marker.read_text(encoding="utf-8"))
            assert metadata["run_hash"] == run_hash
            assert (fold_dir / "adapter/adapter_config.json").is_file()
            assert (fold_dir / "adapter/adapter_model.safetensors").is_file()
            with np.load(score_path, allow_pickle=False) as saved:
                assert saved["valid_ids"].tolist() == train.id.iloc[valid_idx].tolist()
                assert saved["test_ids"].tolist() == test.id.tolist()
                assert saved["classes"].tolist() == classes
                valid_logits = validate_scores(saved["valid_logits"], len(valid_idx), len(classes))
                test_logits = validate_scores(saved["test_logits"], len(test), len(classes))
            print(f"Fold {fold}: reused completed fold.")
        else:
            # Invalidate any previous completion marker before replacing artifacts.
            marker.unlink(missing_ok=True)
            valid_logits, test_logits = train_fold(cfg, base_config, resolved_revision, tokenizer,
                PassageDataset(train_encoding, y, train_idx), PassageDataset(train_encoding, y, valid_idx),
                test_set, fold_dir, fold)
            np.savez_compressed(score_path, valid_logits=valid_logits, test_logits=test_logits,
                valid_ids=train.id.iloc[valid_idx].to_numpy(dtype=str),
                test_ids=test.id.to_numpy(dtype=str), classes=np.array(classes, dtype=str))
            marker.write_text(json.dumps(dict(run_hash=run_hash, fold=fold)), encoding="utf-8")
        oof[valid_idx] = valid_logits
        test_scores.append(test_logits)
        record = dict(fold=fold, **classification_metrics(y[valid_idx], valid_logits))
        records.append(record)
        print(record)
    pd.DataFrame(records).to_csv(run_dir / "cv_scores.csv", index=False)
    covered = np.isfinite(oof).all(axis=1)
    oof_frame = train.loc[covered, ["id", "prompt_id", "model"]].copy()
    oof_frame["fold"] = assignments.loc[covered, "fold"].to_numpy()
    oof_frame["prediction"] = np.array(classes)[oof[covered].argmax(1)]
    oof_frame.to_csv(run_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(oof[covered], columns=classes).assign(id=train.id[covered].to_numpy()).to_csv(
        run_dir / "oof_logits.csv", index=False)
    ensemble_logits = np.mean(test_scores, axis=0)
    pd.DataFrame(ensemble_logits, columns=classes).assign(id=test.id.to_numpy()).to_csv(
        run_dir / "test_logits.csv", index=False)
    summary = dict(run_hash=run_hash, completed_folds=list(cfg.folds), rows=int(covered.sum()),
        complete_oof=bool(covered.all()), **classification_metrics(y[covered], oof[covered]),
        evaluation="Prompt-grouped development CV; checkpoints selected on these folds, not an independent holdout.")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([dict(model=label, support=int((y[covered] == i).sum()),
        recall=float(np.mean(oof[covered][y[covered] == i].argmax(1) == i)))
        for i, label in enumerate(classes)]).to_csv(run_dir / "class_metrics.csv", index=False)
    if covered.all():
        save_submission(test, ensemble_logits, classes, run_dir / "submission.parquet")
        save_submission(test, ensemble_logits, classes, output_dir / "submission.parquet")
        print("Submission:", output_dir / "submission.parquet")
    else:
        print("Partial development run: submission withheld until all five folds are requested.")
    print(json.dumps(summary, indent=2))
    return run_dir


def predict_saved_run(run_dir, test_path, output_path, base_model_path=None,
                      local_files_only=True, eval_batch_size=8):
    """Reload all five saved adapters and heads; predict a fresh hidden test file."""
    run_dir = Path(run_dir)
    settings = json.loads((run_dir / "run_settings.json").read_text(encoding="utf-8"))
    cfg = Config(**settings["config"])
    cfg.eval_batch_size = eval_batch_size
    cfg.local_files_only = local_files_only
    if base_model_path:
        cfg.model_name = str(base_model_path)
    preflight(cfg)
    classes = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
    base_config = AutoConfig.from_pretrained(run_dir / "base_config", local_files_only=True)
    assert [base_config.id2label[i] for i in range(len(classes))] == classes
    test = pd.read_csv(test_path, dtype={"id": str})
    assert len(test) and test[["id", "text"]].notna().all().all() and test.id.is_unique
    assert test.text.str.len().gt(0).all()
    dataset = PassageDataset(tokenize_passages(tokenizer, test.text, cfg.max_length))
    total = np.zeros((len(test), len(classes)), dtype=np.float32)
    for fold in range(1, 6):
        fold_dir = run_dir / f"fold_{fold}"
        assert json.loads((fold_dir / "complete.json").read_text())["run_hash"] == settings["run_hash"]
        base = load_backbone(cfg, base_config, settings["resolved_revision"])
        model = PeftModel.from_pretrained(base, fold_dir / "adapter", is_trainable=False,
                                          local_files_only=True)
        model.eval()
        trainer = Trainer(model=model, args=TrainingArguments(
            output_dir=str(Path(output_path).parent / "inference_logs"),
            per_device_eval_batch_size=eval_batch_size, report_to="none",
            bf16=cfg.precision == "bf16", fp16=cfg.precision == "fp16",
            remove_unused_columns=False, dataloader_num_workers=0),
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8))
        total += validate_scores(trainer.predict(dataset).predictions, len(test), len(classes)) / 5
        del trainer, model, base
        gc.collect()
        torch.cuda.empty_cache()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    return save_submission(test, total, classes, output_path)


# %% Command-line entry point (not embedded in the notebook)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--folds-path", default="")
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--predict-from", help="Saved run directory; skips training.")
    parser.add_argument("--test-path")
    parser.add_argument("--submission-path", default="submission.parquet")
    options = parser.parse_args()
    if options.predict_from:
        if not options.test_path:
            parser.error("--test-path is required with --predict-from.")
        predict_saved_run(options.predict_from, options.test_path, options.submission_path,
            base_model_path=options.model if options.model != "Qwen/Qwen3-4B" else None,
            local_files_only=not options.allow_downloads)
    else:
        run_training(Config(model_name=options.model, data_dir=options.data_dir,
            output_dir=options.output_dir, folds_path=options.folds_path,
            folds=tuple(options.folds), local_files_only=not options.allow_downloads))
