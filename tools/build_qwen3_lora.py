"""Build a standalone Kaggle notebook with the exact saved prompt folds embedded."""
from pathlib import Path
import json
import textwrap


ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind, source):
        cell = dict(cell_type=kind, metadata={}, id=f"qwen3-lora-{len(cells):02d}",
                    source=textwrap.dedent(source).strip() + "\n")
        if kind == "code":
            compile(cell["source"], "qwen3_lora.ipynb", "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # Qwen3 LoRA classifier: Name That LLM

    Ordinary **LoRA with an unquantized BF16 backbone** and a trainable 18-class head.
    Default: `Qwen/Qwen3-4B`; change to a larger dense Qwen3 checkpoint if desired.
    Uses original text formatting, cross-entropy, and the exact five saved prompt folds.
    Checkpoints are selected by balanced accuracy. No chat template or generation is used.

    **Before running:** enable a CUDA GPU with BF16 support. Install the project's
    `requirements-qwen3-lora.txt` into the GPU environment and restart the kernel.
    The supported API stack uses `transformers==4.57.1`, `peft==0.17.1`,
    `accelerate>=1.4,<2`, CUDA PyTorch `>=2.6,<3`, numpy, pandas, packaging,
    safetensors, and pyarrow. This notebook does not install packages automatically.

    For offline Kaggle scoring, attach a local Qwen3 checkpoint and all dependencies
    before disabling internet. Set `model_name` to that local directory and keep
    `local_files_only=True`. To prepare weights online instead, set it to `False`.
    """)
    source = (ROOT / "src/qwen3_lora.py").read_text(encoding="utf-8")
    sections = source.split("# %% ")[1:]
    add("code", sections[0].split("\n", 1)[1])
    add("markdown", """
    Edit these settings before running. `folds=(1,)` performs a first-fold check;
    switch back to all five folds for complete OOF scores and a submission. Completed
    folds with identical data/settings are reused. An interrupted fold restarts its
    training; optimizer checkpoints are not retained. Increase `PIPELINE_VERSION`
    above after manually editing training or preprocessing code.

    `train_batch_size * gradient_accumulation_steps` is 32 per training process by
    default. Increase the batch size if useful, adjusting accumulation to keep this
    effective batch size fixed. Token truncation statistics are printed before training.
    """)
    add("code", """
    CFG = Config(
        model_name="Qwen/Qwen3-4B",  # For scoring: local /kaggle/input/... directory.
        local_files_only=True,      # False only while preparing weights online.
        max_length=1024,
        train_batch_size=4,
        gradient_accumulation_steps=8,
        eval_batch_size=8,
        precision="bf16",
        folds=(1, 2, 3, 4, 5),
    )
    MODE = "train"                 # "predict" reloads an existing five-fold run.
    SAVED_RUN_DIR = ""             # For predict: attached runs/<hash> directory.
    INFERENCE_BASE_MODEL_PATH = None  # For predict: attached local Qwen3 weights.
    INFERENCE_TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"
    INFERENCE_SUBMISSION_PATH = "/kaggle/working/submission.parquet"
    """)
    for section in sections[1:]:
        title, body = section.split("\n", 1)
        if title.startswith("Command-line entry point"):
            continue
        add("markdown", title)
        add("code", body)
    add("markdown", """
    The original LinearSVC fold export is embedded below so this notebook is standalone.
    It is joined by training ID and checked against prompt IDs and ground-truth labels.
    Set `CFG.folds_path` to override it explicitly. No fold assignments are regenerated.
    """)
    frozen = (ROOT / "results_TunedLinearSVC/fold_assignments.csv").read_text(encoding="utf-8")
    add("code", "FROZEN_FOLDS_CSV = " + repr(frozen))
    add("code", """
    if MODE == "train":
        RUN_DIR = run_training(CFG, frozen_folds_csv=FROZEN_FOLDS_CSV)
    elif MODE == "predict":
        if not SAVED_RUN_DIR:
            raise ValueError("Set SAVED_RUN_DIR to an existing five-fold run directory.")
        submission = predict_saved_run(
            SAVED_RUN_DIR, INFERENCE_TEST_PATH, INFERENCE_SUBMISSION_PATH,
            base_model_path=INFERENCE_BASE_MODEL_PATH,
            local_files_only=True, eval_batch_size=CFG.eval_batch_size,
        )
        print(submission.head())
    else:
        raise ValueError("MODE must be 'train' or 'predict'.")
    """)
    add("markdown", """
    Artifacts are saved under `runs/<run_hash>/`: adapters including the classifier
    head, tokenizer, base configuration, label mapping, exact folds, epoch histories,
    per-fold scores, OOF logits/predictions, class recall, test logits, and summary.
    A complete five-fold run also writes `submission.parquet` in the output directory
    (`/kaggle/working` by default). Fold test logits are averaged equally.

    For inference-only scoring, attach the entire completed run plus its original
    base checkpoint. Set `MODE="predict"`, `SAVED_RUN_DIR`, and
    `INFERENCE_BASE_MODEL_PATH`. The code reloads each adapter and classifier head
    and predicts the current test file; it does not reuse the three example test rows.

    Compare complete OOF balanced accuracy with the tuned LinearSVC's **36.45%** on
    the same folds. This is development CV with checkpoint selection, not an
    independent holdout. Saved OOF logits can support a later ensemble experiment.
    """)
    notebook = dict(cells=cells, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python", version="3.11"),
        kaggle=dict(accelerator="gpu", isInternetEnabled=False)), nbformat=4, nbformat_minor=5)
    target = ROOT / "src/qwen3_lora.ipynb"
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(target)
    return target


if __name__ == "__main__":
    build()
