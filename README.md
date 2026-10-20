# Name That LLM — Kaggle Competition README

## Overview

**Name That LLM** is a Kaggle code competition focused on identifying which of 18 frontier language models authored a given text passage.

Each passage is an authentic, self-contained response to a prompt covering subjects such as philosophy, physics, mathematics, biology, computer science, and creative writing. Passages are approximately **40–250 words** long. The goal is to identify stylistic fingerprints in vocabulary, phrasing, punctuation, and sentence structure—not merely distinguish AI-generated text from human writing.

The competition dataset contains approximately **4,000 unlabeled test passages**. The training data contains **2,699 labeled passages** written in response to **150 prompts**.

## Competition Details

- **Platform:** Kaggle
- **Competition start:** October 14, 2026
- **Entry deadline:** January 6, 2027, at 11:59 PM UTC
- **Team merger deadline:** January 6, 2027, at 11:59 PM UTC
- **Final submission deadline:** January 13, 2027, at 11:59 PM UTC
- **Prizes:** $5,000 for each of the top 10 places
- **Competition format:** Code competition; submissions must be made through Kaggle Notebooks

The organizers may update the timeline. Check the official competition page for the latest details.

## Objective

For every row in `test.csv`, predict the language model that generated the passage. The prediction must be one of the 18 exact model labels listed below.

Because test prompts do not appear in the training set, models should generalize to **unseen prompts**. Avoid relying on prompt-specific keywords or topic shortcuts.

## Evaluation Metric

Submissions are evaluated using **balanced accuracy**, calculated as the average recall across all 18 model classes:

\[
\text{Balanced Accuracy} = \frac{1}{18}\sum_{c=1}^{18}\frac{TP_c}{TP_c + FN_c}
\]

where, for class \(c\):

- \(TP_c\) is the number of passages correctly assigned to class \(c\).
- \(FN_c\) is the number of passages belonging to class \(c\) that were assigned another label.

The test set is not guaranteed to contain equal numbers of passages from each model. Balanced accuracy gives every class equal weight, so performance on less frequent classes matters just as much as performance on frequent classes.

## Valid Model Labels

Predictions must match one of these labels **exactly**.

| Provider | Model label |
|---|---|
| OpenAI | `gpt-5.5` |
| OpenAI | `gpt-5.6-luna` |
| OpenAI | `gpt-5.6-sol` |
| OpenAI | `gpt-5.6-terra` |
| OpenAI | `gpt-6-astra` |
| Google | `gemini-3.1-pro-preview` |
| Google | `gemini-3.6-flash` |
| Google | `gemini-3.7-flash` |
| Google | `gemini-3.8-flash` |
| Anthropic | `claude-fable-5` |
| Anthropic | `claude-opus-4-6` |
| Anthropic | `claude-opus-4-8` |
| Anthropic | `claude-opus-5` |
| Anthropic | `claude-sonnet-5` |
| Qwen | `qwen3.8-max` |
| ZAI | `glm-5.3` |
| ZAI | `glm-5.3-flash` |
| Moonshot AI | `kimi-k3` |

## Dataset

### Files

| File | Description |
|---|---|
| `train.csv` | 2,699 labeled passages written for 150 prompts |
| `test.csv` | Three example rows during interactive notebook sessions; approximately 4,000 rows during the hidden scoring rerun |
| `sample_submission.parquet` | Example submission with the required `id` and `model` columns |

### `train.csv` columns

| Column | Type | Description |
|---|---|---|
| `id` | String | Unique anonymized passage identifier |
| `prompt_id` | String | Anonymized identifier for the prompt answered by the passage |
| `text` | String | The generated text passage |
| `model` | String | Ground-truth model label from the 18 valid labels |

### `test.csv` columns

| Column | Type | Description |
|---|---|---|
| `id` | String | Unique anonymized passage identifier |
| `text` | String | Unlabeled text passage to classify |

### Data notes

- Every passage is a model-generated completion.
- Only light formatting cleanup was applied, such as removing a bold-formatting wrapper around an entire passage.
- Test prompts are not present in `train.csv`.
- Passage lengths vary, so simple length-based rules are unlikely to generalize reliably.

## Submission Requirements

The notebook must read the test data from:

```text
/kaggle/input/competitions/name-that-llm/test.csv
```

It must write a file named **`submission.parquet`** to the notebook's working directory. The file must contain exactly these columns:

- `id` — each test ID, appearing exactly once
- `model` — a valid model label

A submission is rejected if it:

- Omits either required column.
- Contains null values.
- Repeats an ID or omits a test ID.
- Includes a model label outside the 18 valid labels.
- Uses a filename other than `submission.parquet`.

## Minimal Submission Example

Replace `predictions` with the output from your classifier.

```python
import pandas as pd

TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"

test = pd.read_csv(TEST_PATH)

# Replace this placeholder with predictions from your trained model.
predictions = ["gpt-5.5"] * len(test)

submission = pd.DataFrame({
    "id": test["id"],
    "model": predictions,
})

# Basic validation before saving.
valid_labels = {
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
}

assert submission.columns.tolist() == ["id", "model"]
assert len(submission) == len(test)
assert submission["id"].notna().all()
assert submission["id"].is_unique
assert submission["model"].notna().all()
assert submission["model"].isin(valid_labels).all()

submission.to_parquet("submission.parquet", index=False)
```

> **Important:** The placeholder assigns every passage to the same class and is only intended to demonstrate the required output format. It is not a competitive solution.

## Notebook Environment Constraints

- **CPU notebook runtime:** Maximum 9 hours
- **GPU notebook runtime:** Maximum 9 hours
- **Internet access:** Disabled during scoring
- **External data:** Freely and publicly available external data and pretrained models are allowed
- **Submission method:** Kaggle Notebook

Any external files or pretrained model artifacts needed at scoring time must be available through the permitted Kaggle environment; do not rely on downloading resources from the internet during the run.

## Modeling Considerations

Potential approaches to investigate include:

1. **Text-feature baselines:** word and character TF–IDF features with a linear classifier.
2. **Prompt-aware validation:** use `prompt_id` to keep passages from the same prompt together when constructing validation splits. This better simulates the unseen-prompt test setting than a random row split.
3. **Class-balanced training:** consider class weights or other imbalance-aware methods because balanced accuracy weights each class equally.
4. **Pretrained text representations:** evaluate publicly available language-model embeddings or encoders, subject to notebook runtime and offline availability constraints.
5. **Ensembling:** compare complementary feature-based and embedding-based models using validation balanced accuracy.
6. **Error analysis:** inspect per-class recall and confusion matrices to identify model families that are consistently confused.

These are candidate experiments, not guaranteed improvements. Use validation splits that reflect the hidden test setup and avoid tuning only for the public leaderboard.

## Citation

Yao Yan, Martyna Plomecka, and Ashley Oldacre. *Name That LLM*. Kaggle, 2026.

Competition page: <https://www.kaggle.com/competitions/name-that-llm>

## LinearSVC with five external datasets

[`src/tuned_linearsvc.ipynb`](src/tuned_linearsvc.ipynb) now loads the five requested
external datasets and compares pooled recipes against official-only baseline and
tuned anchors. [`src/feature_engineered_linearsvc.ipynb`](src/feature_engineered_linearsvc.ipynb)
is a separate experiment adding word-shape and function-word TF-IDF to character and
word/punctuation n-grams, optionally with standardized stylometry. Both run on CPU.
Upload either notebook to Kaggle while retaining the competition and these inputs:

- [abdullah1afify/ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations)
- [dophuchung/ntl-proxy-generations](https://www.kaggle.com/datasets/dophuchung/ntl-proxy-generations)
- [seyitkaangunes/ntl-extra-api-passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages)
- [zbigniewkirchner/ntl-extra-gpt-passages](https://www.kaggle.com/datasets/zbigniewkirchner/ntl-extra-gpt-passages)
- [prvsiyan/prvsiyans-extended-name-that-llm-dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset)

The source adapters are in [`src/linearsvc_external.py`](src/linearsvc_external.py),
embedded into both notebooks so they require no repository files on Kaggle.
The reference notebook establishes `label`/`model`, `text`, `prompt_id`,
`finish_reason`/`finish` mappings for several public files. The five live dataset
pages could not be read from the development session; therefore actual versioned
schemas are inspected at runtime, not assumed to have been remotely verified.
The loader also supports `response`/`passage` and model-name aliases, rejects
conflicting author columns, and exports the chosen mappings and original headers.

Discovery uses expected passage filenames and dataset-directory hints. If a dataset
version changes filenames, set `EXTERNAL_FILES` in the first configuration cell:

```python
EXTERNAL_FILES = {
    'abdullah1afify/ntl-generations': ['/kaggle/input/YOUR_DIRECTORY/YOUR_FILE.csv'],
    # Add overrides for any other source that needs an explicit file path.
}
```

All five sources are required by default; metadata files are skipped rather than
treated as training passages. For local use, put downloaded files under
`external_data/<dataset-slug>/` or set `EXTERNAL_ROOTS`. Dependencies: numpy,
pandas, scipy, scikit-learn, matplotlib, pyarrow. Run through the data-loading cell
first and inspect `external_schema_audit.csv` before starting the search.

Retained external examples must have a valid competition author, completed finish
status when that field exists, and 30-300 words. Raw passage formatting is kept.
Whitespace/case-normalized hashes detect duplicates without changing feature text.
Identical external text with conflicting labels is removed. Official passage matches
also exclude their identified external prompt groups. By default, literal external
prompt IDs matching official IDs are excluded conservatively; independent ID banks
can collide, so inspect source provenance before disabling that setting. Missing or
different IDs cannot prove that prompt semantics are disjoint; the CV report records
this limitation. Test passages do not fit vocabularies, scalers, or classifiers.

Both notebooks embed the exact saved official folds and compute OOF metrics only on
official validation rows. Default pooled weighting gives external rows 50% of each
class's fitting loss mass, with total weight kept at the official fitting-row count.
This prevents a large or unbalanced external source from overwhelming the official
data and keeps C comparisons on a similar loss scale. The engineered notebook also
tests 25%/75% external shares and pooled inverse-class weighting; it uses float32
sparse matrices. These five sources are a separate pool, not a claimed reproduction
of the reference notebook's curated 34,940 examples from fourteen sources.

Outputs include the submission, aligned OOF/test margins, convergence diagnostics,
`external_input_inventory.csv` (CSV headers, exported before source validation),
`external_schema_audit.csv`, `external_filter_summary.json`, `external_class_counts.csv`,
and `external_cleaned.parquet`. Local outputs are separated into
`linearsvc_tuned_output/` and `linearsvc_engineered_output/`. Kaggle writes to
`/kaggle/working` by default. Cache identities include external rows, filters and
adapter code, so old official-only feature caches are not reused accidentally.
Candidate selection remains a development estimate, not an independent holdout.

Regenerate both notebooks and check them with:

```powershell
python tools/build_feature_engineered_linearsvc.py
python tools/validate_external_linearsvc.py
# Requires sklearn/scipy/matplotlib; runs actual small grouped SVC fits for both notebooks.
python tools/validate_external_linearsvc.py --smoke
```

## Released two-stage checkpoint continuation

Use [`src/checkpoint_lora_classifier.ipynb`](src/checkpoint_lora_classifier.ipynb)
for the checkpoint-based classifier requested after inspecting Teach the Model.
[`src/checkpoint_lora_classifier.py`](src/checkpoint_lora_classifier.py) is its Python
implementation. This is separate from the earlier generic Qwen3-4B baseline below.

Attach the official competition data, `nishantdahal/ntl-two-stage-lora`, the five
requested supplemental passage datasets, and the exact Qwen3-8B-Base and
Qwen3-14B-Base model weights. Install
[`requirements-checkpoint-lora.txt`](requirements-checkpoint-lora.txt) in the GPU
environment before running offline. Standard unquantized LoRA continuation splits
decoder layers across the selected CUDA GPUs, or uses one GPU when only one is
available. It loads existing adapters, the eight learned LayerNorms,
and both trained readout heads; it never replaces them with newly initialized heads.

On Kaggle, keep the supplied CUDA PyTorch installation; the checkpoint requirements
file deliberately does not request a torch replacement. Restart the kernel after
installing additional packages, then run the notebook's PyTorch preflight first.
The notebook shows reference imports, constants and functions directly in separate
readable cells; it no longer embeds a giant source string in exec(). A registered
reference namespace collects those visible functions. Its json/os/re imports are
explicit, and the numbered runtime cell supplies the Transformer/safetensors imports.

The debugging layout has one function/class per definition cell and independent
execution cells for runtime/assets, official data, supplemental data, each model's
metadata/base path, output setup, 8B continuation, 14B continuation, SVC scoring,
test groups, each LoRA member, and final probability balancing/export. An early
input-inventory cell prints every attached model config without loading weights.
After correcting an input, rerun the failed execution cell and those below it.
After changing CFG, restart the execution section to refresh dependent data/paths
and the run identity together. Finished training stages retain their resume behavior.
The original all-in-one function remains in the Python script for CLI use.

`parallelism='auto'` uses all visible GPUs by default; `gpu_ids=(0, 1)` restricts
training to those two, and `parallelism='single'` uses one. The notebook prints GPU
names, memory, precision and each model's layer map. Frozen weights are streamed
directly to an explicit GPU-only map, balanced by free memory with
`gpu_memory_reserve_gib=3.0` reserved per GPU for training. Loader dispatch hooks
are replaced by differentiable layer-input transfers before training. Activations,
rotary inputs and attention masks follow the decoder layers; pooled features move
to the classifier heads on the primary GPU. Checkpoint recomputation captures RNG
on each layer's GPU. This is single-process model parallelism: the 8B and 14B
members still train sequentially, and additional GPUs primarily provide memory.

`precision='auto'` selects native BF16 if every selected GPU supports it; otherwise
it uses FP16 with gradient scaling, allowing T4 sessions. Explicit `bf16` or `fp16`
is also accepted. `micro_triplets_per_batch=1` processes three passages at a time
and accumulates gradients to `triplets_per_batch=6` before an optimizer step.
Centering always sees complete triplets; external class-weighted losses are
accumulated using their weight sums to preserve the effective-batch objective.
Padding is trimmed per microbatch. These defaults address backward-pass memory
pressure without reducing the effective batch size or quantizing base weights.
The model weights and training reserve must still fit on the selected GPUs.
Restart the Kaggle kernel before using the updated notebook after an OOM, since
the failed cell's traceback can retain live CUDA tensors. New configuration fields
and the updated pipeline identity create a new run directory.

If continuation fails with `Found an incompatible version of torchao` (for example,
0.10.0 with a PEFT version requiring 0.16.0), use the regenerated notebook. Its dense
adapter loader catches that specific optional-backend probe failure and temporarily
disables torchao dispatch only during adapter loading. Other import/load errors still
propagate, quantized models are rejected, and the original probe is restored afterward.
The CUDA PyTorch installation and checkpoint tensors are unchanged. Package versions
are printed by the environment cell. The `UNEXPECTED` upper-layer and `lm_head` keys
in the shown load report are expected: the reference deliberately retains only `keep`
decoder layers and uses classifier heads instead of the language-model output head.

Run the dependency-free regression check with
`python tools/validate_dense_peft_adapter.py`. The full CPU validator below additionally
requires PyTorch; actual checkpoint continuation still requires the Kaggle GPU assets.

If `import torch` itself raises an error such as `partially initialized module
'torch' has no attribute 'library'`, the traceback precedes model/data loading.
Restart the kernel/session and test `import torch` before rerunning installation
cells. The traceback alone does not distinguish mixed installation files from
leftover failed-import state. If the fresh import still fails, collect a fresh-process
diagnostic using only the standard library:

```python
import sys, subprocess, importlib.metadata as metadata
print('Python:', sys.version)
print('Installed torch:', metadata.version('torch'))
probe = subprocess.run(
    [sys.executable, '-c',
     'import torch; print(torch.__version__, torch.__file__, torch.version.cuda); '
     'print(torch.ones(1), torch.cuda.is_available())'],
    capture_output=True, text=True,
)
print('Exit:', probe.returncode)
print(probe.stdout)
print(probe.stderr)
```

The asset layout is established by the dataset description supplied by the user:
`pool_v1.parquet` (34,940 public passages), `lora8b_v1/`, `lora14b_v1/`. Each model
folder has `meta.json`, `heads.safetensors` and `adapter/`. Runtime metadata and tensor
shapes determine pooling layers, maximum length, hidden dimensions and label order.
Base-model discovery scans every attached config rather than requiring a folder-name
substring. It checks architecture and complete model weights/shards, and uses the
config's declared model identity or path to establish Base provenance. Architecture
alone cannot distinguish Base from post-trained Qwen3. If identity is missing or
ambiguous, explicitly set `base_dirs` after confirming the model source. The complete
scan is printed and saved as `base_input_inventory.json`; absent full weights are
reported separately from a name/path mismatch.
Unexpected layouts/task wrappers fail explicitly. Adapter values are compared with
the loaded tensors; the forward pass is compared with the original merged-weight
reference before training. The remote metadata/tensor files were not accessible
locally, so the full released-checkpoint load remains a GPU-environment check.

Defaults follow the supplied notebook's documented recipe: six same-prompt triplets
per step, ordinary-plus-centered cross-entropy, one public epoch at adapter/head
learning rates 1e-4/1e-3, then two official epochs at 5e-5/5e-4; 10% warmup and cosine
decay. The public continuation data merges the released pool with the five added
datasets, retaining a single copy of duplicate passages and excluding official-text
matches. The released curated pool is not subjected to newly invented style filters.
Supplemental completion/length/formatting ingestion follows the supplied reference.
Supplemental discovery inspects CSV/Parquet files in the source's attached dataset
directory and checks their actual passage/author columns. `gen_passages.csv` is not
assumed to be the filename for `zbigniewkirchner/ntl-extra-gpt-passages`. Set
`extra_files[source]` to an actual file, list of files or dataset directory when a
mount has a different name. Metadata files are reported and skipped. Every selected
passage file is validated on its full contents; its first few rows do not determine
whether it is accepted.
The resulting training code is a new continuation implementation of the documented
recipe; the reference notebook supplies inference code, not its original offline trainer.

Actual prompt identifiers/text are required for centered triplet training; set
`column_overrides[source]['prompt']` if a file uses a different field. No topic clusters
or fabricated identifiers are substituted for missing training-prompt metadata.
Prompt IDs are namespaced by source, with no assumed alignment to official IDs.
Groups with fewer than three distinct authors are reported and excluded from triplet
training; their passages remain available to the SVC. An epoch covers eligible rows,
filling incomplete triplets from the same prompt using distinct authors. This explicit
sampler is part of the continuation implementation, not a claim to reproduce the
unavailable original sampler byte for byte.

`mode='continue_train'` continues both released models and saves checkpoints in the
original adapter/heads/meta layout. `mode='inference'` uses the supplied assets directly.
The inference pipeline retains the reference's four-view SVC, 8B/14B log-probability
weights, content grouping, centered heads, 8B Gaussian head and final Sinkhorn step.
The separate 15% legacy ensemble requires many additional assets and is omitted;
there is no claim to reproduce its full 0.600 score. Copied numerical function bodies
in [`src/teach_model_reference.py`](src/teach_model_reference.py) are checked against
the supplied notebook's AST rather than rewritten from memory.

The supplied models already trained on all 2,699 official rows. Official-fold OOF
evaluation from those weights would not be independent, so this notebook reports
training losses and predictions without claiming a new official CV score. Original
assets contain no optimizer state; each continuation stage starts a new optimizer.
Finished stages can be reused, while an interrupted stage restarts from the preceding
finished checkpoint. Use an inference-only notebook with attached continued assets
for scoring without retraining. Run folders include adapter/head checkpoints, the
merged public pool, actual schema selections, history, settings, group assignments,
probabilities, submission and attribution. `/kaggle/working/submission.parquet` is
written by the notebook defaults.

Preserve [`src/CHECKPOINT_LORA_ATTRIBUTION.md`](src/CHECKPOINT_LORA_ATTRIBUTION.md)
and the generated `ATTRIBUTION.txt`. The supplied bundle is CC BY-SA 4.0 and its base
models are Apache 2.0, as identified by the asset author.

```powershell
python tools/build_checkpoint_lora.py
# CPU validation requires torch/numpy/pandas/nbformat/sklearn.
python tools/validate_checkpoint_lora.py
# Placement/precision, accumulated gradients, and tiny real Qwen3/PEFT round-trip.
python tools/validate_checkpoint_multigpu.py
# On a CUDA machine with at least two GPUs, also exercise cross-GPU backward.
python tools/validate_checkpoint_multigpu.py --gpu-smoke
```

## Qwen3 LoRA baseline

[`src/qwen3_lora.ipynb`](src/qwen3_lora.ipynb) is a standalone GPU notebook;
[`src/qwen3_lora.py`](src/qwen3_lora.py) contains the same training and inference code.
It uses **ordinary LoRA with an unquantized BF16 Qwen3 backbone** and a trainable
18-class classification head. The default checkpoint is `Qwen/Qwen3-4B`; set
`model_name` to a larger dense Qwen3 checkpoint if desired. No quantization is used.

Install a CUDA-enabled PyTorch build for your GPU, then install
[`requirements-qwen3-lora.txt`](requirements-qwen3-lora.txt) in that environment and
restart the notebook kernel. The implementation targets Transformers 4.57.1 and
PEFT 0.17.1. A GPU supporting BF16 is the default; explicitly choose `precision="fp16"`
in Python/the notebook for older hardware.

Start by editing `CFG` in the notebook. A first-fold run uses `folds=(1,)`; the
default `(1, 2, 3, 4, 5)` runs complete cross-validation and produces a submission.
Original fold assignments are embedded in the notebook and validated by training ID,
prompt ID, and label. The Python script reads the existing fold export from the project.
Do not substitute a random row split: hidden-test prompts are unseen.

For online training with the script, run from the project root:

```powershell
python src/qwen3_lora.py --model Qwen/Qwen3-4B --allow-downloads
```

Without `--allow-downloads`, all checkpoint files must already be cached or the model
must be a local directory. For offline Kaggle scoring, attach the base checkpoint,
completed run directory, and dependencies before running. The notebook supports a
separate `MODE="predict"` that reloads the five adapters and classifier heads against
the current hidden test file. Set `SAVED_RUN_DIR` and `INFERENCE_BASE_MODEL_PATH` to
the attached artifact directories. Equivalent CLI inference is:

```powershell
python src/qwen3_lora.py --predict-from PATH_TO_RUN --model PATH_TO_LOCAL_QWEN3 --test-path test.csv --submission-path submission.parquet
```

Training preserves passage formatting, measures token lengths/truncation, and uses
cross-entropy with no class weighting because training classes are already balanced.
Defaults: length 1,024; LoRA rank/alpha 8/16; dropout 0.05; attention and MLP adapters;
adapter/head learning rates 1e-4/5e-4; effective batch size 32 per process; up to three
epochs; best checkpoint selected by validation balanced accuracy. Fold test logits
are averaged equally. The full run's OOF score can be compared with the tuned
LinearSVC's 36.45% development score on the same folds. Checkpoint selection uses
these folds, so this remains a development estimate rather than an independent holdout.

Artifacts go under `qwen3_lora_output/runs/<hash>/` locally or
`/kaggle/working/runs/<hash>/` on Kaggle: adapters with classifier heads, tokenizer,
base configuration, label order, fold assignments, histories, OOF/test logits,
per-class recall, and metrics. A complete five-fold run writes `submission.parquet`
in the output directory as well. Partial runs withhold submissions. Completed folds
can be reused; an interrupted fold retrains from the base model. Preserve the run
directory to reuse it across sessions. Increment `PIPELINE_VERSION` after manually
editing training/preprocessing code; cache identity includes input data, settings,
versions, resolved model revision, and local checkpoint file metadata. A relocated
local base checkpoint must contain the original training weights.

Regenerate and validate the notebook with:

```powershell
python tools/build_qwen3_lora.py
python tools/validate_qwen3_lora.py
# With the training dependencies installed: real tiny CPU Qwen3/LoRA integration.
python tools/validate_qwen3_lora.py --model-smoke
```
