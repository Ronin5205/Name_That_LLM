"""Audit saved C1-C5 artifacts without importing ML runtimes or unpickling models."""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check_safetensors(path):
    with path.open('rb') as stream:
        raw=stream.read(8)
        assert len(raw)==8, f'Truncated tensor header: {path}'
        length=struct.unpack('<Q',raw)[0]
        assert 0<length<128*1024**2, f'Invalid tensor header: {path}'
        header=json.loads(stream.read(length))
    payload=path.stat().st_size-8-length
    ranges=[]
    sizes={'F64':8,'F32':4,'F16':2,'BF16':2,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}
    for name,tensor in header.items():
        if name=='__metadata__': continue
        start,end=tensor['data_offsets']
        assert 0<=start<=end<=payload, f'Truncated tensor payload: {path}:{name}'
        if tensor['dtype'] in sizes:
            assert end-start==math.prod(tensor['shape'])*sizes[tensor['dtype']], f'Wrong tensor size: {path}:{name}'
        ranges.append((start,end))
    ranges.sort()
    assert ranges and ranges[0][0]==0 and ranges[-1][1]==payload
    assert all(a[1]==b[0] for a,b in zip(ranges,ranges[1:])), f'Noncontiguous tensor payload: {path}'
    return len(ranges)


def audit(root):
    result=[];full_signatures=[];full_ids=[]
    ignore={'stage','folds','manifest','related_prompts','confirm_frozen_recipe','artifact_dir','path_overrides'}
    for bundle in sorted(root.glob('C[1-5]')):
        item=dict(bundle=bundle.name,metrics=[],artifacts=[],scores=[],bytes=sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()))
        with (bundle/'split_manifest.csv').open(newline='',encoding='utf-8') as stream:
            rows=list(csv.DictReader(stream))
        item['manifest_rows']=len(rows)
        item['fold_counts']={fold:sum(r['fold']==fold for r in rows) for fold in sorted({r['fold'] for r in rows})}
        ledger=json.loads((bundle/'ledger.json').read_text())
        assert all(e['status']=='completed' for e in ledger), f'Incomplete ledger: {bundle}'
        for metric in sorted(bundle.glob('*/metrics.json')):
            item['metrics'].append(dict(experiment=metric.parent.name,**json.loads(metric.read_text())))
        for path in sorted(bundle.glob('*/*scores.npz')):
            with np.load(path,allow_pickle=False) as z:
                prob=z['prob'];labels=z['labels'];ids=z['ids']
                assert prob.shape==(len(ids),len(labels)) and len(labels)==18 and len(set(ids))==len(ids), path
                assert np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(1),1.,atol=1e-4), path
                score=dict(path=str(path.relative_to(root)),rows=len(ids),classes=len(labels),stage=str(z['stage']),
                    data_hash=str(z['data_hash']),split_hash=str(z['split_hash']))
                item['scores'].append(score)
                if path.name=='dev_scores.npz':
                    full_signatures.append((str(z['data_hash']),str(z['split_hash']),tuple(labels)))
                    full_ids.append(ids.copy())
        for path in sorted(bundle.rglob('artifact.json')):
            meta=json.loads(path.read_text());folder=path.parent;kind=meta['kind']
            assert meta['config']['stage']=='final' and len(meta['labels'])==18, path
            required={'sklearn':['model.joblib'],'frozen':['head.joblib'],
                      'neural':['head.pt','tokenizer/tokenizer_config.json','backbone']}[kind]
            for name in required:
                target=folder/name
                assert target.exists() and (not target.is_file() or target.stat().st_size>0), target
            tensor_count=0
            if kind=='neural':
                for tensor_path in (folder/'backbone').glob('*.safetensors'):
                    tensor_count+=check_safetensors(tensor_path)
                assert tensor_count>0, f'Missing backbone weights: {folder}'
                assert zipfile.is_zipfile(folder/'head.pt'), f'Truncated PyTorch head: {folder}'
                config_name='adapter_config.json' if meta['config'].get('lora') else 'config.json'
                json.loads((folder/'backbone'/config_name).read_text())
                json.loads((folder/'tokenizer'/'tokenizer_config.json').read_text())
            dev=folder.parent/'dev_scores.npz'
            if dev.exists():
                with np.load(dev,allow_pickle=False) as z:
                    cfg=json.loads(str(z['config']))
                    assert {k:v for k,v in cfg.items() if k not in ignore}=={k:v for k,v in meta['config'].items() if k not in ignore}, path
                    assert str(z['data_hash'])==meta['data_hash'] and z['labels'].tolist()==meta['labels'], path
            item['artifacts'].append(dict(path=str(folder.relative_to(root)),kind=kind,full_development=dev.exists(),
                tensor_count=tensor_count,config=meta['config']))
        result.append(item)
    assert len(result)==5, 'Expected output folders C1-C5'
    assert len(set(full_signatures))==1, 'Full-development scores use different data, splits or labels'
    assert all(np.array_equal(full_ids[0],ids) for ids in full_ids), 'Development score row ordering differs'
    return result


def write_guide(root, result):
    lines=['# Saved notebook outputs', '',
        'This report describes the files currently saved in `Output_Notebooks/C1` through `C5`. Scores are development results, not leaderboard scores. Generated by `python tools/verify_output_artifacts.py --write-guide`.', '',
        '## Current selection', '',
        'C6 can automatically compare the final artifacts from C1, C2 and C3: they share the same 2,159 development rows, 18 class labels, training-data hash and grouped-split hash. C1 is currently the highest-scoring eligible final model. C4 has a usable final LoRA adapter but only one-fold pilot validation; C5 has diagnostics only. Default C6 selects one model, rather than automatically blending them.', '',
        '| Bundle | Saved final model | Balanced accuracy | Top-3 accuracy | C6 automatic selection |',
        '|---|---|---:|---:|---|']
    for item in result:
        if item['artifacts']:
            artifact=item['artifacts'][0];name=artifact['config']['name']
        else:
            artifact=None;name=item['metrics'][0]['experiment']
        metric=next(m for m in item['metrics'] if m['experiment']==name)
        eligible=bool(artifact and artifact['full_development'])
        lines.append(f"| {item['bundle']} | {name if artifact else 'None; '+name+' diagnostic'} | {metric['balanced_accuracy']:.2%} | {metric['top3_accuracy']:.2%} | {'Eligible' if eligible else 'Skipped'} |")
    descriptions={
        'C1':'CPU sparse-text and writing-style experiments. `style_combined` is the selected final classifier; its joblib file includes fitted preprocessing and classification. It needs no external model checkpoint.',
        'C2':'Frozen Qwen3 embedding features plus a fitted linear classifier. The final artifact stores the classifier, not the embedding backbone. Attach the exact Qwen3-Embedding-0.6B base snapshot, or map its old path through `PATH_OVERRIDES`.',
        'C3':'ModernBERT-base fine-tuning with cross-entropy and a controlled contrastive comparison. Cross-entropy won within C3; only that recipe has a full-data final artifact. The artifact includes the complete fine-tuned backbone, tokenizer and classifier head, so the original ModernBERT attachment is not needed in C6.',
        'C4':'Qwen3-0.6B frozen hidden-state features and LoRA adaptation. LoRA won the one-fold pilot and was fitted on all training rows. The final artifact contains an adapter, tokenizer and classifier head; the original Qwen3-0.6B base snapshot is still needed. Its pilot score is not directly comparable with the four-fold C1-C3 scores. Automatic C6 discovery skips it. Deliberate use requires explicit `ARTIFACT_PATHS` and weights (a single adapter uses `[1.0]`).',
        'C5':'Few-shot decoder attribution on three development prompt groups. This is a diagnostic, not a fitted final model. It supplies no submission artifact to C6. Its evaluation scope differs from C1-C4.',
    }
    for item in result:
        lines.extend(['',f"## {item['bundle']}",'',descriptions[item['bundle']],'',
            f"Folder size: {item['bytes']/2**20:.2f} MiB. Split manifest: {item['manifest_rows']:,} training rows; {item['fold_counts'].get('-1',0):,} reserved holdout rows. No holdout scores were exported.",'',
            '| Experiment | Balanced accuracy | Top-3 accuracy |','|---|---:|---:|'])
        for m in item['metrics']:
            lines.append(f"| {m['experiment']} | {m['balanced_accuracy']:.2%} | {m['top3_accuracy']:.2%} |")
        for a in item['artifacts']: lines.extend(['',f"Final artifact: `{a['path']}`."])
        for s in item['scores']:
            if s['stage'] in ['pilot','final']:
                lines.append(f"- `{s['path']}`: {s['stage']}, {s['rows']:,} rows × {s['classes']} classes.")
    lines.extend(['','## What the files mean','',
        '| File or folder | Contents |','|---|---|',
        '| `preflight.json` | Packages, inputs and exports checked during the original run. |',
        '| `split_manifest.csv` | Row IDs, prompt groups and fold assignments; fold -1 is the reserved holdout. |',
        '| `plan.json` | Requested experiments and settings; absent from the C5 diagnostic export. |',
        '| `ledger.json` | Experiment completion status and timing records. |',
        '| `<experiment>/metrics.json` | Aggregate development or pilot balanced/top-3 accuracy. |',
        '| `fold_*.json`, `*_classes.csv`, `*_confusion.csv` | Fold metrics, per-class metrics and confusion matrices. |',
        '| `dev_scores.npz` | Full four-fold out-of-fold probabilities, row IDs, labels, configuration and split/data hashes. |',
        '| `pilot_scores.npz` | Partial-fold or diagnostic probabilities; not full-development validation. |',
        '| `partial_oof.npy` | Incrementally saved fold probabilities; uncovered rows remain NaN. |',
        '| `final_scores.npz` | Probabilities for the exported run’s test input, not new validation scores. |',
        '| `artifact/` | The selected recipe fitted on all training rows, plus its saved class/data metadata. |',
        '| `feature_cache/` | Cached vectors; optional for C6 if the base checkpoint is attached. |',
        '| `versions.json`, `runtime.json`, `config.json` | Saved software versions, latest experiment timing and settings. Runtime may describe the final refit rather than total notebook duration. |',
        '| `submission.parquet` | Prediction labels produced by that bundle. C1-C4 have this file; C5 does not. |','',
        'The current `final_scores.npz` files contain only three test rows. C6 regenerates predictions against the test CSV present in the published/scoring run; it does not reuse those three-row probabilities for a changed test set.', '',
        '## Feed these outputs into C6','',
        '1. Upload this folder as a Kaggle dataset, keeping the C1/C2/C3/C4/C5 directory structure, or attach the saved notebook outputs directly.',
        '2. In C6 Cell 1, set `OUTPUT_FOLDERS` to the actual mounted `/kaggle/input/...` collection folder; leave it empty to search all attached inputs. Set `COMPETITION_PATH` if automatic CSV discovery does not find your competition.',
        '3. Attach Qwen3-Embedding-0.6B for C2. Its original path is `/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/0.6b/1`; use `PATH_OVERRIDES` if it mounts elsewhere. C3 is self-contained. C4’s decoder base is required only if deliberately including its adapter.',
        '4. Select T4 ×2 for neural inference. `USE_TWO_GPUS=True`, `INFERENCE_BATCH_PER_GPU=16` and SDPA are defaults. Neural and supported Qwen/hidden feature batches split across up to two GPUs; CPU models remain on CPU. Quantized adapters and generative inference remain single-GPU. Small test inputs may not benefit from parallelism.',
        '5. Run the path verification, setup, component selection and final published-run preflight cells, then save a Run All version. The published run repeats these checks automatically. The final preflight performs CUDA tests, actual sample inference for selected models, probability checks and a real parquet round trip.',
        '6. Submit `/kaggle/working/submission.parquet`. Inspect `C6_submission/published_preflight.json`, `selected_components.json` and `ledger.json` in the saved output.', '',
        '## Verification scope','',
        'Local audit passed: completed ledgers, required saved files, all saved probability arrays and row/class shapes, common full-development data/splits/order, final-versus-development recipe equality, and safetensors header/payload bounds. Model pickle files were not deserialized. The workstation lacks the ML/GPU runtime, so end-to-end model loading, numerical GPU parity and published Kaggle execution must be confirmed by C6’s runtime preflight.',''])
    target=root/'OUTPUTS_GUIDE.md';target.write_text('\n'.join(lines),encoding='utf-8')
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'Output_Notebooks')
    parser.add_argument('--write-guide',action='store_true')
    args=parser.parse_args()
    report=audit(args.root)
    print('PASS:',len(report),'bundles;',sum(len(x['scores']) for x in report),'probability archives;',sum(len(x['artifacts']) for x in report),'final artifacts')
    if args.write_guide: print('WROTE',write_guide(args.root,report))
