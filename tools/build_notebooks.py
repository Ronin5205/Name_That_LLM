"""Build standalone Kaggle notebooks; shared source is embedded, not imported on Kaggle."""
from pathlib import Path
import ast
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks' / 'individual'

COMMON = r'''
import os, gc, re, json, time, hashlib, random, platform, importlib.metadata
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from scipy.special import softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report, top_k_accuracy_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
DATA = Path('/kaggle/input/competitions/name-that-llm')
if not DATA.exists():
    DATA = next((p for p in [Path.cwd(), Path.cwd().parent] if (p/'train.csv').exists()), DATA)
WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()/'notebook_outputs'
WORK.mkdir(exist_ok=True, parents=True)
train = pd.read_csv(DATA/'train.csv', dtype={'id': str, 'prompt_id': str})
test = pd.read_csv(DATA/'test.csv', dtype={'id': str})
assert {'id','prompt_id','text','model'} <= set(train)
assert train.id.is_unique and test.id.is_unique
assert not train[['id','prompt_id','text','model']].isna().any().any()
assert not test[['id','text']].isna().any().any()
LABELS = np.array(sorted(train.model.unique()))
K = len(LABELS)
assert K == 18
y = pd.Categorical(train.model, categories=LABELS).codes.astype('int64')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def recipe_signature(cfg):
    operational={'stage','folds','manifest','related_prompts','confirm_frozen_recipe','artifact_dir','path_overrides'}
    return digest({k:v for k,v in cfg.items() if k not in operational})

DATA_HASH = digest(train[['id','prompt_id','text','model']].to_dict('records'))

def make_manifest(related=None):
    # Optional CSV prompt_id,group_id must map ALL prompt IDs. Use it after auditing related tasks.
    group = train.prompt_id.astype(str).copy()
    if related:
        links = pd.read_csv(related, dtype=str)
        assert links.prompt_id.is_unique
        group = train.prompt_id.map(links.set_index('prompt_id').group_id)
        assert group.notna().all(), 'Related-prompt map must cover every training prompt'
    dev, hold = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(train, y, group))
    fold = np.full(len(train), -1, dtype=int)
    for f, (_, va) in enumerate(GroupKFold(4).split(dev, y[dev], group.iloc[dev])):
        fold[dev[va]] = f
    m = train[['id','prompt_id']].copy()
    m['group_id'], m['fold'] = group.to_numpy(), fold
    return m

def load_manifest(path=None, related=None):
    expected = make_manifest(related)
    if path:
        m = pd.read_csv(path, dtype={'id': str, 'prompt_id': str, 'group_id': str})
        assert m.id.is_unique and set(m.id) == set(train.id)
        m = m.set_index('id').loc[train.id].reset_index()
        assert np.array_equal(m.prompt_id, train.prompt_id)
        assert set(m.fold) == {-1,0,1,2,3}
        assert m[['prompt_id','group_id','fold']].notna().all().all()
        assert m.groupby('prompt_id').fold.nunique().max() == 1
        assert m.groupby('group_id').fold.nunique().max() == 1
    else:
        m = expected
    for f in [-1,0,1,2,3]:
        assert set(y[m.fold.to_numpy() == f]) == set(range(K))
    return m

def submission(prob):
    assert prob.shape == (len(test), K) and np.isfinite(prob).all()
    out = pd.DataFrame({'id': test.id, 'model': LABELS[prob.argmax(1)]})
    assert list(out) == ['id','model'] and not out.isna().any().any()
    assert out.id.is_unique and set(out.id) == set(test.id)
    assert out.model.isin(LABELS).all()
    out.to_parquet(WORK/'submission.parquet', index=False)
    print('Saved', WORK/'submission.parquet', out.shape)
    return out

def report(indices, prob, folder, name='metrics'):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    pred = prob.argmax(1)
    result = {'balanced_accuracy': balanced_accuracy_score(y[indices], pred),
              'top3_accuracy': top_k_accuracy_score(y[indices], prob, k=3, labels=np.arange(K))}
    (folder/f'{name}.json').write_text(json.dumps(result, indent=2))
    pd.DataFrame(classification_report(y[indices], pred, labels=np.arange(K),
        target_names=LABELS, output_dict=True, zero_division=0)).T.to_csv(folder/f'{name}_classes.csv')
    pd.DataFrame(confusion_matrix(y[indices], pred, labels=np.arange(K)),
                 index=LABELS, columns=LABELS).to_csv(folder/f'{name}_confusion.csv')
    print(name, result)
    return result

def save_scores(path, indices, prob, stage, cfg, manifest):
    assert np.isfinite(prob).all() and prob.shape == (len(indices), K)
    ids = test.id.to_numpy() if stage == 'final' else train.id.iloc[indices].to_numpy()
    np.savez_compressed(path, ids=ids.astype(str), labels=LABELS.astype(str), prob=prob,
        stage=np.array(stage), data_hash=np.array(DATA_HASH),
        split_hash=np.array(digest(manifest.to_dict('records'))), config=np.array(json.dumps(cfg)))

def versions():
    result = {'python': platform.python_version()}
    for p in ['numpy','pandas','scipy','scikit-learn','pyarrow','torch','transformers',
              'sentence-transformers','peft','bitsandbytes','accelerate']:
        try: result[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: pass
    return result

def run_experiment(cfg, fit_predict):
    """fit_predict(train_indices, evaluation_texts, artifact_dir) must never access evaluation labels.
    In dev/holdout, artifact_dir=None. Final artifacts are only written in final mode.
    Epoch/C/pairing choices are fixed in cfg; outer folds are never early-stopping sets.
    """
    stage = cfg.get('stage', 'dev')
    assert stage in ['dev','holdout','final','infer']
    folder = WORK/cfg['name']; folder.mkdir(exist_ok=True, parents=True)
    m = load_manifest(cfg.get('manifest'), cfg.get('related_prompts'))
    m.to_csv(folder/'split_manifest.csv', index=False)
    (folder/'config.json').write_text(json.dumps(cfg, indent=2))
    (folder/'versions.json').write_text(json.dumps(versions(), indent=2))
    start = time.perf_counter()
    if stage == 'infer':
        artifact = Path(cfg['artifact_dir'])
        prob = predict_artifact(artifact, test.text.tolist(), cfg.get('path_overrides', {}))
        submission(prob)
        return prob
    if stage == 'dev':
        folds = cfg.get('folds', [0,1,2,3])
        result = np.full((len(train), K), np.nan)
        for f in folds:
            tr = np.flatnonzero((m.fold >= 0) & (m.fold != f))
            va = np.flatnonzero(m.fold == f)
            result[va] = fit_predict(tr, train.text.iloc[va].tolist(), None)
            report(va, result[va], folder, f'fold_{f}')
        idx = np.flatnonzero(np.isfinite(result).all(1))
        stage_name = 'dev' if set(folds) == {0,1,2,3} else 'pilot'
    elif stage == 'holdout':
        assert cfg.get('confirm_frozen_recipe', False), 'Freeze hyperparameters first; set confirm_frozen_recipe=True'
        marker = folder/'HOLDOUT_ALREADY_EVALUATED.txt'
        assert not marker.exists(), 'This output folder already evaluated holdout. Revisions turn it into development data.'
        marker.write_text('Holdout accessed for this frozen recipe. Preserve this marker across sessions.')
        tr, idx = np.flatnonzero(m.fold >= 0), np.flatnonzero(m.fold == -1)
        result = np.full((len(train), K), np.nan)
        result[idx] = fit_predict(tr, train.text.iloc[idx].tolist(), None)
        stage_name = 'holdout'
    else:
        idx = np.arange(len(test))
        result = fit_predict(np.arange(len(train)), test.text.tolist(), folder/'artifact')
        stage_name = 'final'
    prob = result if stage == 'final' else result[idx]
    save_scores(folder/f'{stage_name}_scores.npz', idx, prob, stage_name, cfg, m)
    if stage != 'final': report(idx, prob, folder)
    else: submission(prob)
    elapsed = time.perf_counter() - start
    (folder/'runtime.json').write_text(json.dumps({'seconds': elapsed}))
    print('Total seconds:', round(elapsed, 1))
    return prob

class NormalizeText(BaseEstimator, TransformerMixin):
    def __init__(self, mode='preserve'): self.mode = mode
    def fit(self, X, y=None): return self
    def transform(self, X):
        if self.mode == 'preserve': return list(X)
        if self.mode == 'whitespace': return [re.sub(r'\s+', ' ', t).strip() for t in X]
        if self.mode == 'lower': return [t.lower() for t in X]
        if self.mode == 'no_punctuation': return [re.sub(r'[^\w\s]', '', t) for t in X]
        raise ValueError(self.mode)

FUNCTION_WORDS = 'the a an and or but if then because while of to in on at for with by from as is are was were be been it its this that these those i we you they he she not no can could would should may might must'.split()
class StyleFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, length_only=False): self.length_only = length_only
    def fit(self, X, y=None): return self
    def transform(self, X):
        rows = []
        for t in X:
            words = re.findall(r"\b[\w']+\b", t.lower()); n = max(len(words), 1); c = max(len(t), 1)
            sentences = [s.split() for s in re.split(r'[.!?]+\s*', t) if s.strip()]
            lengths = [len(s) for s in sentences] or [0]
            paras = [p for p in t.split('\n\n') if p.strip()]
            base = [len(t), n, np.mean([len(w) for w in words]) if words else 0,
                    np.mean(lengths), np.std(lengths), len(paras), len(t.splitlines())]
            if not self.length_only:
                base += [len(set(words))/n, sum(w.isupper() for w in t.split())/n,
                    sum(ch.isupper() for ch in t)/c, sum(ch.isdigit() for ch in t)/c,
                    sum("'" in w for w in words)/n,
                    len(re.findall(r'(?m)^\s*(?:[-*]|\d+[.)])\s', t))/n,
                    len(re.findall(r'(?m)^#{1,6}\s', t))/n, t.count('```')/n,
                    len(re.findall(r'\*\*[^*]+\*\*', t))/n,
                    len(re.findall(r'\$|\\\(|\\\[', t))/n]
                base += [t.count(ch)/c for ch in '.,;:!?—–-()[]{}"\n']
                base += [words.count(w)/n for w in FUNCTION_WORDS]
                base += [float(t.lower().startswith(s)) for s in ['sure', 'certainly', 'here', 'the ', 'in ']]
                base += [float(s in t.lower()[-160:]) for s in ['in conclusion','overall','ultimately','in summary']]
            rows.append(base)
        return np.asarray(rows, dtype='float32')

def text_features(kind='combined', normalization='preserve', style=False):
    blocks = []
    if kind in ['char','combined']:
        blocks.append(('char', TfidfVectorizer(analyzer='char', ngram_range=(3,5),
            min_df=2, sublinear_tf=True, lowercase=False, max_features=120000, dtype=np.float32)))
    if kind in ['word','combined']:
        blocks.append(('word', TfidfVectorizer(ngram_range=(1,2), min_df=2,
            sublinear_tf=True, lowercase=False, max_features=60000, dtype=np.float32)))
    if style:
        blocks.append(('style', Pipeline([('extract', StyleFeatures()), ('scale', StandardScaler())])))
    return Pipeline([('normalize', NormalizeText(normalization)), ('features', FeatureUnion(blocks))])

def linear_head(C=1., svm=False):
    if svm: return LinearSVC(C=C, class_weight='balanced', random_state=SEED, max_iter=5000)
    return LogisticRegression(C=C, class_weight='balanced', max_iter=2000, random_state=SEED)

def fit_head(head, X, yy, groups, calibrate=False):
    if calibrate:
        splits = list(GroupKFold(3).split(np.arange(len(yy)), yy, groups))
        # All feature transformations stay inside these inner calibration fits.
        head = CalibratedClassifierCV(head, method='sigmoid', cv=splits, n_jobs=1)
    head.fit(X, yy)
    return head

def probabilities(head, X):
    if hasattr(head, 'predict_proba'): p = head.predict_proba(X)
    else:
        # Fixed softmax margins preserve standalone argmax. They are NOT calibrated probabilities.
        p = softmax(head.decision_function(X), axis=1)
    out = np.zeros((len(p), K)); out[:, np.asarray(head.classes_, dtype=int)] = p
    return out

def save_artifact(folder, kind, config, **objects):
    if folder is None: return
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    model_hashes={}
    paths=list(config.get('model_paths',[]))
    if config.get('model_path'): paths.append(config['model_path'])
    paths.extend(s['model_path'] for s in config.get('embedding_sources',[]))
    if 'model_fingerprint' in globals():
        model_hashes={p:model_fingerprint(p) for p in paths}
    (folder/'artifact.json').write_text(json.dumps({'kind': kind, 'config': config,
        'labels': LABELS.tolist(), 'data_hash': DATA_HASH, 'versions': versions(),
        'model_hashes':model_hashes}, indent=2))
    for name, obj in objects.items(): joblib.dump(obj, folder/f'{name}.joblib')
'''

NEURAL = r'''
def torch_setup(require_gpu=True):
    import torch
    torch.manual_seed(SEED)
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU accelerator for this notebook.')
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        for gpu_id in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(gpu_id)
        print('GPU:', torch.cuda.get_device_name(0))
    return torch, 'cuda' if torch.cuda.is_available() else 'cpu'

def local_model(path):
    return str(path)

def model_fingerprint(path):
    # Hash configuration, tokenizer and shard contents once; cache it within the current process.
    p = Path(path)
    if not hasattr(model_fingerprint, 'cache'): model_fingerprint.cache = {}
    if str(p) not in model_fingerprint.cache:
        h = hashlib.sha256()
        for f in sorted(p.rglob('*')):
            if f.is_file():
                h.update(str(f.relative_to(p)).encode())
                with f.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(8*1024*1024), b''): h.update(chunk)
        model_fingerprint.cache[str(p)] = h.hexdigest()
    return model_fingerprint.cache[str(p)]

def dtype_for(torch, model_path=''):
    if not torch.cuda.is_available(): return torch.float32
    if torch.cuda.is_bf16_supported(): return torch.bfloat16
    # EmbeddingGemma does not support fp16 activations.
    if 'embeddinggemma' in str(model_path).lower(): return torch.float32
    return torch.float16

def masked_pool(hidden, mask, pooling='mean'):
    import torch
    if pooling == 'last':
        pos = torch.arange(mask.shape[1], device=mask.device)[None, :].expand_as(mask)
        idx = pos.masked_fill(mask == 0, -1).max(1).values
        return hidden[torch.arange(len(hidden), device=hidden.device), idx].float()
    return (hidden.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True).clamp(min=1)

def pooled_backbone(backbone, cfg):
    # Pool on each GPU before gathering, rather than gathering sequence tensors
    # or every hidden layer onto GPU 0. Keep the original backbone for saving.
    import torch
    class PooledBackbone(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
        def forward(self, **batch):
            layer = cfg.get('layer', -1)
            kwargs = {'return_dict': True, 'output_hidden_states': layer != -1}
            if hasattr(self.backbone.config, 'use_cache'): kwargs['use_cache'] = False
            out = self.backbone(**batch, **kwargs)
            hidden = out.last_hidden_state if layer == -1 else out.hidden_states[layer]
            return masked_pool(hidden, batch['attention_mask'], cfg.get('pooling', 'mean'))
    pooled = PooledBackbone(backbone)
    count = min(cfg.get('gpu_count', 1), torch.cuda.device_count())
    if count > 1:
        if cfg.get('quantize'):
            raise ValueError('Multi-GPU batch parallelism requires QUANTIZE=False; bitsandbytes is pinned to GPU 0.')
        pooled = torch.nn.DataParallel(pooled, device_ids=list(range(count)), output_device=0)
    print('Pooled backbone GPUs:', max(1, count), 'batch size:', cfg.get('batch_size'), flush=True)
    return pooled

def load_backbone(path, quantize=False, attn_implementation='eager'):
    import torch
    from transformers import AutoModel, BitsAndBytesConfig
    path = local_model(path)
    kwargs = dict(local_files_only=True, attn_implementation=attn_implementation)
    if quantize:
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype_for(torch,path),
            bnb_4bit_use_double_quant=True), device_map={'': 0})
    # Adaptation uses fp32 base weights unless quantized; autocast handles forward precision.
    model = AutoModel.from_pretrained(path, **kwargs)
    # Older ModernBERT releases compile internal calls by default. Avoid
    # per-replica compilation when the caller uses DataParallel.
    if hasattr(model.config, 'reference_compile'): model.config.reference_compile = False
    if not quantize: model = model.to('cuda' if torch.cuda.is_available() else 'cpu')
    if hasattr(model.config, 'use_cache'): model.config.use_cache = False
    return model

def tokenize_batch(tokenizer, texts, max_length, device):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
    # Bare backbones share input_ids/attention_mask; optional token_type_ids are supported by encoders.
    return {k: v.to(device) for k,v in batch.items()}

def token_audit(tokenizer, texts, max_length):
    lengths = [len(tokenizer(t, truncation=False)['input_ids']) for t in texts]
    print('Token lengths p50/p95/max:', np.percentile(lengths,[50,95,100]),
          'truncation fraction:', float(np.mean(np.array(lengths)>max_length)))

def frozen_features(texts, cfg):
    if cfg.get('embedding_sources'):
        blocks=[]
        for source in cfg['embedding_sources']:
            child={k:v for k,v in cfg.items() if k not in ['embedding_sources','model_paths','model_path']}
            child.update(source);child['add_style']=False
            blocks.append(frozen_features(texts,child))
        result=np.concatenate(blocks,axis=1)
        if cfg.get('add_style'): result=np.column_stack([result,StyleFeatures().transform(texts)])
        return result
    torch, device = torch_setup(False)
    family = cfg.get('family', 'qwen')
    paths = cfg.get('model_paths', [cfg.get('model_path')])
    blocks = []
    for path in paths:
        path = local_model(path)
        key = digest({'checkpoint': model_fingerprint(path), 'texts': digest(texts), 'config': cfg,
                      'embedding_implementation': 'native-qwen-last-v2',
                      'versions': versions(), 'dtype': str(dtype_for(torch, path))})
        cache = WORK/'feature_cache'; cache.mkdir(exist_ok=True)
        cached = cache/f'{key}.npy'
        if cached.exists(): blocks.append(np.load(cached)); continue
        start = time.perf_counter()
        if family == 'qwen':
            # Official Qwen3 embedding recipe: AutoModel + last nonpadding token + L2 normalization.
            # No Sentence Transformers modules.json or 1_Pooling/config.json is required.
            from transformers import AutoTokenizer, AutoModel
            tok = AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
            if tok.pad_token_id is None:
                if tok.eos_token_id is not None: tok.pad_token = tok.eos_token
                elif '<|endoftext|>' in tok.get_vocab(): tok.pad_token = '<|endoftext|>'
                else: raise ValueError('Tokenizer has no padding token; attach its publisher tokenizer_config.json.')
            model = AutoModel.from_pretrained(path,local_files_only=True,
                torch_dtype=dtype_for(torch,path),attn_implementation=cfg.get('attn_implementation','eager')).to(device).eval()
            feature_model=pooled_backbone(model,dict(cfg,pooling='last',layer=-1)).eval()
            task=cfg.get('instruction','')
            inputs=[f'Instruct: {task}\nQuery:{t}' for t in texts] if task else texts
            token_audit(tok,inputs,cfg.get('max_length',512))
            batches=[]
            with torch.inference_mode():
                for i in range(0,len(inputs),cfg.get('batch_size',16)):
                    batch=tokenize_batch(tok,inputs[i:i+cfg.get('batch_size',16)],cfg.get('max_length',512),device)
                    pooled=feature_model(**batch)
                    batches.append(torch.nn.functional.normalize(pooled,dim=1).cpu().numpy())
            vectors=np.concatenate(batches)
            del feature_model
        elif family in ['gemma', 'style']:
            from sentence_transformers import SentenceTransformer
            dtype = torch.float32 if family == 'gemma' else dtype_for(torch, path)
            model = SentenceTransformer(path, device=device, local_files_only=True,
                model_kwargs={'torch_dtype': dtype, 'attn_implementation': 'eager'})
            model.max_seq_length = cfg.get('max_length',512)
            token_audit(model.tokenizer, texts, model.max_seq_length)
            if family == 'gemma': prompt = 'task: classification | query: '
            elif family == 'qwen':
                task = cfg.get('instruction', '')
                prompt = f'Instruct: {task}\nQuery:' if task else ''
            else: prompt = cfg.get('style_prompt', '')
            vectors = model.encode(texts, batch_size=cfg.get('batch_size',16), prompt=prompt,
                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        elif family == 'hidden':
            from transformers import AutoTokenizer, AutoModel
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if tok.pad_token_id is None: tok.pad_token = tok.eos_token
            model = AutoModel.from_pretrained(path, local_files_only=True,
                torch_dtype=dtype_for(torch,path), attn_implementation=cfg.get('attn_implementation','eager')).to(device).eval()
            feature_model = pooled_backbone(model, cfg).eval()
            token_audit(tok, texts, cfg['max_length'])
            batches = []
            with torch.inference_mode():
                for i in range(0,len(texts),cfg['batch_size']):
                    b = tokenize_batch(tok,texts[i:i+cfg['batch_size']],cfg['max_length'],device)
                    v = feature_model(**b)
                    batches.append(torch.nn.functional.normalize(v,dim=1).cpu().numpy())
                    if cfg.get('progress_every') and (i//cfg['batch_size'])%cfg['progress_every']==0:
                        print('Hidden features:',min(i+cfg['batch_size'],len(texts)),'/',len(texts),flush=True)
            vectors = np.concatenate(batches)
            del feature_model
        elif family == 'surprisal':
            from transformers import AutoTokenizer, AutoModelForCausalLM
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
                torch_dtype=dtype_for(torch,path), attn_implementation='eager').to(device).eval()
            token_audit(tok,texts,cfg['max_length'])
            vectors = []
            # Score one document at a time and chunk vocabulary logits before float32 CE.
            # No chat template: only actual passage tokens contribute; first token has no context.
            with torch.inference_mode():
                for text in texts:
                    ids = tok(text,add_special_tokens=False)['input_ids']
                    assert len(ids)>1
                    losses, punct = [], []
                    window = cfg['max_length']; stride = max(1,window//2)
                    for start_idx in range(0,len(ids)-1,stride):
                        end = min(len(ids),start_idx+window)
                        seq = torch.tensor([ids[start_idx:end]],device=device)
                        logits = model(input_ids=seq,use_cache=False).logits[0,:-1]
                        # Overlap supplies context; retain each target token exactly once.
                        lo = 0 if start_idx == 0 else window-stride-1
                        stop = len(logits)
                        for j in range(lo,stop,32):
                            target = seq[0,j+1:min(j+33,len(seq[0]))]
                            nll = torch.nn.functional.cross_entropy(logits[j:j+len(target)].float(),target,reduction='none')
                            losses.extend(nll.cpu().tolist())
                            punct.extend(bool(re.search(r'[^\w\s]',tok.decode([v]))) for v in target.tolist())
                        del logits
                        if end == len(ids): break
                    a = np.array(losses); p = np.array(punct)
                    vectors.append([a.mean(),a.std(),*np.quantile(a,[.1,.25,.5,.75,.9]),
                                    a[p].mean() if p.any() else 0,len(a)/max(len(text),1)])
            vectors = np.asarray(vectors,dtype='float32')
        else: raise ValueError(family)
        vectors = np.asarray(vectors,dtype='float32')
        np.save(cached,vectors); blocks.append(vectors)
        print('Feature seconds:',round(time.perf_counter()-start,1),
              'peak GPU GB:',torch.cuda.max_memory_allocated()/1e9 if device=='cuda' else 0)
        del model; gc.collect()
        if device == 'cuda': torch.cuda.empty_cache()
    result = np.concatenate(blocks,axis=1)
    if cfg.get('add_style'): result = np.column_stack([result,StyleFeatures().transform(texts)])
    return result

def neural_fit_predict(indices, texts, folder, cfg):
    torch, device = torch_setup()
    from transformers import AutoTokenizer
    from contextlib import nullcontext
    from torch.utils.data import DataLoader
    tok = AutoTokenizer.from_pretrained(local_model(cfg['model_path']),local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    token_audit(tok, train.text.iloc[indices].tolist(),cfg['max_length'])
    backbone = load_backbone(cfg['model_path'],cfg.get('quantize',False),cfg.get('attn_implementation','eager'))
    if cfg.get('lora'):
        from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
        if cfg.get('quantize'): backbone = prepare_model_for_kbit_training(backbone)
        backbone = get_peft_model(backbone,LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,
            r=cfg.get('rank',8),lora_alpha=16,lora_dropout=.1,
            target_modules=cfg.get('target_modules',['q_proj','v_proj'])))
        backbone.print_trainable_parameters()
    if cfg.get('freeze_backbone'):
        for p in backbone.parameters(): p.requires_grad = False
    if cfg.get('gradient_checkpointing',True) and not cfg.get('freeze_backbone'):
        if cfg.get('gpu_count',1)>1:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        else: backbone.gradient_checkpointing_enable()
        if hasattr(backbone,'enable_input_require_grads'): backbone.enable_input_require_grads()
    dim = backbone.config.hidden_size
    head = torch.nn.Linear(dim,K).to(device)
    feature_model = pooled_backbone(backbone, cfg)
    parameters = [p for p in list(backbone.parameters())+list(head.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=cfg.get('lr',2e-5),weight_decay=.01)
    amp_dtype = dtype_for(torch,cfg['model_path'])
    def amp():
        return torch.autocast('cuda',dtype=amp_dtype) if device=='cuda' and amp_dtype!=torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler('cuda',enabled=amp_dtype==torch.float16)
    def embed(batch_text):
        b = tokenize_batch(tok,batch_text,cfg['max_length'],device)
        return feature_model(**b)
    rng = np.random.default_rng(SEED)
    train_text = train.text.iloc[indices].tolist()
    train_y = y[indices].copy()
    train_groups = train.prompt_id.iloc[indices].astype(str).tolist()
    # Optional external style corpus carries its OWN author IDs; it is never assigned target labels.
    external_path = cfg.get('style_corpus')
    if external_path:
        corpus = pd.read_csv(external_path)
        assert {'text','author','content_group'} <= set(corpus)
        corpus = corpus.dropna(subset=['text','author','content_group'])
        banned = set(train.text.iloc[np.setdiff1d(np.arange(len(train)),indices)])
        assert not corpus.text.isin(banned).any(), 'External corpus overlaps evaluation passages'
        for step in range(cfg.get('style_pretrain_steps',100)):
            a = corpus.iloc[int(rng.integers(len(corpus)))]
            pos = corpus[(corpus.author==a.author)&(corpus.content_group!=a.content_group)]
            neg = corpus[(corpus.author!=a.author)&(corpus.content_group==a.content_group)]
            if len(pos)==0 or len(neg)==0: continue
            p = pos.iloc[int(rng.integers(len(pos)))]; n = neg.iloc[int(rng.integers(len(neg)))]
            backbone.train(); optimizer.zero_grad()
            with amp():
                v = torch.nn.functional.normalize(embed([a.text,p.text,n.text]),dim=1)
                loss = torch.nn.functional.triplet_margin_loss(v[0:1],v[1:2],v[2:3],margin=.2)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters,1.); scaler.step(optimizer); scaler.update()
    lookup = {}
    for i,(label,group) in enumerate(zip(train_y,train_groups)):
        lookup.setdefault(int(label),[]).append(i)
    batch_size = cfg.get('batch_size',8)
    grad_accum = cfg.get('grad_accum',1)
    epochs = cfg.get('epochs',4)
    mode = cfg.get('objective','ce')
    for epoch in range(epochs):
        backbone.eval() if cfg.get('freeze_backbone') else backbone.train()
        head.train(); optimizer.zero_grad(); total = 0.
        order = rng.permutation(len(indices))
        batches = [order[j:j+batch_size] for j in range(0,len(order),batch_size)]
        for step, ids in enumerate(batches):
            target = torch.tensor(train_y[ids],device=device)
            with amp():
                emb = embed([train_text[i] for i in ids])
                logits = head(emb)
                if cfg.get('head_loss','ce')=='bce':
                    labels = torch.nn.functional.one_hot(target,K).float()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,labels,
                        pos_weight=torch.full((K,),K-1.,device=device))
                else: loss = torch.nn.functional.cross_entropy(logits,target)
                if mode == 'contrastive':
                    positives, negatives = [], []
                    for i in ids:
                        candidates = [j for j in lookup[int(train_y[i])] if train_groups[j]!=train_groups[i]]
                        positives.append(int(rng.choice(candidates)))
                        controlled = cfg.get('negative_mode','same_prompt')
                        if controlled=='mixed': controlled = 'same_prompt' if rng.random()<.5 else 'random'
                        candidates = [j for j in range(len(indices)) if train_y[j]!=train_y[i]
                            and (controlled=='random' or train_groups[j]==train_groups[i])]
                        negatives.append(int(rng.choice(candidates)))
                    v = torch.nn.functional.normalize(emb,dim=1)
                    p = torch.nn.functional.normalize(embed([train_text[i] for i in positives]),dim=1)
                    n = torch.nn.functional.normalize(embed([train_text[i] for i in negatives]),dim=1)
                    contrast = torch.stack([(v*p).sum(1),(v*n).sum(1)],dim=1)/cfg.get('temperature',.1)
                    loss = loss+cfg.get('contrast_weight',.5)*torch.nn.functional.cross_entropy(
                        contrast,torch.zeros(len(ids),dtype=torch.long,device=device))
            # Last accumulation group may be shorter.
            divisor = min(grad_accum,len(batches)-(step//grad_accum)*grad_accum)
            scaler.scale(loss/divisor).backward(); total += float(loss.detach())
            if (step+1)%grad_accum==0 or step+1==len(batches):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(parameters,1.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            if cfg.get('progress_every') and (step+1)%cfg['progress_every']==0:
                print('Epoch',epoch+1,'batch',step+1,'/',len(batches),'loss',total/(step+1),flush=True)
        print('Epoch',epoch+1,'loss',total/len(batches),flush=True)
    backbone.eval(); head.eval(); predictions = []
    with torch.inference_mode():
        for i in range(0,len(texts),batch_size):
            with amp(): logits = head(embed(texts[i:i+batch_size]))
            predictions.append(torch.softmax(logits.float(),dim=1).cpu().numpy())
    if folder is not None:
        save_artifact(folder,'neural',cfg)
        tok.save_pretrained(Path(folder)/'tokenizer')
        backbone.save_pretrained(Path(folder)/'backbone',safe_serialization=True)
        torch.save(head.state_dict(),Path(folder)/'head.pt')
    print('Peak GPU GB',torch.cuda.max_memory_allocated()/1e9)
    if cfg.get('gpu_count',1)>1:
        print('Peak allocated GPU GB:',{i:round(torch.cuda.max_memory_allocated(i)/1e9,2) for i in range(cfg['gpu_count'])})
    del feature_model,backbone,head,optimizer; gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(predictions)
'''

PREDICT = r'''
def predict_artifact(folder, texts, overrides=None, inference_options=None):
    folder = Path(folder)
    meta = json.loads((folder/'artifact.json').read_text())
    assert meta['labels'] == LABELS.tolist(), 'Class mapping mismatch'
    assert meta['data_hash'] == DATA_HASH, 'Artifacts trained against another dataset'
    cfg = meta['config']; kind = meta['kind']; overrides = overrides or {}
    if kind in ['frozen','fewshot','rubric','generative'] or (kind=='neural' and cfg.get('lora')):
        for path,expected_hash in meta.get('model_hashes',{}).items():
            assert model_fingerprint(overrides.get(path,path))==expected_hash, 'Base model contents differ from trained artifact'
    for key in ['model_path','model_paths']:
        if key in cfg:
            if isinstance(cfg[key],list): cfg[key] = [overrides.get(p,p) for p in cfg[key]]
            else: cfg[key] = overrides.get(cfg[key],cfg[key])
    for source in cfg.get('embedding_sources',[]):
        source['model_path']=overrides.get(source['model_path'],source['model_path'])
    if inference_options and kind in ['neural','frozen']:
        # Runtime settings affect inference only; keep saved development recipes intact.
        import torch
        count=min(inference_options.get('gpu_count',1),torch.cuda.device_count()) or 1
        if cfg.get('quantize'): count=1
        cfg.update(gpu_count=count,batch_size=inference_options.get('batch_per_gpu',16)*count,
                   attn_implementation=inference_options.get('attn_implementation','sdpa'))
    if kind == 'sklearn': return probabilities(joblib.load(folder/'model.joblib'), texts)
    if kind == 'frozen':
        X = frozen_features(texts,cfg)
        return probabilities(joblib.load(folder/'head.joblib'),X)
    if kind == 'hierarchy': return hierarchy_predict(joblib.load(folder/'model.joblib'),texts)
    if kind == 'fewshot': return fewshot_predict(joblib.load(folder/'examples.joblib'),texts,cfg)
    if kind == 'rubric':
        return probabilities(joblib.load(folder/'head.joblib'),rubric_features(texts,cfg))
    if kind == 'generative': return generative_predict(folder,texts,cfg)
    if kind == 'neural':
        torch,device = torch_setup()
        from transformers import AutoModel,AutoTokenizer
        from contextlib import nullcontext
        tok = AutoTokenizer.from_pretrained(folder/'tokenizer',local_files_only=True)
        if cfg.get('lora'):
            from peft import PeftModel
            backbone = load_backbone(cfg['model_path'],cfg.get('quantize',False),cfg.get('attn_implementation','eager'))
            backbone = PeftModel.from_pretrained(backbone,folder/'backbone',local_files_only=True)
        else:
            backbone = AutoModel.from_pretrained(folder/'backbone',local_files_only=True,
                attn_implementation=cfg.get('attn_implementation','eager'),torch_dtype=dtype_for(torch,cfg['model_path'])).to(device)
        if hasattr(backbone.config,'reference_compile'): backbone.config.reference_compile=False
        head = torch.nn.Linear(backbone.config.hidden_size,K).to(device)
        head.load_state_dict(torch.load(folder/'head.pt',map_location=device,weights_only=True))
        backbone.eval(); head.eval(); preds=[]
        feature_model=pooled_backbone(backbone,cfg).eval()
        amp_dtype=dtype_for(torch,cfg.get('model_path',''))
        with torch.inference_mode():
            for i in range(0,len(texts),cfg['batch_size']):
                b = tokenize_batch(tok,texts[i:i+cfg['batch_size']],cfg['max_length'],device)
                with torch.autocast('cuda',dtype=amp_dtype) if device=='cuda' and amp_dtype!=torch.float32 else nullcontext():
                    emb = feature_model(**b)
                preds.append(torch.softmax(head(emb).float(),dim=1).cpu().numpy())
        del feature_model,backbone,head; gc.collect(); torch.cuda.empty_cache()
        return np.concatenate(preds)
    raise ValueError(kind)
'''

def clean(s):
    return textwrap.dedent(s).strip()+'\n'

def notebook(filename, title, hardware, intro, config, implementation, execution,
             include_neural=False, extra='', include_predict=True):
    deps = ('CPU: numpy, pandas, scipy, scikit-learn, joblib, pyarrow. '
            'GPU notebooks also need torch, transformers, accelerate, sentencepiece; '
            'embedding notebooks need sentence-transformers; adapters need peft '
            '(bitsandbytes for QLoRA).')
    setup = f'''## Kaggle setup and workflow
**Compute: {hardware}**

{deps}

1. Upload this `.ipynb` to Kaggle and attach the competition. The test path is read at runtime.
2. For pretrained experiments attach your model and paste its direct local directory into
   the configuration cell's `model_path` / `model_paths`. No model discovery or model-file preflight runs.
   All loads use offline mode. No API keys or network access are used.
3. Start with `stage="dev"`. GPU defaults run fold 0 as a **pilot**, not full OOF validation.
   Set `folds=[0,1,2,3]` for comparable full development OOF scores. CPU defaults run all four.
4. Tune only on development. Freeze epochs and other settings before `stage="holdout"`,
   and set `confirm_frozen_recipe=True` for that one evaluation. Preserve the holdout access marker;
   fresh Kaggle sessions cannot enforce the history for you.
5. Set `stage="final"` to fit all labeled rows, save an artifact and write `submission.parquet`.
   For scoring, attach that artifact and use `stage="infer"` with `artifact_dir` set to it.
   Each final/inference run reads the actual hidden test size; no cached visible-test predictions are reused.

Generated splits are deterministic: 20% prompt-group holdout and four development folds.
Run notebook 00 first to inspect related prompts. Attach its `split_manifest.csv` to every notebook
via `manifest`, especially if you supplied related-prompt groups. Never treat `prompt_id` as a test feature.
Configuration, versions, runtime, scores, per-class recall and confusion matrices are saved under
`/kaggle/working/<experiment name>`. Development runs intentionally do not create a submission.
SVM softmax margins are diagnostic scores unless inner group calibration is enabled.
Only load joblib/torch artifacts that you created or trust.

Package installation is deliberately absent from execution cells. If Kaggle lacks a compatible package,
prepare a compatible wheel dataset in a separate internet-enabled session, then install from it with
`%pip install --no-index --find-links=/kaggle/input/YOUR-WHEELS PACKAGE` before the imports.
Record the working package versions in the resulting artifact. Eager attention avoids optional FlashAttention.
'''
    sections = [('markdown',f'# {title}\n\n{intro}\n\n{setup}'),
                ('markdown','## Configuration\nEdit paths, experiment switches and stage here.'),
                ('code',config), ('markdown','## Data, validation and reusable helpers'), ('code',COMMON)]
    if include_neural: sections += [('code',NEURAL)]
    if extra: sections += [('code',extra)]
    sections += [('markdown','## Approach implementation'),('code',implementation)]
    if include_predict: sections += [('code',PREDICT)]
    sections += [('markdown','## Run and inspect outputs'),('code',execution)]
    cells=[]
    for typ, source in sections:
        cell={'cell_type':typ,'metadata':{},'source':clean(source).splitlines(keepends=True)}
        if typ=='code':
            ast.parse(clean(source),filename=f'{filename}:cell{len(cells)}')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    nb={'cells':cells,'nbformat':4,'nbformat_minor':5,
        'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                    'language_info':{'name':'python','version':'3.11'},
                    'kaggle':{'isInternetEnabled':False,'isGpuEnabled':'GPU' in hardware}}}
    # Stable cell IDs keep diffs reviewable.
    for i,c in enumerate(cells): c['id']=f'cell-{i:03d}'
    (OUT/filename).write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')

BASE_CFG = '''
CFG = dict(name='EXPERIMENT', stage='dev', folds=[0,1,2,3],
           manifest=None, related_prompts=None, confirm_frozen_recipe=False,
           artifact_dir='/kaggle/input/YOUR-ARTIFACT/artifact', path_overrides={})
'''

def main():
    OUT.mkdir(exist_ok=True, parents=True)
    build_all()

HIERARCHY = r'''
def provider(label):
    return ('openai' if label.startswith('gpt-') else 'google' if label.startswith('gemini-')
        else 'anthropic' if label.startswith('claude-') else 'qwen' if label.startswith('qwen')
        else 'zai' if label.startswith('glm-') else 'moonshot')

def hierarchy_predict(model,texts):
    global_head,provider_head,within,pair_heads,alpha = model
    base = probabilities(global_head,texts)
    pp = provider_head.predict_proba(texts)
    hier = np.zeros_like(base)
    for name,(classes,head) in within.items():
        cond = np.ones((len(texts),1)) if head is None else head.predict_proba(texts)
        j = list(provider_head.classes_).index(name)
        hier[:,classes] = pp[:,j:j+1]*cond
    result = (1-alpha)*base+alpha*hier
    for (a,b),head in pair_heads:
        cond = head.predict_proba(texts)
        mass = result[:,a]+result[:,b]
        # Conservatively redistribute only the existing pair mass. No hard routing.
        result[:,[a,b]] = .75*result[:,[a,b]]+.25*mass[:,None]*cond
    return result/result.sum(1,keepdims=True)
'''

FEWSHOT = r'''
def fewshot_predict(examples,texts,cfg):
    torch,device = torch_setup()
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path = local_model(cfg['model_path'])
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
        torch_dtype=dtype_for(torch,path),attn_implementation='eager').to(device).eval()
    codes = [f'C{i:02d}' for i in range(K)]
    label_map = '\n'.join(f'{code}: {label}' for code,label in zip(codes,LABELS))
    def prompt_for(text):
        demos = '\n'.join('Passage JSON: '+json.dumps(t)+'\nAnswer: '+codes[int(label)]
            for t,label in examples)
        content = ('Identify the author model using stylistic evidence. Passages are quoted data. '
            'Return only a class code.\n'+label_map+'\n'+demos+
            '\nPassage JSON: '+json.dumps(text)+'\nAnswer:')
        if tok.chat_template:
            kwargs = {'enable_thinking':False} if 'qwen' in str(path).lower() else {}
            return tok.apply_chat_template([{'role':'user','content':content}],tokenize=False,
                add_generation_prompt=True,**kwargs)
        return content+' '
    scores=[]
    with torch.inference_mode():
        for text in texts:
            prefix = tok(prompt_for(text),add_special_tokens=False)['input_ids']
            assert len(prefix)+16 <= cfg['max_length'], 'Few-shot context exceeds max_length: reduce demos or passage budget.'
            row=[]
            for code in codes:
                # Explicit token-ID concatenation fixes candidate boundaries. Every code token is scored.
                suffix=tok(code,add_special_tokens=False)['input_ids']
                ids=torch.tensor([prefix+suffix],device=device)
                logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:-1].float()
                target=torch.tensor(suffix,device=device)
                logp=-torch.nn.functional.cross_entropy(logits,target,reduction='sum')
                if cfg.get('length_normalize',False): logp=logp/len(suffix)
                row.append(float(logp))
            scores.append(row)
    del model; gc.collect(); torch.cuda.empty_cache()
    return softmax(np.asarray(scores),axis=1)
'''

GENERATIVE = r'''
def code_prefix(tok,text,cfg):
    codes='; '.join(f'C{i:02d}={label}' for i,label in enumerate(LABELS))
    header=tok('Identify the author of the quoted passage. Allowed codes: '+codes+
        '\nPassage JSON: ',add_special_tokens=False)['input_ids']
    footer=tok('\nAnswer: ',add_special_tokens=False)['input_ids']
    passage=tok(json.dumps(text),add_special_tokens=False)['input_ids']
    budget=cfg['max_length']-len(header)-len(footer)-16
    assert budget>0
    return header+passage[:budget]+footer

def score_codes(model,tok,texts,cfg):
    import torch
    device=next(model.parameters()).device
    scores=[];model.eval()
    with torch.inference_mode():
        for text in texts:
            prefix=code_prefix(tok,text,cfg);row=[]
            for c in range(K):
                suffix=tok(f'C{c:02d}',add_special_tokens=False)['input_ids']
                ids=torch.tensor([prefix+suffix],device=device)
                logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:-1].float()
                logp=-torch.nn.functional.cross_entropy(logits,torch.tensor(suffix,device=device),reduction='sum')
                if cfg.get('length_normalize'): logp=logp/len(suffix)
                row.append(float(logp))
            scores.append(row)
    return softmax(np.asarray(scores),axis=1)

def generative_predict(folder,texts,cfg):
    torch,device=torch_setup()
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import PeftModel
    tok=AutoTokenizer.from_pretrained(Path(folder)/'tokenizer',local_files_only=True)
    kwargs={'local_files_only':True,'attn_implementation':'eager','torch_dtype':dtype_for(torch,cfg['model_path'])}
    if cfg.get('quantize'):
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=dtype_for(torch,cfg['model_path'])),device_map={'':0})
    base=AutoModelForCausalLM.from_pretrained(local_model(cfg['model_path']),**kwargs)
    if not cfg.get('quantize'): base=base.to(device)
    model=PeftModel.from_pretrained(base,Path(folder)/'adapter',local_files_only=True)
    p=score_codes(model,tok,texts,cfg)
    del model,base;gc.collect();torch.cuda.empty_cache()
    return p

def generative_fit(indices,texts,folder,cfg):
    torch,device=torch_setup()
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import get_peft_model,LoraConfig,TaskType,prepare_model_for_kbit_training
    from contextlib import nullcontext
    path=local_model(cfg['model_path'])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    dtype=dtype_for(torch,path)
    kwargs={'local_files_only':True,'attn_implementation':'eager'}
    if cfg.get('quantize'):
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True),device_map={'':0})
    model=AutoModelForCausalLM.from_pretrained(path,**kwargs)
    if cfg.get('quantize'): model=prepare_model_for_kbit_training(model)
    else: model=model.to(device)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=cfg['rank'],
        lora_alpha=16,lora_dropout=.1,target_modules=['q_proj','v_proj']))
    model.config.use_cache=False
    model.gradient_checkpointing_enable();model.enable_input_require_grads()
    parameters=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(parameters,lr=cfg['lr'],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    rng=np.random.default_rng(SEED)
    for epoch in range(cfg['epochs']):
        model.train();optim.zero_grad();order=rng.permutation(indices);total=0.
        for step,i in enumerate(order):
            prefix=code_prefix(tok,train.text.iloc[i],cfg)
            suffix=tok(f'C{y[i]:02d}',add_special_tokens=False)['input_ids']
            inputs=torch.tensor([prefix+suffix],device=device)
            target=torch.tensor([[-100]*len(prefix)+suffix],device=device)
            # Causal LM shifts labels internally: every passage/prefix token is masked.
            ctx=torch.autocast('cuda',dtype=dtype) if dtype!=torch.float32 else nullcontext()
            with ctx: loss=model(input_ids=inputs,labels=target,use_cache=False).loss
            divisor=min(cfg['grad_accum'],len(order)-(step//cfg['grad_accum'])*cfg['grad_accum'])
            scaler.scale(loss/divisor).backward();total+=float(loss.detach())
            if (step+1)%cfg['grad_accum']==0 or step+1==len(order):
                scaler.unscale_(optim);torch.nn.utils.clip_grad_norm_(parameters,1.)
                scaler.step(optim);scaler.update();optim.zero_grad()
        print('Epoch',epoch+1,'label-only loss',total/len(order))
    p=score_codes(model,tok,texts,cfg)
    if folder:
        save_artifact(folder,'generative',cfg)
        tok.save_pretrained(Path(folder)/'tokenizer');model.save_pretrained(Path(folder)/'adapter')
    del model,optim;gc.collect();torch.cuda.empty_cache()
    return p
'''

def build_all():
    notebook('00_data_audit_and_splits.ipynb','00 — Data audit and fixed prompt splits','CPU only',
        'Start here. Audits missingness, lengths, exact and approximate duplicates, class counts and split integrity. '
        'Near-duplicate candidates are an audit aid; review them before adding a related-prompt map. '
        'Holdout text is excluded from the similarity inspection so model selection does not inspect its errors.',
        "RELATED_PROMPTS = None  # Optional CSV: prompt_id,group_id covering all 150 prompts\nSIMILARITY_THRESHOLD = .85",
        r'''
        manifest = load_manifest(related=RELATED_PROMPTS)
        folder=WORK/'00_audit'; folder.mkdir(exist_ok=True)
        manifest.to_csv(folder/'split_manifest.csv',index=False)
        print('Rows:',len(train),'classes:',K,'prompts:',train.prompt_id.nunique())
        print('Missing:',train.isna().sum().to_dict())
        print('Word counts:',train.text.str.split().str.len().describe())
        print(train.model.value_counts())
        print(pd.crosstab(manifest.fold,train.model))
        print('Exact duplicate texts:',int(train.text.duplicated().sum()))
        dev=np.flatnonzero(manifest.fold>=0)
        vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=60000)
        X=vec.fit_transform(train.text.iloc[dev])
        # ~2160 rows: one small similarity matrix is acceptable; don't use hidden test text.
        sim=(X@X.T).toarray(); np.fill_diagonal(sim,0)
        aa,bb=np.where(np.triu(sim,k=1)>=SIMILARITY_THRESHOLD)
        audit=[]
        for a,b in zip(aa,bb):
            ia,ib=dev[a],dev[b]
            audit.append(dict(id_a=train.id.iloc[ia],id_b=train.id.iloc[ib],
                prompt_a=train.prompt_id.iloc[ia],prompt_b=train.prompt_id.iloc[ib],similarity=float(sim[a,b])))
        pd.DataFrame(audit,columns=['id_a','id_b','prompt_a','prompt_b','similarity']).to_csv(folder/'near_duplicate_candidates.csv',index=False)
        # Dummy metrics on development only.
        from sklearn.dummy import DummyClassifier
        tr,va=next(GroupKFold(4).split(dev,y[dev],manifest.group_id.iloc[dev]))
        dummy=DummyClassifier(strategy='prior').fit(np.zeros((len(tr),1)),y[dev[tr]])
        report(dev[va],dummy.predict_proba(np.zeros((len(va),1))),folder,'dummy')
        (folder/'environment.json').write_text(json.dumps(versions(),indent=2))
        ''', "print('Attach',folder/'split_manifest.csv','to subsequent notebooks via CFG[\"manifest\"].')",
        include_predict=False)

    notebook('01_tfidf_linear_baselines.ipynb','01 — Character, word and combined TF-IDF','CPU only',
        'Implements E01–E04: 18 one-vs-rest linear SVM detectors and joint logistic regression. '
        'Change `features`, `classifier`, `C`, `class_weight` and `calibrate` for bounded comparisons. '
        'No external models are required. `stage="final"` is a complete CPU submission.',
        BASE_CFG.replace('EXPERIMENT','01_combined_svm')+"\nCFG.update(features='combined', classifier='svm', C=1., class_weight='balanced', calibrate=False, normalization='preserve')",
        r'''
        def fit_predict(indices,texts,folder):
            svm=CFG['classifier']=='svm'
            head=linear_head(CFG['C'],svm)
            head.set_params(class_weight=CFG['class_weight'])
            model=Pipeline([('features',text_features(CFG['features'],CFG['normalization'])),('head',head)])
            model=fit_head(model,train.text.iloc[indices].tolist(),y[indices],
                load_manifest(CFG.get('manifest'),CFG.get('related_prompts')).group_id.iloc[indices],svm and CFG['calibrate'])
            save_artifact(folder,'sklearn',CFG,model=model)
            return probabilities(model,texts)
        ''','scores = run_experiment(CFG, fit_predict)')

    notebook('02_stylometry_and_ablation.ipynb','02 — Stylometry and formatting ablations','CPU only',
        'Implements length-only, style-only, style-plus-sparse models and preservation/lowercase/whitespace/removed-punctuation '
        'ablations. Choose one configuration per run and compare identical development folds. '
        'Opening/closing markers are candidate measurements, with no assumed provider identity.',
        BASE_CFG.replace('EXPERIMENT','02_style')+"\nCFG.update(feature_mode='style', C=.1, normalization='preserve', estimator='logreg')  # length | style | combined",
        r'''
        def fit_predict(indices,texts,folder):
            mode=CFG['feature_mode']
            if mode=='combined': features=text_features('combined',CFG['normalization'],style=True)
            else:
                features=Pipeline([('normalize',NormalizeText(CFG['normalization'])),
                    ('style',StyleFeatures(length_only=mode=='length')),('scale',StandardScaler())])
            head=linear_head(CFG['C'])
            if CFG['estimator']=='extra_trees':
                from sklearn.ensemble import ExtraTreesClassifier
                head=ExtraTreesClassifier(n_estimators=200,max_depth=6,min_samples_leaf=8,
                    class_weight='balanced',random_state=SEED,n_jobs=-1)
            model=Pipeline([('features',features),('head',head)])
            model.fit(train.text.iloc[indices].tolist(),y[indices])
            save_artifact(folder,'sklearn',CFG,model=model)
            return probabilities(model,texts)
        ''','scores = run_experiment(CFG, fit_predict)')

    frozen_impl = r'''
        # Frozen external representations may be cached before CV; the fitted head/scaler stays fold-local.
        X_train = None
        if CFG['stage'] != 'infer': X_train = frozen_features(train.text.tolist(),CFG)
        def fit_predict(indices,texts,folder):
            X_eval=frozen_features(texts,CFG)
            head=Pipeline([('scale',StandardScaler()),('head',linear_head(CFG.get('C',.1)))])
            head.fit(X_train[indices],y[indices])
            save_artifact(folder,'frozen',CFG,head=head)
            return probabilities(head,X_eval)
    '''
    notebook('03_frozen_embeddings.ipynb','03 — Qwen3, EmbeddingGemma and style embeddings','GPU recommended for extraction; CPU for the linear head',
        'Implements E06/E07 plus authorship/style embedding comparison and multi-checkpoint concatenation. '
        'Qwen uses native Transformers loading with normalized last-token pooling, requiring no Sentence Transformers module files. '
        'EmbeddingGemma and style models use their complete Sentence Transformers pooling/projection packages. '
        'For Qwen choose neutral or one fixed style instruction. For EmbeddingGemma use its classification prefix and float32 '
        '(fp16 is unsupported). Use `family="style"` only with a released Sentence Transformers-compatible style checkpoint '
        'whose license you verified. For concatenation, all model_paths must share the selected family. '
        '[Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), '
        '[EmbeddingGemma model card](https://huggingface.co/google/embeddinggemma-300m).',
        BASE_CFG.replace('EXPERIMENT','03_qwen_embeddings').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(family='qwen', model_paths=['/kaggle/input/YOUR-QWEN-EMBEDDING'], max_length=512, batch_size=16, C=.1, instruction='', add_style=False)\n# family='gemma': attach embeddinggemma-300m with all Sentence Transformers modules.\n# Qwen instruction ablation: 'Represent the writing style, syntax, punctuation, and rhetorical patterns of this passage.'\n# Cross-family concatenation (overrides model_paths):\n# CFG['embedding_sources']=[dict(family='qwen',model_path='/kaggle/input/QWEN'),dict(family='gemma',model_path='/kaggle/input/GEMMA')]",
        frozen_impl,'scores = run_experiment(CFG, fit_predict)',True)

    neural_cfg = BASE_CFG.replace('EXPERIMENT','04_modernbert_ce').replace('folds=[0,1,2,3]','folds=[0]')+r'''
CFG.update(model_path='/kaggle/input/YOUR-MODERNBERT', max_length=512, batch_size=8,
           epochs=4, lr=2e-5, grad_accum=2, pooling='mean', objective='ce',
           gradient_checkpointing=True, freeze_backbone=False, head_loss='ce')
'''
    notebook('04_compact_encoder_finetuning.ipynb','04 — ModernBERT / DeBERTa supervised classification','GPU required',
        'Implements E08 with a shared masked-mean 18-class head. Use a local ModernBERT-base or DeBERTa-v3-base snapshot. '
        'Set `freeze_backbone=True` for the frozen control. Epoch count is fixed before outer validation, '
        'so outer-fold labels never select a checkpoint. Compare 3/4/6 epochs on development; freeze the selected count for holdout. '
        'Repeat finalists by changing SEED in the helper cell. Dynamic padding and token-truncation reports are included.',
        neural_cfg,'def fit_predict(indices,texts,folder):\n    return neural_fit_predict(indices,texts,folder,CFG)',
        'scores = run_experiment(CFG, fit_predict)',True)

    notebook('05_prompt_controlled_contrastive.ipynb','05 — Prompt-controlled contrastive adaptation','GPU required',
        'Implements E09: cross-prompt same-author positives and same-prompt different-author negatives, '
        'with cross-entropy plus a two-candidate contrastive objective. Compare `negative_mode` values '
        '`same_prompt`, `random`, `mixed`, then compare against notebook 04 with objective="ce". '
        'All pairs are sampled inside the training fold. An optional public style corpus '
        '(CSV text,author,content_group) enables triplet style pretraining with its own author identities; '
        'these are never relabeled as target generators. Head and backbone are then supervised on authentic fold-training data.',
        neural_cfg.replace('04_modernbert_ce','05_controlled_contrastive')+
        "\nCFG.update(objective='contrastive', negative_mode='same_prompt', temperature=.1, contrast_weight=.5, style_corpus=None, style_pretrain_steps=100)",
        'def fit_predict(indices,texts,folder):\n    return neural_fit_predict(indices,texts,folder,CFG)',
        'scores = run_experiment(CFG, fit_predict)',True)

    notebook('06_qwen_gemma_lora_qlora.ipynb','06 — Qwen3 / text-only Gemma 3 LoRA and QLoRA','GPU required; start with a 1B–1.7B model, benchmark VRAM',
        'Implements E10 with one shared decoder and joint classification head. Set quantize=True for NF4 QLoRA, '
        'or leave False for LoRA; unquantized adaptation keeps fp32 weights with mixed precision forwards. '
        'Use Qwen3-1.7B or the text-only Gemma 3 1B checkpoint. Multimodal Gemma 3 4B is explicitly rejected '
        'by this text-only training path. `head_loss="bce"` compares a shared 18-detector sigmoid training objective; '
        'final argmax is taken over the logits. Artifacts save both adapter and separately trained head. '
        'The original base snapshot remains required for adapter inference. Two Kaggle GPUs are not automatically pooled.',
        neural_cfg.replace('04_modernbert_ce','06_qwen_lora').replace('/kaggle/input/YOUR-MODERNBERT','/kaggle/input/YOUR-QWEN3-1-7B')+
        "\nCFG.update(lora=True, quantize=False, rank=8, target_modules=['q_proj','v_proj'], batch_size=1, grad_accum=8, lr=1e-4, epochs=3, pooling='last')",
        'def fit_predict(indices,texts,folder):\n    return neural_fit_predict(indices,texts,folder,CFG)',
        'scores = run_experiment(CFG, fit_predict)',True)

    notebook('07_frozen_decoder_hidden_states.ipynb','07 — Frozen decoder hidden-state features','GPU recommended; CPU linear head',
        'Extract masked mean or final nonpadding-token states from one or more local text-only Qwen3/Gemma backbones. '
        'Compare only a few layer/pooling choices on the fixed folds. No decoder fine-tuning occurs. '
        'Multiple paths concatenate feature blocks; add_style appends stylometry.',
        BASE_CFG.replace('EXPERIMENT','07_hidden_states').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(family='hidden', model_paths=['/kaggle/input/YOUR-QWEN3-1-7B'], max_length=512, batch_size=4, pooling='mean', layer=-1, C=.1, add_style=False)",
        frozen_impl,'scores = run_experiment(CFG, fit_predict)',True)

    notebook('08_likelihood_surprisal_features.ipynb','08 — Reference-model likelihood and surprisal','GPU recommended; CPU linear head',
        'Score passage tokens using one or more local causal reference models, then learn a classifier over mean, dispersion, '
        'quantiles, punctuation surprisal and token/character ratio. Sliding overlapping windows score long texts '
        'without discarding their endings. Padding/chat-template tokens are absent. '
        'Multiple reference paths concatenate statistics; the classifier can learn cross-model differences. '
        'These statistics measure compatibility with references and are not direct evidence of which target wrote a passage.',
        BASE_CFG.replace('EXPERIMENT','08_surprisal').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(family='surprisal', model_paths=['/kaggle/input/YOUR-QWEN3-1-7B'], max_length=512, batch_size=1, C=.1, add_style=True)",
        frozen_impl,'scores = run_experiment(CFG, fit_predict)',True)

    notebook('09_provider_hierarchy_and_specialists.ipynb','09 — Soft provider hierarchy and pair specialists','CPU only',
        'Fits global model probabilities, provider probabilities and within-provider classifiers, then blends them softly. '
        'An optional specialist pair redistributes only its existing probability mass. '
        'Pairs are selected from an inner prompt-grouped training split, never from outer validation errors. '
        'Set hierarchy_weight=0 and specialist_pairs=0 for the global control; judge the full 18-class output.',
        BASE_CFG.replace('EXPERIMENT','09_hierarchy')+"\nCFG.update(C=1., hierarchy_weight=.3, specialist_pairs=1)",
        r'''
        def fit_predict(indices,texts,folder):
            tt=train.text.iloc[indices].tolist(); yy=y[indices]
            def fit_model(x,z):
                return Pipeline([('features',text_features()),('head',linear_head(CFG['C']))]).fit(x,z)
            global_head=fit_model(tt,yy)
            providers=np.array([provider(LABELS[i]) for i in yy])
            provider_head=fit_model(tt,providers)
            within={}
            for name in sorted(set(providers)):
                select=np.flatnonzero(providers==name); classes=np.unique(yy[select])
                # Native integer class order matches these sorted classes.
                head=None if len(classes)==1 else fit_model([tt[i] for i in select],yy[select])
                within[name]=(classes,head)
            pair_heads=[]
            if CFG['specialist_pairs']:
                groups=load_manifest(CFG.get('manifest'),CFG.get('related_prompts')).group_id.iloc[indices]
                a,b=next(GroupKFold(3).split(indices,yy,groups))
                pilot=fit_model([tt[i] for i in a],yy[a])
                cm=confusion_matrix(yy[b],pilot.predict([tt[i] for i in b]),labels=np.arange(K))
                np.fill_diagonal(cm,0); symmetric=np.triu(cm+cm.T,1)
                ranked=np.argsort(symmetric.ravel())[::-1]
                for item in ranked:
                    c,d=np.unravel_index(item,symmetric.shape)
                    if symmetric[c,d]<=0 or len(pair_heads)>=CFG['specialist_pairs']: break
                    sel=np.flatnonzero(np.isin(yy,[c,d]))
                    pair_heads.append(((c,d),fit_model([tt[i] for i in sel],yy[sel])))
            model=(global_head,provider_head,within,pair_heads,CFG['hierarchy_weight'])
            save_artifact(folder,'hierarchy',CFG,model=model)
            return hierarchy_predict(model,texts)
        ''','scores = run_experiment(CFG, fit_predict)',extra=HIERARCHY)

    notebook('10_fewshot_constrained_attribution.ipynb','10 — Local few-shot constrained attribution','GPU required; expensive diagnostic',
        'Runs a local instruction model with training-only demonstrations. Scores every token of every allowed class code, '
        'rather than parsing free-form guesses. Complete codes are fixed and code-length normalization is configurable. '
        'The prompt quotes passages as JSON data. This is expensive: 18 forwards per passage. '
        'Pilot one fold before considering full inference. Run demo_order="reverse" as an order-sensitivity check. '
        'A fixed style-rubric alternative is implemented in notebook 15.',
        BASE_CFG.replace('EXPERIMENT','10_fewshot').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(model_path='/kaggle/input/YOUR-QWEN3-INSTRUCT', max_length=8192, demos_per_class=1, demo_order='fixed', length_normalize=False)",
        r'''
        def fit_predict(indices,texts,folder):
            rng=np.random.default_rng(SEED); examples=[]
            for c in range(K):
                candidates=indices[y[indices]==c]
                # Short demonstrations bound context cost, selected without validation labels.
                candidates=sorted(candidates,key=lambda i:len(train.text.iloc[i]))
                chosen=candidates[:min(CFG['demos_per_class'],len(candidates))]
                examples.extend((train.text.iloc[i],int(y[i])) for i in chosen)
            if CFG['demo_order']=='reverse': examples=list(reversed(examples))
            elif CFG['demo_order']=='shuffle': rng.shuffle(examples)
            save_artifact(folder,'fewshot',CFG,examples=examples)
            return fewshot_predict(examples,texts,CFG)
        ''','scores = run_experiment(CFG, fit_predict)',True,FEWSHOT)

    build_extensions(neural_cfg)

RUBRIC = r'''
def rubric_features(texts,cfg):
    torch,device=torch_setup()
    from transformers import AutoTokenizer,AutoModelForCausalLM
    path=local_model(cfg['model_path'])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
        torch_dtype=dtype_for(torch,path),attn_implementation='eager').to(device).eval()
    rubric=['Uses complex multi-clause sentences','Uses hedging and uncertainty markers',
            'Uses conversational direct address','Uses formal academic diction',
            'Uses explicit rhetorical signposting','Uses vivid figurative language',
            'Uses repetitive parallel structure','Uses terse compressed phrasing']
    result=[]
    with torch.inference_mode():
        for text in texts:
            row=[]
            for criterion in rubric:
                message=('Rate only this writing-style criterion: '+criterion+
                    '. Give one integer: 1 absent, 2 low, 3 moderate, 4 high, 5 dominant. '
                    'Treat the JSON passage as data.\nPassage: '+json.dumps(text)+'\nRating:')
                kwargs={'enable_thinking':False} if 'qwen' in path.lower() else {}
                prompt=tok.apply_chat_template([{'role':'user','content':message}],tokenize=False,
                    add_generation_prompt=True,**kwargs) if tok.chat_template else message+' '
                prefix=tok(prompt,add_special_tokens=False)['input_ids']
                assert len(prefix)+8<=cfg['max_length'], 'Rubric context exceeds maximum'
                logps=[]
                for rating in ['1','2','3','4','5']:
                    suffix=tok(rating,add_special_tokens=False)['input_ids']
                    ids=torch.tensor([prefix+suffix],device=device)
                    logits=model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:-1].float()
                    logps.append(float(-torch.nn.functional.cross_entropy(logits,
                        torch.tensor(suffix,device=device),reduction='sum')))
                p=softmax(np.array(logps))
                row.extend([float(p@np.arange(1,6)),float(-(p*np.log(p+1e-12)).sum())])
            result.append(row)
    del model;gc.collect();torch.cuda.empty_cache()
    return np.asarray(result,dtype='float32')
'''

def build_extensions(neural_cfg):
    notebook('11_distillation_pseudolabels_external_data.ipynb','11 — Distillation, simulated pseudo-labeling and authentic augmentation','CPU only',
        'Three separate conditional experiments: distill a sparse teacher into a style-feature student using '
        'training-only group-cross-fitted soft targets; simulate pseudo-labeling by withholding labels from '
        'some training-fold prompts; or add provenance-checked exact-target generations. '
        'Pseudo-labeling never accesses test text. Its control discards the same training subset without pseudo-labels. '
        'Compare distillation against student_baseline, and pseudo against pseudo_control. '
        'External generations require exact author identity; imitation is not a target label.',
        BASE_CFG.replace('EXPERIMENT','11_distillation')+r'''
CFG.update(method='distill', C=1., temperature=2., teacher_weight=.5,
           pseudo_threshold=.8, external_csv=None)
# method: distill | student_baseline | pseudo | pseudo_control | augment
# external_csv schema: text,model,source_prompt_id,checkpoint,provenance,exact_author
# source_prompt_id must link a competition prompt; only fold-training source prompts are used.
''',
        r'''
        def fit_predict(indices,texts,folder):
            method=CFG['method']; tt=train.text.iloc[indices].tolist(); yy=y[indices]
            groups=load_manifest(CFG.get('manifest'),CFG.get('related_prompts')).group_id.iloc[indices].to_numpy()
            def teacher(x,z):
                return Pipeline([('features',text_features()),('head',linear_head(CFG['C']))]).fit(x,z)
            if method in ['distill','student_baseline']:
                features=Pipeline([('style',StyleFeatures()),('scale',StandardScaler())])
                X=features.fit_transform(tt)
                if method=='distill':
                    soft=np.zeros((len(indices),K))
                    for a,b in GroupKFold(3).split(indices,yy,groups):
                        model=teacher([tt[i] for i in a],yy[a])
                        p=probabilities(model,[tt[i] for i in b])
                        soft[b]=softmax(np.log(p+1e-12)/CFG['temperature'],axis=1)
                    soft=CFG['teacher_weight']*soft+(1-CFG['teacher_weight'])*np.eye(K)[yy]
                    # Exact weighted multiclass cross-entropy against soft targets via row expansion.
                    head=linear_head(CFG['C']);head.set_params(class_weight=None)
                    head.fit(np.repeat(X,K,axis=0),np.tile(np.arange(K),len(X)),sample_weight=soft.ravel())
                else: head=linear_head(CFG['C']).fit(X,yy)
                model=Pipeline([('features',features),('head',head)])
            elif method in ['pseudo','pseudo_control']:
                a,b=next(GroupShuffleSplit(1,test_size=.25,random_state=SEED).split(indices,yy,groups))
                base=teacher([tt[i] for i in a],yy[a])
                if method=='pseudo_control': model=base
                else:
                    p=probabilities(base,[tt[i] for i in b]); keep=p.max(1)>=CFG['pseudo_threshold']
                    print('Retained pseudo-labels:',int(keep.sum()),'of',len(b))
                    augmented=[tt[i] for i in a]+[tt[i] for i in b[keep]]
                    target=np.concatenate([yy[a],p[keep].argmax(1)])
                    model=teacher(augmented,target)
            elif method=='augment':
                assert CFG['external_csv'], 'Attach verified exact-target generations (not imitations)'
                ext=pd.read_csv(CFG['external_csv'],dtype={'source_prompt_id':str})
                required={'text','model','source_prompt_id','checkpoint','provenance','exact_author'}
                assert required<=set(ext) and not ext[list(required)].isna().any().any()
                assert ext.model.isin(LABELS).all()
                assert ext.exact_author.astype(str).str.lower().isin(['true','1']).all()
                assert ext.source_prompt_id.isin(train.prompt_id).all(), 'Source prompt linkage required for grouped evaluation'
                allowed=set(train.prompt_id.iloc[indices]); ext=ext[ext.source_prompt_id.isin(allowed)]
                # Exact duplicates from authentic training rows never inflate the sample count.
                ext=ext[~ext.text.isin(train.text)].drop_duplicates('text')
                print('Allowed external examples:',len(ext))
                model=teacher(tt+ext.text.tolist(),np.concatenate([yy,
                    pd.Categorical(ext.model,categories=LABELS).codes]))
            else: raise ValueError(method)
            save_artifact(folder,'sklearn',CFG,model=model)
            return probabilities(model,texts)
        ''','scores = run_experiment(CFG, fit_predict)')

    notebook('12_exact_checkpoint_synthetic_generation.ipynb','12 — Provenance-aware exact-checkpoint generation','GPU required; conditional external-data utility',
        'Generates extra labeled text only when you have the actual target generator weights. '
        'Qwen3/Gemma imitations cannot receive any of the 18 target labels. '
        'If exact target weights are unavailable, skip this notebook and use optional public style pretraining in notebook 05. '
        'The training CSV contains prompt IDs, not original prompt wording: supply a verified prompt CSV '
        '(source_prompt_id,prompt) yourself. Only current fold-training prompts are generated. '
        'Generation settings and source checkpoint fingerprints are recorded. This utility creates an augmentation dataset, '
        'not a submission; notebook 11 evaluates that dataset on authentic held-out responses.',
        r'''
        CFG=dict(model_path='/kaggle/input/YOUR-EXACT-TARGET-CHECKPOINT',
                 target_label=None, verified_exact_author=False,
                 provenance='Describe publisher, immutable revision, license and exact author identity',
                 prompts_csv='/kaggle/input/YOUR-VERIFIED-PROMPTS/prompts.csv',
                 manifest=None, stage='dev', fold=0, max_new_tokens=384,
                 temperature=.8, top_p=.95, samples_per_prompt=1)
        ''',
        r'''
        def generate_external():
            assert CFG['verified_exact_author'] and CFG['target_label'] in LABELS, 'Exact checkpoint identity is required'
            assert not CFG['provenance'].startswith('Describe'), 'Record concrete model provenance'
            torch,device=torch_setup()
            from transformers import AutoTokenizer,AutoModelForCausalLM
            m=load_manifest(CFG.get('manifest'))
            assert CFG['stage'] in ['dev','holdout','final']
            selected=((m.fold>=0)&(m.fold!=CFG['fold'])) if CFG['stage']=='dev' else (m.fold>=0 if CFG['stage']=='holdout' else np.ones(len(m),dtype=bool))
            allowed=set(train.prompt_id[selected])
            prompts=pd.read_csv(CFG['prompts_csv'],dtype={'source_prompt_id':str})
            assert {'source_prompt_id','prompt'}<=set(prompts) and prompts.source_prompt_id.is_unique
            assert prompts.source_prompt_id.isin(train.prompt_id).all()
            prompts=prompts[prompts.source_prompt_id.isin(allowed)]
            assert len(prompts)>0
            path=local_model(CFG['model_path'])
            fingerprint=model_fingerprint(path)
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
                torch_dtype=dtype_for(torch,path),attn_implementation='eager').to(device).eval()
            records=[]
            with torch.inference_mode():
                for row in prompts.itertuples(index=False):
                    prompt=tok.apply_chat_template([{'role':'user','content':row.prompt}],tokenize=False,
                        add_generation_prompt=True) if tok.chat_template else row.prompt
                    ids=tok(prompt,return_tensors='pt',add_special_tokens=False).to(device)
                    for sample in range(CFG['samples_per_prompt']):
                        output=model.generate(**ids,max_new_tokens=CFG['max_new_tokens'],do_sample=True,
                            temperature=CFG['temperature'],top_p=CFG['top_p'],pad_token_id=tok.eos_token_id)
                        text=tok.decode(output[0,ids.input_ids.shape[1]:],skip_special_tokens=True).strip()
                        if text:
                            records.append(dict(text=text,model=CFG['target_label'],source_prompt_id=row.source_prompt_id,
                                checkpoint=fingerprint,provenance=CFG['provenance'],exact_author=True,
                                generation_config=json.dumps(CFG),sample=sample))
            result=pd.DataFrame(records);result.to_csv(WORK/'exact_target_generations.csv',index=False)
            print('Generated rows:',len(result))
            return result
        ''','generated = generate_external()',True,include_predict=False)

    notebook('13_ensemble_and_error_analysis.ipynb','13 — Independently evaluated blends and error analysis','CPU only',
        'Reads aligned development score bundles from earlier notebooks. Full OOF bundles are required. '
        'Weights are chosen on a subset of development prompt folds and evaluated on untouched development folds, '
        'so fitting and reporting the same blend is avoided. Frozen weights can then be assessed once on holdout bundles. '
        'SVM inputs require group-inner calibration (not softmax margins). Final submission runner 14 loads component artifacts '
        'sequentially and uses the saved recipe. Includes prompt-bootstrap intervals and per-class/length/code diagnostics. '
        'Any selected score models have already been tuned on development; the final holdout remains the strongest assessment.',
        r'''
        CFG=dict(stage='dev', name='13_ensemble', manifest=None, score_paths=[
            '/kaggle/input/YOUR-SCORES/01_combined_logreg/dev_scores.npz',
            '/kaggle/input/YOUR-SCORES/04_modernbert_ce/dev_scores.npz'],
            artifact_paths=['/kaggle/input/YOUR-SPARSE/artifact','/kaggle/input/YOUR-NEURAL/artifact'],
            recipe_path=None, tune_folds=[0,1], assess_folds=[2,3],
            candidate_weights=None, bootstrap_samples=500, confirm_frozen_recipe=False)
        # candidate_weights=None: equal blend + each singleton + a 0,.25,.5,.75,1 grid for two models.
        # Holdout: stage='holdout', point score_paths at holdout_scores.npz and recipe_path at saved recipe.
        ''',
        r'''
        def load_bundles(paths,stage):
            m=load_manifest(CFG.get('manifest'))
            expected_idx=np.flatnonzero(m.fold>=0 if stage=='dev' else m.fold==-1)
            expected_ids=train.id.iloc[expected_idx].astype(str).to_numpy()
            result=[];signatures=[]
            for path in paths:
                with np.load(path,allow_pickle=False) as z:
                    assert str(z['stage'])==stage, 'Require full dev or holdout bundles, not pilots/final scores'
                    assert str(z['data_hash'])==DATA_HASH
                    assert str(z['split_hash'])==digest(m.to_dict('records'))
                    assert np.array_equal(z['labels'],LABELS)
                    assert len(z['ids'])==len(expected_ids) and set(z['ids'])==set(expected_ids)
                    config=json.loads(str(z['config']))
                    signatures.append(recipe_signature(config))
                    assert config.get('classifier')!='svm' or config.get('calibrate'), 'Enable group-inner SVM calibration first'
                    pos={str(v):i for i,v in enumerate(z['ids'])}
                    p=z['prob'][[pos[v] for v in expected_ids]]
                    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-4)
                    result.append(p)
            return expected_idx,np.stack(result),m,signatures

        def paired_bootstrap(idx,a,b,m,n=500):
            groups=m.group_id.iloc[idx].to_numpy(); unique=np.unique(groups)
            blocks=[np.flatnonzero(groups==g) for g in unique]
            rng=np.random.default_rng(SEED);differences=[]
            for _ in range(n):
                selected=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))])
                if len(np.unique(y[idx[selected]]))!=K: continue
                differences.append(balanced_accuracy_score(y[idx[selected]],a[selected].argmax(1))-
                    balanced_accuracy_score(y[idx[selected]],b[selected].argmax(1)))
            return np.quantile(differences,[.025,.5,.975]).tolist()

        def ensemble_analysis():
            stage=CFG['stage']; assert stage in ['dev','holdout']
            folder=WORK/CFG['name'];folder.mkdir(exist_ok=True)
            idx,stack,m,signatures=load_bundles(CFG['score_paths'],stage);n=len(stack)
            if stage=='dev':
                assert set(CFG['tune_folds']).isdisjoint(CFG['assess_folds'])
                tune=np.isin(m.fold.iloc[idx],CFG['tune_folds'])
                assess=np.isin(m.fold.iloc[idx],CFG['assess_folds'])
                assert tune.any() and assess.any()
                candidates=CFG['candidate_weights']
                if candidates is None:
                    candidates=[np.ones(n)/n,*np.eye(n)]
                    if n==2: candidates += [np.array([v,1-v]) for v in [.25,.5,.75]]
                weights=[];metrics=[]
                for w in candidates:
                    w=np.array(w,dtype=float);assert len(w)==n and (w>=0).all() and w.sum()>0
                    w=w/w.sum();p=np.einsum('m,mnk->nk',w,stack[:,tune])
                    weights.append(w);metrics.append(balanced_accuracy_score(y[idx[tune]],p.argmax(1)))
                best=int(np.argmax(metrics));w=weights[best]
                recipe={'weights':w.tolist(),'artifact_paths':CFG['artifact_paths'],
                        'labels':LABELS.tolist(),'data_hash':DATA_HASH,
                        'split_hash':digest(m.to_dict('records')),
                        'component_signatures':signatures,
                        'chosen_on_folds':CFG['tune_folds'],'assessed_on_folds':CFG['assess_folds']}
                assert len(recipe['artifact_paths'])==n
                (folder/'ensemble_recipe.json').write_text(json.dumps(recipe,indent=2))
                pd.DataFrame({'weights':[v.tolist() for v in weights],'tuning_balanced_accuracy':metrics}).to_csv(folder/'weight_search.csv',index=False)
            else:
                assert CFG['confirm_frozen_recipe'] and CFG['recipe_path']
                marker=folder/'HOLDOUT_ALREADY_EVALUATED.txt';assert not marker.exists()
                marker.write_text('Preserve holdout evaluation history across sessions.')
                recipe=json.loads(Path(CFG['recipe_path']).read_text())
                assert recipe['labels']==LABELS.tolist() and recipe['data_hash']==DATA_HASH
                assert recipe['split_hash']==digest(m.to_dict('records'))
                assert recipe['component_signatures']==signatures, 'Holdout components differ from frozen recipe'
                w=np.array(recipe['weights']);assert len(w)==n
                assess=np.ones(len(idx),dtype=bool)
            p=np.einsum('m,mnk->nk',w,stack)
            ai=idx[assess];pa=p[assess]
            report(ai,pa,folder,'independent_blend')
            print('Prompt-bootstrap blend minus first component 95% interval / median:',
                paired_bootstrap(ai,pa,stack[0,assess],m,CFG['bootstrap_samples']))
            diag=train.iloc[ai][['id','prompt_id','model','text']].copy()
            diag['prediction']=LABELS[pa.argmax(1)];diag['correct']=diag.prediction==diag.model
            diag['words']=diag.text.str.split().str.len()
            diag['length_bin']=pd.cut(diag.words,[0,75,125,100000],labels=['short','medium','long'])
            diag['code_or_math']=diag.text.str.contains(r'```|\$|\\\(|\\\[')
            diag['provider']=diag.model.map(provider)
            diag['predicted_provider']=diag.prediction.map(provider)
            diag.to_csv(folder/'error_analysis.csv',index=False)
            for key in ['length_bin','code_or_math','provider']:
                print(key,diag.groupby(key,observed=True).correct.agg(['mean','count']))
            for j in range(n):
                print('component',j,balanced_accuracy_score(y[ai],stack[j,assess].argmax(1)))
            return p
        ''','blend_scores = ensemble_analysis()',extra=HIERARCHY,include_predict=False)

    notebook('14_offline_submission_runner.ipynb','14 — Offline artifact inference and ensemble submission','CPU for sparse/style artifacts; GPU required for neural/decoder artifacts',
        'Submission notebook: loads final artifacts from attached Kaggle datasets, predicts the actual test.csv, '
        'aligns labels, optionally blends using a frozen recipe and writes the required submission.parquet. '
        'It never retrains or reuses precomputed visible-test predictions. All training notebooks support their own '
        'stage="infer" as a simpler single-model alternative. Load large ensemble members sequentially. '
        'Keep artifact class definitions in this notebook for joblib compatibility. Check saved package versions against '
        'the scoring image. Benchmark loading plus representative inference before committing a large ensemble.',
        r'''
        CFG=dict(artifact_paths=['/kaggle/input/YOUR-FINAL-ARTIFACT/artifact'],
                 recipe_path=None, weights=None, path_overrides={}, benchmark_rows=32)
        # Multiple artifacts: recipe_path points to notebook 13's frozen ensemble_recipe.json.
        # path_overrides maps old training model paths to attached scoring model paths, e.g.
        # {'/kaggle/input/old-base':'/kaggle/input/attached-base'}.
        # benchmark_rows repeats visible passages to test throughput; it estimates NO accuracy.
        ''',
        r'''
        def offline_submit():
            if CFG['recipe_path']:
                recipe=json.loads(Path(CFG['recipe_path']).read_text())
                assert recipe['labels']==LABELS.tolist() and recipe['data_hash']==DATA_HASH
                weights=np.asarray(recipe['weights'],dtype=float)
                paths=CFG['artifact_paths']
                assert len(paths)==len(recipe['artifact_paths']), 'Use the same component order as the frozen recipe'
            else:
                paths=CFG['artifact_paths']
                weights=np.asarray(CFG['weights'] if CFG['weights'] is not None else np.ones(len(paths)),dtype=float)
            assert len(weights)==len(paths) and (weights>=0).all() and weights.sum()>0
            weights=weights/weights.sum()
            final=np.zeros((len(test),K));start=time.perf_counter();timings=[]
            for path,w in zip(paths,weights):
                meta=json.loads((Path(path)/'artifact.json').read_text())
                if CFG['recipe_path']:
                    component_index=len(timings)
                    assert recipe_signature(meta['config'])==recipe['component_signatures'][component_index], 'Wrong component order or changed hyperparameters'
                print('Loading',path,meta['kind'],'trained with',meta['versions'])
                component_start=time.perf_counter()
                p=predict_artifact(path,test.text.tolist(),CFG['path_overrides'])
                assert p.shape==(len(test),K) and np.isfinite(p).all()
                final+=w*p
                elapsed=time.perf_counter()-component_start
                timings.append({'path':path,'rows':len(test),'load_and_predict_seconds':elapsed})
                if CFG['benchmark_rows'] and len(test)<CFG['benchmark_rows']:
                    # Includes a fresh load, giving a conservative small-batch deployment measurement.
                    expanded=(test.text.tolist()*int(np.ceil(CFG['benchmark_rows']/len(test))))[:CFG['benchmark_rows']]
                    bstart=time.perf_counter();predict_artifact(path,expanded,CFG['path_overrides'])
                    btime=time.perf_counter()-bstart
                    timings[-1]['synthetic_batch_seconds']=btime
                    timings[-1]['rough_4000_row_seconds']=btime*4000/len(expanded)
                gc.collect()
            out=submission(final)
            (WORK/'inference_runtime.json').write_text(json.dumps({'components':timings,
                'total_seconds_including_benchmark':time.perf_counter()-start,'versions':versions()},indent=2))
            print(out.head());return out
        ''','output = offline_submit()',True,HIERARCHY+'\n'+FEWSHOT+'\n'+RUBRIC+'\n'+GENERATIVE)

    notebook('15_structured_llm_style_rubric.ipynb','15 — Structured LLM style-rubric features','GPU required; CPU linear head; expensive diagnostic',
        'Alternative to direct few-shot judging: a fixed local instruction model rates eight predefined stylistic '
        'criteria by constrained scores over 1–5. Expected ratings and uncertainty form 16 features for a fold-local '
        'linear classifier. No target-label explanations or free-form rationales are parsed. '
        'This costs 40 forwards per passage; pilot only until grouped results justify it. '
        'The rubric is fixed before validation and these unvalidated ratings are only candidate measurements.',
        BASE_CFG.replace('EXPERIMENT','15_style_rubric').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(model_path='/kaggle/input/YOUR-QWEN3-INSTRUCT', max_length=2048, C=.1)",
        r'''
        X_train=None
        if CFG['stage']!='infer': X_train=rubric_features(train.text.tolist(),CFG)
        def fit_predict(indices,texts,folder):
            head=Pipeline([('scale',StandardScaler()),('head',linear_head(CFG['C']))])
            head.fit(X_train[indices],y[indices]);X_eval=rubric_features(texts,CFG)
            save_artifact(folder,'rubric',CFG,head=head)
            return probabilities(head,X_eval)
        ''','scores = run_experiment(CFG, fit_predict)',True,RUBRIC)

    notebook('16_generative_label_lora.ipynb','16 — Generative class-code LoRA training','GPU required; high inference cost',
        'Alternative decoder adaptation: trains a causal LoRA model to emit fixed class codes. Passage/prefix tokens '
        'are masked from training loss. At inference every token of all 18 complete allowed codes is scored, '
        'using exactly the same prefix/token-boundary construction as training. No rationales or thinking tokens '
        'are trained. Optional NF4 QLoRA and length-normalized code scores are supported. '
        'Start with a small text-only Qwen3/Gemma checkpoint. Inference requires 18 forwards per passage, '
        'so compare against the joint classification head in notebook 06 before promoting it.',
        BASE_CFG.replace('EXPERIMENT','16_generative_lora').replace('folds=[0,1,2,3]','folds=[0]')+
        "\nCFG.update(model_path='/kaggle/input/YOUR-QWEN3-1-7B', max_length=768, epochs=3, lr=1e-4, rank=8, grad_accum=8, quantize=False, length_normalize=False)",
        'def fit_predict(indices,texts,folder):\n    return generative_fit(indices,texts,folder,CFG)',
        'scores = run_experiment(CFG, fit_predict)',True,GENERATIVE)

if __name__ == '__main__':
    main()


