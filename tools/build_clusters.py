"""Generate self-contained, budgeted execution bundles from the individual implementations."""
from pathlib import Path
import ast
import json
import textwrap
import importlib.util
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('source_builder', ROOT/'tools/build_notebooks.py')
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
OUT = ROOT/'notebooks'

C4_RUNTIME_SETUP = r'''
# PEFT probes optional torchao even for ordinary LoRA. Kaggle's old torchao
# can make that probe raise; this bundle uses plain PyTorch or bitsandbytes.
if any(method in ENABLED for method in ['lora','generative']):
    import importlib
    import importlib.metadata
    import subprocess
    import sys
    from packaging.version import Version
    try:
        torchao_version = importlib.metadata.version('torchao')
    except importlib.metadata.PackageNotFoundError:
        torchao_version = None
    if torchao_version is not None and Version(torchao_version) < Version('0.16.0'):
        if any(name == 'peft' or name.startswith('peft.') or
               name == 'torchao' or name.startswith('torchao.') for name in sys.modules):
            raise RuntimeError('Restart the Kaggle session, then Run All: old torchao/PEFT is already loaded.')
        print(f'Removing unused incompatible torchao {torchao_version} before PEFT imports.', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torchao'], check=True)
        importlib.invalidate_caches()
        if importlib.util.find_spec('torchao') is not None:
            raise RuntimeError('torchao is still importable after removal. Restart the Kaggle session and Run All.')
'''

PREFLIGHT = r'''
# EDIT ONLY THIS CELL. INPUTS = files/models to attach; EXPORTS = automatically written outputs.
import os, sys, json, time, shutil, importlib, importlib.metadata, tempfile, zipfile, gc, re, hashlib, random, platform
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
STARTED=CLUSTER_STARTED
EXPORT_ROOT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()/'cluster_outputs'
EXPORT_DIR=EXPORT_ROOT/CLUSTER
EXPORT_DIR.mkdir(parents=True,exist_ok=True)
DEADLINE=STARTED+HOURS*3600
RESERVE_SECONDS=1800 if HOURS>=2 else min(60,HOURS*3600*.1)
assert 0 < HOURS <= (9 if CLUSTER=='C6_submission' else 12)
INPUT_ROOT=Path('/kaggle/input') if Path('/kaggle/input').exists() else Path.cwd()
if DATA_DIR is None:
    candidates=[INPUT_ROOT/'competitions/name-that-llm',INPUT_ROOT/'name-that-llm',Path.cwd(),Path.cwd().parent]
    DATA_DIR=next((str(p) for p in candidates if (p/'train.csv').is_file() and (p/'test.csv').is_file()),None)
assert DATA_DIR, 'Attach the Name That LLM competition, or set DATA_DIR to its CSV folder.'
DATA_DIR=Path(DATA_DIR)
for file in ['train.csv','test.csv']:
    assert (DATA_DIR/file).is_file(), f'Missing required input: {DATA_DIR/file}'

# All Python package imports needed by ENABLED approaches occur now, before any training.
PACKAGE_IMPORTS={
 'numpy':'numpy','pandas':'pandas','scipy':'scipy','sklearn':'scikit-learn',
 'joblib':'joblib','pyarrow':'pyarrow','torch':'torch','transformers':'transformers',
 'accelerate':'accelerate','sentencepiece':'sentencepiece',
 'sentence_transformers':'sentence-transformers','peft':'peft','bitsandbytes':'bitsandbytes'}
required=['numpy','pandas','scipy','sklearn','joblib','pyarrow']
if GPU: required+=['torch','transformers','accelerate','sentencepiece']
if (CLUSTER.startswith('C2') and any(k in MODELS for k in ['gemma_embedding','style_embedding'])) or 'sentence_transformers' in ENABLED:
    required+=['sentence_transformers']
if any(n in ENABLED for n in ['lora','generative']): required+=['peft']
if QUANTIZE: required+=['bitsandbytes']
failures=[]
for module in dict.fromkeys(required):
    try: globals()[module]=importlib.import_module(module)
    except Exception as exc: failures.append(f'{PACKAGE_IMPORTS[module]}: {type(exc).__name__}: {exc}')
if failures:
    raise RuntimeError('PREFLIGHT FAILED — missing/broken Python imports:\n'+'\n'.join(failures)+
        '\nInstall these packages in the first cell (offline scoring: attached wheels with --no-index).')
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
if GPU:
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig
    from torch.utils.data import DataLoader
    from contextlib import nullcontext
    assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator before running this cluster.'
    assert hasattr(torch,'amp') and hasattr(torch.amp,'GradScaler'), 'A newer compatible PyTorch is needed.'
    _=torch.ones(2,device='cuda').sum().item()
    print('GPU:',torch.cuda.get_device_name(0))
if 'sentence_transformers' in required:
    from sentence_transformers import SentenceTransformer
if 'peft' in required:
    from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
if CLUSTER.startswith('C1'):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.dummy import DummyClassifier

# Model paths are supplied directly in MODELS; loaders read them when needed.
if 'style_corpus' in EXTRA_INPUTS:
    EXTRA_SCHEMAS.setdefault('style_corpus',['text','author','content_group'])
if 'augment' in ENABLED:
    assert EXTRA_INPUTS.get('exact_generations'), 'Augmentation needs EXTRA_INPUTS[exact_generations]'
    EXTRA_SCHEMAS.setdefault('exact_generations',['text','model','source_prompt_id','checkpoint','provenance','exact_author'])
if 'exact_generation' in ENABLED:
    assert EXTRA_INPUTS.get('prompts'), 'Exact generation needs EXTRA_INPUTS[prompts]'
    EXTRA_SCHEMAS.setdefault('prompts',['source_prompt_id','prompt'])
if MANIFEST:
    assert Path(MANIFEST).is_file(), f'Missing split manifest: {MANIFEST}'
    mm=pd.read_csv(MANIFEST,dtype={'id':str,'prompt_id':str,'group_id':str})
    assert {'id','prompt_id','group_id','fold'}<=set(mm) and mm.id.is_unique
    assert set(mm.fold)=={-1,0,1,2,3}
    assert mm.groupby('prompt_id').fold.nunique().max()==1 and mm.groupby('group_id').fold.nunique().max()==1
for name,path in EXTRA_INPUTS.items():
    assert path and Path(path).is_file(), f'Missing {name}: {path}'
for name,columns in EXTRA_SCHEMAS.items():
    header=pd.read_csv(EXTRA_INPUTS[name],nrows=2)
    assert set(columns)<=set(header), f'{name} needs columns: {columns}'
tt=pd.read_csv(DATA_DIR/'train.csv',dtype={'id':str,'prompt_id':str})
te=pd.read_csv(DATA_DIR/'test.csv',dtype={'id':str})
assert {'id','prompt_id','text','model'}<=set(tt) and {'id','text'}<=set(te)
assert not tt[['id','prompt_id','text','model']].isna().any().any() and tt.id.is_unique
assert not te[['id','text']].isna().any().any() and te.id.is_unique and len(te)>0
assert tt.model.nunique()==18
if 'augment' in ENABLED:
    external=pd.read_csv(EXTRA_INPUTS['exact_generations'],dtype={'source_prompt_id':str})
    assert external.model.isin(tt.model.unique()).all(), 'Unknown author label in augmentation'
    assert external.source_prompt_id.isin(tt.prompt_id).all(), 'Augmentation must link source competition prompt IDs'
    assert external.exact_author.astype(str).str.lower().isin(['true','1']).all(), 'Only exact authorship is a valid target label'
    assert external[['text','model','source_prompt_id','checkpoint','provenance','exact_author']].notna().all().all()
if 'exact_generation' in ENABLED:
    prompts=pd.read_csv(EXTRA_INPUTS['prompts'],dtype={'source_prompt_id':str})
    assert prompts.source_prompt_id.is_unique and prompts.source_prompt_id.isin(tt.prompt_id).all()
    assert prompts[['prompt','source_prompt_id']].notna().all().all()
if MANIFEST:
    assert set(mm.id)==set(tt.id) and len(mm)==len(tt)
    aligned=mm.set_index('id').loc[tt.id]
    assert aligned.prompt_id.tolist()==tt.prompt_id.tolist()
    for fold in [-1,0,1,2,3]: assert tt.loc[aligned.fold.to_numpy()==fold,'model'].nunique()==18
assert shutil.disk_usage(EXPORT_DIR).free >= MIN_FREE_GB*1024**3, f'Need at least {MIN_FREE_GB} GB free in {EXPORT_DIR}'
with tempfile.TemporaryDirectory(dir=EXPORT_DIR) as temp:
    probe=Path(temp)/'probe.parquet'
    pd.DataFrame({'id':['probe'],'model':['probe']}).to_parquet(probe,index=False)
    assert pd.read_parquet(probe).iloc[0].id=='probe'
INPUTS={'competition_csvs':str(DATA_DIR),'models':MODELS,'split_manifest':MANIFEST,'extra_inputs':EXTRA_INPUTS}
EXPORTS={'folder':str(EXPORT_DIR),'archive':str(EXPORT_ROOT/(CLUSTER+'_exports.zip')),
         'submission_when_completed':str(EXPORT_ROOT/'submission.parquet'),
         'contents':['split_manifest.csv','plan.json','ledger.json','per-experiment metrics and scores',
                     'final model artifacts when TRAIN_FINAL=True','submission.parquet when final/inference completes']}
(EXPORT_DIR/'preflight.json').write_text(json.dumps({'imports':required,'inputs':INPUTS,'exports':EXPORTS},indent=2))
print('PREFLIGHT PASSED\nIMPORTS:',required,'\nINPUTS:',json.dumps(INPUTS,indent=2),'\nEXPORTS:',json.dumps(EXPORTS,indent=2))
print('Runtime budget:',HOURS,'hours; stop training',RESERVE_SECONDS/60,'minutes before deadline for export.')
'''

RUNTIME = r'''
class BudgetExceeded(RuntimeError): pass
def budget_check():
    if time.monotonic() >= DEADLINE-RESERVE_SECONDS:
        raise BudgetExceeded('Cluster compute budget reached; completed work will be exported.')

def export_cluster():
    archive=EXPORT_ROOT/(CLUSTER+'_exports.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(EXPORT_DIR.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(EXPORT_DIR))
    print('EXPORT:',archive)
    return archive

LEDGER=[]
def execute_trial(cfg,implementation):
    global CFG
    CFG=cfg
    budget_check()
    entry={'name':cfg['name'],'stage':cfg['stage'],'config':cfg,'status':'running'}
    LEDGER.append(entry);t=time.monotonic()
    try:
        # Notebook-defined implementations read CFG dynamically, so run them in the shared namespace.
        exec(compile(implementation,'<approach>','exec'),globals())
        run_experiment(CFG,globals()['fit_predict'])
        entry['status']='completed'
    except BudgetExceeded:
        entry['status']='budget_stopped'
        raise
    finally:
        entry['seconds']=time.monotonic()-t
        (EXPORT_DIR/'ledger.json').write_text(json.dumps(LEDGER,indent=2))
        globals().pop('X_train',None)
        gc.collect()
        if GPU: torch.cuda.empty_cache()

def cluster_run(plan):
    (EXPORT_DIR/'plan.json').write_text(json.dumps([c for c,_ in plan],indent=2))
    development=[]
    try:
        for cfg,impl in plan:
            execute_trial(cfg,impl)
            metric=WORK/cfg['name']/'metrics.json'
            if metric.exists():
                development.append((json.loads(metric.read_text())['balanced_accuracy'],cfg,impl))
        if TRAIN_FINAL and development:
            _,cfg,impl=max(development,key=lambda item:item[0])
            final=dict(cfg,stage='final',name=cfg['name']+'_final')
            # Preserve the development experiment name in identity for ensemble compatibility.
            final['name']=cfg['name']
            print('Training selected development recipe on all rows:',cfg['name'])
            execute_trial(final,impl)
            shutil.copy2(WORK/'submission.parquet',EXPORT_ROOT/'submission.parquet')
    except BudgetExceeded as exc:
        print(exc,'Completed fold scores and metrics are retained. The interrupted fold must restart.')
    finally:
        export_cluster()

def base_cfg(name):
    return dict(name=name,stage='dev',folds=FOLDS,manifest=MANIFEST,related_prompts=None,
                confirm_frozen_recipe=False,artifact_dir='',path_overrides={})
'''


class BudgetInstrument(ast.NodeTransformer):
    def visit_For(self,node):
        self.generic_visit(node)
        node.body.insert(0,ast.Expr(value=ast.Call(func=ast.Name(id='budget_check',ctx=ast.Load()),args=[],keywords=[])))
        return node
    visit_While=visit_For


def instrument(source):
    tree=BudgetInstrument().visit(ast.parse(textwrap.dedent(source)))
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


def implementation(number):
    path=next(B.OUT.glob(f'{number:02d}_*.ipynb'))
    cells=json.loads(path.read_text(encoding='utf-8'))['cells']
    for i,cell in enumerate(cells):
        if cell['cell_type']=='markdown' and ''.join(cell['source']).startswith('## Approach implementation'):
            return instrument(textwrap.dedent(''.join(cells[i+1]['source'])))
    raise ValueError(number)


def write_cluster(name,title,gpu,settings,first_extra,plan,description,path_sections=None,pre_inference_sections=None):
    defaults=f'''CLUSTER={name!r}\nHOURS={9 if name=='C6_submission' else 12}\nGPU={gpu!r}\nDATA_DIR=None\nMANIFEST=None\nMIN_FREE_GB={12 if gpu else 2}\nQUANTIZE=False\nTRAIN_FINAL=True\nFOLDS=[0,1,2,3]\nMODELS={{}}\nENABLED=[]\nEXTRA_INPUTS={{}}\nEXTRA_SCHEMAS={{}}\n'''
    first='import time\nCLUSTER_STARTED=time.monotonic()\n'+defaults+textwrap.dedent(settings)+'\n'+PREFLIGHT+'\n'+first_extra
    # Data paths and outputs are configured once in the preflight rather than in individual trials.
    common=B.COMMON
    begin=common.index("DATA = Path('/kaggle/input/competitions/name-that-llm')")
    end=common.index("train = pd.read_csv",begin)
    common=common[:begin]+"DATA = DATA_DIR\nWORK = EXPORT_DIR\n"+common[end:]
    # Save completed folds even when a later fold hits the budget.
    common=common.replace("report(va, result[va], folder, f'fold_{f}')",
        "report(va, result[va], folder, f'fold_{f}')\n            np.save(folder/'partial_oof.npy',result)")
    helpers=instrument(common)+'\n'+instrument(B.NEURAL)+'\n'+instrument(B.HIERARCHY)+'\n'+instrument(B.FEWSHOT)+'\n'+instrument(B.RUBRIC)+'\n'+instrument(B.GENERATIVE)+'\n'+instrument(B.PREDICT)
    hardware='CPU for sparse artifacts; GPU for neural artifacts — select the accelerator before Run All' if name=='C6_submission' else ('GPU required' if gpu else 'CPU only')
    md=f'''# {title}

**Compute: {hardware}**. {description}

Run all cells. **The first executable cell contains every setting, dependency import, required input and export destination** and checks them before expensive work. Attach the competition and the model snapshot(s) listed there; set each entry in `MODELS` to its direct local model directory. There is no model discovery or model-file preflight. Optional approaches require enabling them in that same cell. No other notebook outputs are required for clusters C1–C5 unless you supply a custom manifest.

The {9 if name=='C6_submission' else 12}-hour setting is a **budget, not a benchmarked completion guarantee**. Computation stops at Python loop boundaries with a reserve for exporting completed work. A GPU kernel, file operation or final archive write can exceed the soft deadline. Keep Kaggle's actual session limit in mind. The repository specifies a **9-hour competition scoring limit**; C6 uses that stricter budget. Model snapshots are not bundled.

All experiments in a cluster share deterministic prompt-grouped splits and run sequentially. No final holdout evaluation is automated. C1–C4 can train their best development recipe on all rows and produce a submission; C5 is a bounded diagnostic utility. Pilot scores remain pilots. All outputs and a ZIP archive are written automatically, including on budget exhaustion. Completed individual folds are retained; interrupted folds are not resumable. Move the export ZIP or notebook output into a Kaggle input dataset only if you want to use C6 across clusters.
'''
    if name=='C6_submission':
        md=md.replace('**The first executable cell contains every setting, dependency import, required input and export destination** and checks them before expensive work.',
            '**Cell 1 contains attachment paths and selection options; Cell 2 verifies them before setup.** The setup cell checks dependencies and artifact compatibility before inference.')
        first=first.replace('# EDIT ONLY THIS CELL. INPUTS = files/models to attach; EXPORTS = automatically written outputs.',
            '# SETUP: attachment paths come from Cells 1–2. INPUTS and EXPORTS are verified below.')
    sections=[('markdown',md)]+(path_sections or [])+[('code',first),('markdown','## Shared implementations and runtime guard'),
              ('code',RUNTIME),('code',helpers)]+(pre_inference_sections or [])+[('markdown','## Sequential experiment plan and automatic exports'),('code',plan)]
    cells=[]
    for i,(typ,source) in enumerate(sections):
        source=textwrap.dedent(source).strip()+'\n'
        if typ=='code': ast.parse(source)
        c={'cell_type':typ,'id':f'cell-{i:03d}','metadata':{},'source':source.splitlines(keepends=True)}
        if typ=='code': c.update(execution_count=None,outputs=[])
        cells.append(c)
    nb={'cells':cells,'nbformat':4,'nbformat_minor':5,'metadata':{
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'kaggle':{'isInternetEnabled':False,'isGpuEnabled':gpu}}}
    (OUT/(name+'.ipynb')).write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')


def build():
    build_cpu()
    build_gpu()
    build_submission()
    bundle_files=sorted(OUT.glob('C*.ipynb'))+[OUT/'README.md']
    full_files=bundle_files+sorted(B.OUT.glob('[0-9][0-9]_*.ipynb'))+[B.OUT/'README.md']+[
        ROOT/'tools/build_notebooks.py',ROOT/'tools/build_clusters.py',
        ROOT/'tools/validate_notebooks.py',ROOT/'tools/validate_clusters.py']
    for name,files in [('name_that_llm_12h_clusters.zip',bundle_files),('name_that_llm_kaggle_notebooks.zip',full_files)]:
        with zipfile.ZipFile(ROOT/name,'w',zipfile.ZIP_DEFLATED) as archive:
            for file in files: archive.write(file,file.relative_to(ROOT))


def build_cpu():
    impls={str(n):implementation(n) for n in [1,2,9,11]}
    plan=f'IMPLEMENTATIONS={impls!r}\n'+r'''
manifest=load_manifest(MANIFEST)
manifest.to_csv(WORK/'split_manifest.csv',index=False)
print('Rows/classes/prompts:',len(train),K,train.prompt_id.nunique())
print(train.model.value_counts())
plan=[]
for kind in ['char','word','combined']:
    cfg=base_cfg('sparse_'+kind)
    cfg.update(features=kind,classifier='logreg',C=1.,class_weight='balanced',calibrate=False,normalization='preserve')
    plan.append((cfg,IMPLEMENTATIONS['1']))
if 'svm' in ENABLED:
    cfg=base_cfg('sparse_svm_calibrated')
    cfg.update(features='combined',classifier='svm',C=1.,class_weight='balanced',calibrate=True,normalization='preserve')
    plan.append((cfg,IMPLEMENTATIONS['1']))
for mode in ['length','style','combined']:
    cfg=base_cfg('style_'+mode);cfg.update(feature_mode=mode,C=.1,normalization='preserve',estimator='logreg')
    plan.append((cfg,IMPLEMENTATIONS['2']))
if 'hierarchy' in ENABLED:
    cfg=base_cfg('hierarchy');cfg.update(C=1.,hierarchy_weight=.3,specialist_pairs=1)
    plan.append((cfg,IMPLEMENTATIONS['9']))
if 'extra_signals' in ENABLED:
    for method in ['student_baseline','distill','pseudo_control','pseudo']:
        cfg=base_cfg(method);cfg.update(method=method,C=1.,temperature=2.,teacher_weight=.5,pseudo_threshold=.8,external_csv=None)
        plan.append((cfg,IMPLEMENTATIONS['11']))
if 'augment' in ENABLED:
    cfg=base_cfg('exact_author_augmentation');cfg.update(method='augment',C=1.,temperature=2.,teacher_weight=.5,pseudo_threshold=.8,external_csv=EXTRA_INPUTS['exact_generations'])
    plan.append((cfg,IMPLEMENTATIONS['11']))
if 'formatting_ablations' in ENABLED:
    for mode in ['lower','whitespace','no_punctuation']:
        cfg=base_cfg('formatting_'+mode);cfg.update(feature_mode='combined',C=.1,normalization=mode,estimator='logreg')
        plan.append((cfg,IMPLEMENTATIONS['2']))
cluster_run(plan)
'''
    write_cluster('C1_cpu_all_baselines','C1 — All CPU approaches in one run',False,
        "ENABLED=['svm','hierarchy','extra_signals']\n# Optional: 'formatting_ablations', 'augment'\n# Augmentation requires EXTRA_INPUTS={'exact_generations':'/kaggle/input/YOUR-GENERATIONS.csv'}\n# EXTRA_SCHEMAS={'exact_generations':['text','model','source_prompt_id','checkpoint','provenance','exact_author']}\n", "assert 'augment' not in ENABLED or EXTRA_INPUTS.get('exact_generations'), 'Enabling augment requires exact_generations CSV in EXTRA_INPUTS.'\n",plan,
        'Runs sparse baselines, stylometry, calibrated SVM, soft hierarchy, distillation and pseudo-label controls with no pretrained models to attach.')


def build_gpu():
    embed=implementation(3)
    plan=f'IMPL={embed!r}\n'+r'''
load_manifest(MANIFEST).to_csv(WORK/'split_manifest.csv',index=False)
plan=[]
for key,path in MODELS.items():
    cfg=base_cfg(key);cfg.update(family={'gemma_embedding':'gemma','qwen_embedding':'qwen','style_embedding':'style'}[key],model_paths=[path],max_length=512,batch_size=16,C=.1,instruction='',add_style=False)
    plan.append((cfg,IMPL))
if len(MODELS)>1:
    cfg=base_cfg('embedding_concat');cfg.update(embedding_sources=[dict(family={'gemma_embedding':'gemma','qwen_embedding':'qwen','style_embedding':'style'}[k],model_path=p) for k,p in MODELS.items()],max_length=512,batch_size=16,C=.1,instruction='',add_style=False)
    plan.append((cfg,IMPL))
cluster_run(plan)
'''
    write_cluster('C2_frozen_embeddings','C2 — Frozen embeddings and linear heads',True,
        "MODELS={'qwen_embedding':'/kaggle/input/YOUR-QWEN-EMBEDDING'}\n# Add 'gemma_embedding':'/kaggle/input/YOUR-EMBEDDING-GEMMA' or 'style_embedding':'EXPLICIT-LOCAL-STYLE-MODEL-PATH' for comparisons/concatenation.\nENABLED=['embeddings']\n", "assert set(MODELS)<=set(['qwen_embedding','gemma_embedding','style_embedding'])\n",plan,
        'Attach one Qwen3-Embedding snapshot; optionally attach EmbeddingGemma as well. One shared setup runs extraction and all heads.')
    plan=r'''
load_manifest(MANIFEST).to_csv(WORK/'split_manifest.csv',index=False)
plan=[]
for objective in ENABLED:
    cfg=base_cfg('encoder_'+objective)
    cfg.update(model_path=MODELS['encoder'],max_length=512,batch_size=8,epochs=3,lr=2e-5,grad_accum=2,pooling='mean',objective='ce' if objective=='ce' else 'contrastive',gradient_checkpointing=True,freeze_backbone=False,head_loss='ce',negative_mode=objective if objective!='ce' else 'same_prompt',temperature=.1,contrast_weight=.5,style_corpus=EXTRA_INPUTS.get('style_corpus'),style_pretrain_steps=100)
    per_gpu=CE_BATCH_PER_GPU if objective=='ce' else CONTRASTIVE_BATCH_PER_GPU
    cfg.update(batch_size=per_gpu*C3_GPU_COUNT,grad_accum=16//(per_gpu*C3_GPU_COUNT),gpu_count=C3_GPU_COUNT,attn_implementation=ATTENTION,gradient_checkpointing=CE_CHECKPOINT_GRADIENTS if objective=='ce' else CONTRASTIVE_CHECKPOINT_GRADIENTS,progress_every=50)
    plan.append((cfg,'def fit_predict(indices,texts,folder):\n    return neural_fit_predict(indices,texts,folder,CFG)'))
cluster_run(plan)
'''
    write_cluster('C3_encoder_and_contrastive','C3 — Supervised encoder and controlled contrastive training',True,
        "# Kaggle-hosted Transformers-compatible checkpoint; no Hugging Face download.\nimport kagglehub\nENCODER_HANDLE='answer-ai/modernbert/pytorch/base/2'\nMODELS={'encoder':kagglehub.model_download(ENCODER_HANDLE)}\n# For a different attached Transformers/PyTorch checkpoint, replace MODELS above\n# with {'encoder':'/kaggle/input/YOUR-ENCODER'}. Keras presets are incompatible.\nENABLED=['ce','same_prompt']  # Optional: 'random', 'mixed'\nUSE_TWO_GPUS=True\nCE_BATCH_PER_GPU=8\nCONTRASTIVE_BATCH_PER_GPU=4  # Three encoder forwards retain more activations.\nATTENTION='sdpa'\nCE_CHECKPOINT_GRADIENTS=False\nCONTRASTIVE_CHECKPOINT_GRADIENTS=True\n# Optional public style pretraining:\n# EXTRA_INPUTS={'style_corpus':'/kaggle/input/YOUR-CORPUS/style.csv'}\n# EXTRA_SCHEMAS={'style_corpus':['text','author','content_group']}\n",
        "assert set(ENABLED)<=set(['ce','same_prompt','random','mixed'])\nC3_GPU_COUNT=min(2,torch.cuda.device_count()) if USE_TWO_GPUS and not QUANTIZE else 1\nassert all(b>=1 and 16%(b*C3_GPU_COUNT)==0 for b in [CE_BATCH_PER_GPU,CONTRASTIVE_BATCH_PER_GPU]), 'Global batches must divide effective batch 16.'\nprint('Visible GPUs:',[(i,torch.cuda.get_device_name(i),round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])\nprint('C3 GPUs used:',C3_GPU_COUNT,'CE batch:',CE_BATCH_PER_GPU*C3_GPU_COUNT,'contrastive batch:',CONTRASTIVE_BATCH_PER_GPU*C3_GPU_COUNT,flush=True)\n",plan,
        'Uses Kaggle-hosted Answer.AI ModernBERT-base, PyTorch variation, version 2, SDPA attention and batch parallelism on up to two GPUs. Effective batch stays at 16 for both objectives. Contrastive training keeps gradient checkpointing and smaller per-GPU batches for its three encoder forwards. Run the first cell in the Kaggle editor to attach the model before saving a full run. Keras DeBERTa presets are incompatible with this Transformers implementation.')
    impls={'hidden':implementation(7),'surprisal':implementation(8)}
    plan=f'IMPLEMENTATIONS={impls!r}\n'+r'''
load_manifest(MANIFEST).to_csv(WORK/'split_manifest.csv',index=False)
plan=[]
for method in ENABLED:
    cfg=base_cfg('decoder_'+method)
    if method in ['hidden','surprisal']:
        cfg.update(family=method,model_paths=[MODELS['decoder']],max_length=512,batch_size=2 if method=='hidden' else 1,pooling='mean',layer=-1,C=.1,add_style=method=='surprisal')
        if method=='hidden':
            cfg.update(batch_size=HIDDEN_BATCH_PER_GPU*C4_GPU_COUNT,gpu_count=C4_GPU_COUNT,attn_implementation=ATTENTION,progress_every=25)
        impl=IMPLEMENTATIONS[method]
    elif method=='lora':
        cfg.update(model_path=MODELS['decoder'],max_length=512,batch_size=1,epochs=3,lr=1e-4,grad_accum=8,pooling='last',objective='ce',gradient_checkpointing=True,freeze_backbone=False,head_loss='ce',lora=True,quantize=QUANTIZE,rank=8,target_modules=['q_proj','v_proj'])
        cfg.update(batch_size=LORA_BATCH_PER_GPU*C4_GPU_COUNT,grad_accum=8//(LORA_BATCH_PER_GPU*C4_GPU_COUNT),gpu_count=C4_GPU_COUNT,attn_implementation=ATTENTION,gradient_checkpointing=CHECKPOINT_GRADIENTS,progress_every=50)
        impl='def fit_predict(indices,texts,folder):\n    return neural_fit_predict(indices,texts,folder,CFG)'
    elif method=='generative':
        cfg.update(model_path=MODELS['decoder'],max_length=768,epochs=3,lr=1e-4,rank=8,grad_accum=8,quantize=QUANTIZE,length_normalize=False)
        impl='def fit_predict(indices,texts,folder):\n    return generative_fit(indices,texts,folder,CFG)'
    else: raise ValueError(method)
    plan.append((cfg,impl))
cluster_run(plan)
'''
    write_cluster('C4_decoder_research','C4 — Decoder features and adapters',True,
        "MODELS={'decoder':'/kaggle/input/models/qwen-lm/qwen-3/transformers/0.6b/1'}\nENABLED=['hidden','lora']  # Optional: 'surprisal', 'generative'\nFOLDS=[0]  # Budgeted screening pilot; set all four for full OOF\nUSE_TWO_GPUS=True  # Uses up to two visible GPUs; works with one as well.\nHIDDEN_BATCH_PER_GPU=16\nLORA_BATCH_PER_GPU=4  # 4 x 2 GPUs x 1 accumulation = effective batch 8.\nATTENTION='sdpa'\nCHECKPOINT_GRADIENTS=False  # Faster, uses more memory. Enable if needed.\n"+C4_RUNTIME_SETUP,
        "assert set(ENABLED)<=set(['hidden','lora','surprisal','generative'])\nC4_GPU_COUNT=min(2,torch.cuda.device_count()) if USE_TWO_GPUS and not QUANTIZE else 1\nassert HIDDEN_BATCH_PER_GPU>=1\nassert LORA_BATCH_PER_GPU>=1 and 8%(LORA_BATCH_PER_GPU*C4_GPU_COUNT)==0, 'LoRA global batch must divide effective batch 8.'\nprint('Visible GPUs:',[(i,torch.cuda.get_device_name(i),round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])\nprint('C4 GPUs used:',C4_GPU_COUNT,'hidden batch:',HIDDEN_BATCH_PER_GPU*C4_GPU_COUNT,'LoRA batch:',LORA_BATCH_PER_GPU*C4_GPU_COUNT,'accumulation:',8//(LORA_BATCH_PER_GPU*C4_GPU_COUNT),flush=True)\nif QUANTIZE and USE_TWO_GPUS: print('bitsandbytes QLoRA uses GPU 0; two-GPU mode applies to nonquantized LoRA.')\n",plan,
        'Defaults target the attached Qwen3 0.6B checkpoint: larger batches, SDPA attention, and batch parallelism on up to two GPUs for hidden features and nonquantized LoRA. LoRA effective batch stays at 8. Single-GPU fallback is automatic; optional surprisal/generative and bitsandbytes QLoRA remain single-GPU. Default validation is a pilot.')
    diagnostic=r'''
m=load_manifest(MANIFEST);m.to_csv(WORK/'split_manifest.csv',index=False)
tr=np.flatnonzero((m.fold>=0)&(m.fold!=0))
groups=sorted(m.loc[m.fold==0,'group_id'].unique())[:DIAGNOSTIC_PROMPTS]
va=np.flatnonzero(m.group_id.isin(groups))
try:
    for method in ENABLED:
        budget_check();cfg=base_cfg('diagnostic_'+method)
        cfg.update(model_path=MODELS['decoder'],max_length=8192,demos_per_class=1,demo_order='fixed',length_normalize=False)
        folder=WORK/cfg['name'];folder.mkdir(exist_ok=True)
        if method=='fewshot':
            examples=[]
            for c in range(K):
                selected=sorted(tr[y[tr]==c],key=lambda i:len(train.text.iloc[i]))[:1]
                examples.extend((train.text.iloc[i],int(y[i])) for i in selected)
            p=fewshot_predict(examples,train.text.iloc[va].tolist(),cfg)
            report(va,p,folder)
            save_scores(folder/'pilot_scores.npz',va,p,'pilot',cfg,m)
        elif method=='rubric':
            # A bounded, class-complete training subset, never the final holdout.
            train_groups=sorted(m.group_id.iloc[tr].unique())[:RUBRIC_TRAIN_PROMPTS]
            chosen=tr[m.group_id.iloc[tr].isin(train_groups)]
            X=rubric_features(train.text.iloc[chosen].tolist(),cfg)
            head=Pipeline([('scale',StandardScaler()),('head',linear_head(.1))]).fit(X,y[chosen])
            p=probabilities(head,rubric_features(train.text.iloc[va].tolist(),cfg))
            report(va,p,folder)
            save_scores(folder/'pilot_scores.npz',va,p,'pilot',cfg,m)
        elif method=='exact_generation':
            CFG=dict(model_path=MODELS['decoder'],target_label=TARGET_LABEL,verified_exact_author=True,
                provenance=PROVENANCE,prompts_csv=EXTRA_INPUTS['prompts'],manifest=MANIFEST,
                stage='dev',fold=0,max_new_tokens=384,temperature=.8,top_p=.95,samples_per_prompt=1)
            exec(EXACT_IMPLEMENTATION,globals());generate_external()
        else: raise ValueError(method)
        LEDGER.append({'name':method,'status':'completed','evaluation_rows':len(va)})
        (WORK/'ledger.json').write_text(json.dumps(LEDGER,indent=2))
except BudgetExceeded as exc: print(exc)
finally: export_cluster()
'''
    settings="""MODELS={'decoder':'/kaggle/input/YOUR-DECODER'}
ENABLED=['fewshot']  # Optional: 'rubric', 'exact_generation'
TRAIN_FINAL=False
DIAGNOSTIC_PROMPTS=3
RUBRIC_TRAIN_PROMPTS=5
TARGET_LABEL=None
PROVENANCE=''
VERIFIED_EXACT_AUTHOR=False
# exact_generation also requires EXTRA_INPUTS={'prompts':'...csv'}
# and EXTRA_SCHEMAS={'prompts':['source_prompt_id','prompt']}.
"""
    checks="""assert set(ENABLED)<=set(['fewshot','rubric','exact_generation'])
if 'exact_generation' in ENABLED:
    assert VERIFIED_EXACT_AUTHOR and TARGET_LABEL in set(tt.model) and PROVENANCE and EXTRA_INPUTS.get('prompts'), 'Exact-author generation needs real target identity, provenance and prompt CSV.'
assert DIAGNOSTIC_PROMPTS>=1 and RUBRIC_TRAIN_PROMPTS>=2
"""
    write_cluster('C5_bounded_diagnostics','C5 — Bounded local-LLM diagnostics and generation',True,settings,checks,
        f'EXACT_IMPLEMENTATION={implementation(12)!r}\n'+diagnostic,
        'Uses three validation prompt groups by default, instead of thousands of costly label/rubric forwards. Scores are explicitly pilots. Exact-author generation is optional and requires verified additional inputs.')


C6_PATH_SETTINGS = r'''
# CELL 1: EDIT PATHS HERE, then run the verification cell below.
# Kaggle: use mounted /kaggle/input/... paths, not your Windows D: paths.
C6_PATH_REPORT=None  # Rerun verification whenever you edit this cell.
INPUT_ROOT_PATH='/kaggle/input'
COMPETITION_PATH=None  # None discovers the competition; otherwise its CSV folder.

# Empty = search all attached inputs. Or list the mounted output folders:
OUTPUT_FOLDERS=[
    # '/kaggle/input/YOUR-OUTPUT-DATASET/C1',
    # '/kaggle/input/YOUR-OUTPUT-DATASET/C2',
    # '/kaggle/input/YOUR-C3-OUTPUT',
    # '/kaggle/input/YOUR-OUTPUT-DATASET/C4',
    # '/kaggle/input/YOUR-OUTPUT-DATASET/C5',
]
IMPORT_ZIPS=[]  # Optional exact mounted paths to C*_exports.zip files.

# None = discover eligible final models in the folders/ZIPs above.
ARTIFACT_PATHS=None
# Example explicit folder: '/kaggle/input/YOUR-OUTPUT-DATASET/C1/style_combined/artifact'
PATH_OVERRIDES={
    # Old base-checkpoint path : current attached checkpoint directory.
    # '/kaggle/input/models/qwen-lm/qwen-3-embedding/transformers/0.6b/1': '/kaggle/input/YOUR-EMBEDDING',
}
RECIPE_PATH=None
WEIGHTS=None  # Automatic best-model selection; explicit pilot alone: [1.0].
USE_TWO_GPUS=True
INFERENCE_BATCH_PER_GPU=16
INFERENCE_ATTENTION='sdpa'
PREFLIGHT_ROWS=4  # Tiny real inference test on each selected component.
'''

C6_PATH_VERIFICATION = r'''
# CELL 2: VERIFY PATHS. Standard library only; no model loads or training.
from pathlib import Path
import json
import zipfile

def verify_c6_paths(input_root, output_folders, import_zips, competition_path,
                    artifact_paths=None, path_overrides=None, automatic=True):
    input_root=Path(input_root)
    overrides=path_overrides or {}
    errors=[]
    roots=[Path(p) for p in output_folders] or [input_root]
    for root in roots:
        if not root.is_dir(): errors.append(f'Output/input folder does not exist: {root}')
    competition=Path(competition_path) if competition_path else next(
        (p for p in [input_root/'competitions/name-that-llm',input_root/'name-that-llm']
         if (p/'train.csv').is_file() and (p/'test.csv').is_file()),None)
    if competition is None:
        errors.append('Competition CSVs not found. Set COMPETITION_PATH to the folder containing train.csv and test.csv.')
    else:
        for filename in ['train.csv','test.csv']:
            if not (competition/filename).is_file(): errors.append(f'Missing competition file: {competition/filename}')
    archives=[Path(p) for p in import_zips] or sorted({p for root in roots if root.is_dir() for p in root.rglob('C*_exports.zip')})
    artifacts=[]
    seen=set()
    def record(meta, source, full):
        key=json.dumps([meta['kind'],meta['config'],meta['data_hash']],sort_keys=True)
        if key in seen: return
        seen.add(key)
        final=meta['config'].get('stage')=='final'
        eligible=final and (full or not automatic)
        item=dict(path=str(source),kind=meta['kind'],stage=meta['config'].get('stage'),
                  full_development=full,eligible=eligible,base_paths=[])
        if eligible:
            cfg=meta['config']
            if meta['kind'] in ['frozen','fewshot','rubric','generative'] or (meta['kind']=='neural' and cfg.get('lora')):
                paths=list(cfg.get('model_paths',[]))
                if cfg.get('model_path'): paths.append(cfg['model_path'])
                paths.extend(s['model_path'] for s in cfg.get('embedding_sources',[]))
                for old in paths:
                    current=Path(overrides.get(old,old));item['base_paths'].append(str(current))
                    if not current.is_dir(): errors.append(f'Missing base model: {current}. Attach it or set PATH_OVERRIDES[{old!r}].')
        artifacts.append(item)
    if artifact_paths is not None:
        metadata=[Path(p)/'artifact.json' for p in artifact_paths]
    else:
        metadata=sorted({p for root in roots if root.is_dir() for p in root.rglob('artifact.json')})
    for meta_path in metadata:
        try:
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            trial=meta_path.parent.parent
            record(meta,meta_path.parent,(trial/'dev_scores.npz').is_file() and (trial/'metrics.json').is_file())
        except (OSError,ValueError,KeyError) as exc:
            errors.append(f'Cannot read artifact metadata {meta_path}: {exc}')
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as z:
                names=set(z.namelist())
                count=0
                for name in sorted(names):
                    if not name.endswith('/artifact.json'): continue
                    count+=1
                    # Explicit ARTIFACT_PATHS takes priority over archive discovery.
                    if artifact_paths is not None: continue
                    meta=json.loads(z.read(name))
                    trial=Path(name).parent.parent.as_posix()
                    full=trial+'/dev_scores.npz' in names and trial+'/metrics.json' in names
                    record(meta,str(archive)+' :: '+str(Path(name).parent),full)
                if count==0: errors.append(f'No model artifacts found in ZIP: {archive}')
        except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
            errors.append(f'Cannot inspect archive {archive}: {exc}')
    if not any(a['eligible'] for a in artifacts):
        errors.append('No eligible final artifacts. Attach completed C1/C2/C3 output; pilot-only models need explicit selection and weights.')
    return dict(input_root=str(input_root),competition_path=str(competition) if competition else None,
                output_folders=[str(p) for p in roots],archives=[str(p) for p in archives],
                artifacts=artifacts,errors=list(dict.fromkeys(errors)))

C6_PATH_REPORT=verify_c6_paths(INPUT_ROOT_PATH,OUTPUT_FOLDERS,IMPORT_ZIPS,COMPETITION_PATH,
    ARTIFACT_PATHS,PATH_OVERRIDES,automatic=RECIPE_PATH is None and WEIGHTS is None)
print('Competition:',C6_PATH_REPORT['competition_path'])
print('Output search folders:',C6_PATH_REPORT['output_folders'])
print('Export ZIPs:',C6_PATH_REPORT['archives'])
for item in C6_PATH_REPORT['artifacts']:
    status='READY' if item['eligible'] else 'SKIP (pilot-only or nonfinal)'
    print(status,'|',item['kind'],'|',item['path'])
    for base in item['base_paths']: print('  Base checkpoint:',base)
if C6_PATH_REPORT['errors']:
    for error in C6_PATH_REPORT['errors']: print('MISSING / FIX:',error)
    raise RuntimeError('Path verification failed. Fix Cell 1 paths/attachments, then rerun this cell.')
if RECIPE_PATH is not None and not Path(RECIPE_PATH).is_file():
    raise FileNotFoundError(f'Missing RECIPE_PATH: {RECIPE_PATH}')
print('PATH VERIFICATION PASSED. Continue with setup and Run All.')
'''

C6_SELECTION = r'''
# Select components once, then verify them before scoring the full test set.
assert all(meta['data_hash']==DATA_HASH for meta in ARTIFACT_METADATA)
if RECIPE_PATH:
    recipe=json.loads(Path(RECIPE_PATH).read_text());weights=np.array(recipe['weights'],dtype=float)
    assert recipe['data_hash']==DATA_HASH and recipe['labels']==LABELS.tolist()
    assert [recipe_signature(meta['config']) for meta in ARTIFACT_METADATA]==recipe['component_signatures']
elif WEIGHTS is not None:
    weights=np.asarray(WEIGHTS,dtype=float)
else:
    candidates=[json.loads((Path(path).parent/'metrics.json').read_text())['balanced_accuracy'] for path in ARTIFACT_PATHS]
    weights=np.zeros(len(candidates));weights[int(np.argmax(candidates))]=1.
    print('Selected best full-development component:',ARTIFACT_PATHS[int(np.argmax(candidates))])
assert weights.shape==(len(ARTIFACT_PATHS),) and np.isfinite(weights).all() and (weights>=0).all() and weights.sum()>0
SELECTED_WEIGHTS=weights/weights.sum()
assert isinstance(INFERENCE_BATCH_PER_GPU,int) and INFERENCE_BATCH_PER_GPU>0
assert isinstance(PREFLIGHT_ROWS,int) and PREFLIGHT_ROWS>=2
C6_GPU_COUNT=min(2,torch.cuda.device_count()) if GPU and USE_TWO_GPUS else 1
C6_INFERENCE_OPTIONS=dict(gpu_count=C6_GPU_COUNT,batch_per_gpu=INFERENCE_BATCH_PER_GPU,attn_implementation=INFERENCE_ATTENTION)
print('Inference runtime:',C6_INFERENCE_OPTIONS)
print('Selected components:',[(path,float(w)) for path,w in zip(ARTIFACT_PATHS,SELECTED_WEIGHTS) if w>0])

def c6_run_signature():
    return digest(dict(artifacts=ARTIFACT_PATHS,weights=SELECTED_WEIGHTS.tolist(),
        overrides=PATH_OVERRIDES,inference=C6_INFERENCE_OPTIONS,data_hash=DATA_HASH))
'''

C6_PUBLISHED_PREFLIGHT = r'''
# This cell runs again during Save Version / Run All and the scoring run.
# Success in an interactive session is not reused as permission to skip it.
PUBLISHED_PREFLIGHT_PASSED=False

def validate_c6_probabilities(prob, rows, classes):
    assert prob.shape==(rows,classes), f'Wrong probability shape: {prob.shape}'
    assert np.isfinite(prob).all() and (prob>=0).all(), 'Invalid probability values'
    assert np.allclose(prob.sum(axis=1),1.,atol=1e-4), 'Probabilities must sum to one'

def run_c6_published_preflight():
    report=dict(status='running',versions=versions(),gpus=[],components=[],
                signature=c6_run_signature(),inference=C6_INFERENCE_OPTIONS)
    try:
        budget_check()
        paths=verify_c6_paths(INPUT_ROOT_PATH,OUTPUT_FOLDERS,IMPORT_ZIPS,COMPETITION_PATH,
            ARTIFACT_PATHS,PATH_OVERRIDES,automatic=RECIPE_PATH is None and WEIGHTS is None)
        report['paths']=paths
        assert not paths['errors'], '\n'.join(paths['errors'])
        assert len(test)>0 and test.id.is_unique and K==18
        if GPU:
            for gpu_id in range(C6_GPU_COUNT):
                budget_check()
                with torch.cuda.device(gpu_id):
                    probe=torch.ones((16,16),device=f'cuda:{gpu_id}')
                    assert float((probe@probe).sum().item())==4096.
                    torch.cuda.synchronize(gpu_id)
                    report['gpus'].append(dict(index=gpu_id,name=torch.cuda.get_device_name(gpu_id),
                        total_gb=round(torch.cuda.get_device_properties(gpu_id).total_memory/2**30,2)))
                    del probe
        sample=test.text.iloc[:PREFLIGHT_ROWS].tolist()
        for path,weight in zip(ARTIFACT_PATHS,SELECTED_WEIGHTS):
            if weight==0: continue
            budget_check();started=time.monotonic()
            prob=predict_artifact(path,sample,PATH_OVERRIDES,C6_INFERENCE_OPTIONS)
            validate_c6_probabilities(prob,len(sample),K)
            report['components'].append(dict(path=path,weight=float(weight),smoke_rows=len(sample),
                probability_shape=list(prob.shape),seconds=round(time.monotonic()-started,3)))
        with tempfile.TemporaryDirectory(dir=EXPORT_DIR) as temp:
            probe=Path(temp)/'submission_probe.parquet'
            expected=pd.DataFrame({'id':test.id.iloc[:len(sample)].astype(str).tolist(),
                'model':[str(LABELS[0])]*len(sample)})
            expected.to_parquet(probe,index=False)
            actual=pd.read_parquet(probe)
            assert actual.equals(expected), 'Submission parquet round trip failed'
        report['status']='passed'
        print('PUBLISHED PREFLIGHT PASSED:',len(sample),'smoke rows; GPUs tested:',len(report['gpus']),flush=True)
        return report
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (EXPORT_DIR/'published_preflight.json').write_text(json.dumps(report,indent=2))
        if report['status']=='failed': export_cluster()

PUBLISHED_PREFLIGHT_REPORT=run_c6_published_preflight()
PUBLISHED_PREFLIGHT_SIGNATURE=PUBLISHED_PREFLIGHT_REPORT['signature']
PUBLISHED_PREFLIGHT_PASSED=True
'''

def build_submission():
    settings=r'''
# Paths and model-selection options come from the two cells above.
assert isinstance(globals().get('C6_PATH_REPORT'),dict) and not C6_PATH_REPORT['errors'], 'Run the path settings and verification cells first.'
DATA_DIR=C6_PATH_REPORT['competition_path']
BENCHMARK_ROWS=0
TRAIN_FINAL=False
MIN_FREE_GB=3
'''
    discovery=r'''
# Discover imported artifacts BEFORE selecting GPU/package requirements.
from pathlib import Path
import json, zipfile, os
_input=Path(INPUT_ROOT_PATH)
_output=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()/'cluster_outputs'
_unpacked=_output/'C6_imports';_unpacked.mkdir(parents=True,exist_ok=True)
import_roots=[Path(p) for p in OUTPUT_FOLDERS] or [_input]
archives=[Path(p) for p in IMPORT_ZIPS] or sorted({p for root in import_roots for p in root.rglob('C*_exports.zip')})
for i,archive in enumerate(archives):
    dest=_unpacked/(str(i)+'_'+archive.stem)
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target=(dest/entry.filename).resolve()
            assert target.is_relative_to(dest.resolve()), f'Unsafe archive member: {entry.filename}'
        z.extractall(dest)
    import_roots.append(dest)
if ARTIFACT_PATHS is None:
    found=[];seen=set()
    for root in import_roots:
        for meta_path in sorted(root.rglob('artifact.json')):
            meta=json.loads(meta_path.read_text())
            # Deduplicate the loose notebook output and ZIP copy of the same trained recipe.
            key=json.dumps([meta['kind'],meta['config'],meta['data_hash']],sort_keys=True)
            if key in seen: continue
            seen.add(key)
            assert meta['config'].get('stage')=='final', f'Only final artifacts may be submitted: {meta_path}'
            if RECIPE_PATH is None and WEIGHTS is None:
                trial=meta_path.parent.parent
                if not (trial/'dev_scores.npz').is_file() or not (trial/'metrics.json').is_file():
                    print('Skipping artifact without full development scores (pilot-only or incomplete):',meta_path.parent,flush=True)
                    continue
            found.append(str(meta_path.parent))
    ARTIFACT_PATHS=found
assert ARTIFACT_PATHS, 'Attach completed C1–C4 final artifacts with full development scores. To deliberately use a pilot, set ARTIFACT_PATHS explicitly and WEIGHTS=[1.0].'
ARTIFACT_METADATA=[]
GPU=False;ENABLED=[];MODELS={};EXTRA_INPUTS={}
for i,path in enumerate(ARTIFACT_PATHS):
    folder=Path(path)
    assert (folder/'artifact.json').is_file(), f'Missing artifact.json: {folder}'
    meta=json.loads((folder/'artifact.json').read_text());ARTIFACT_METADATA.append(meta)
    kind=meta['kind'];cfg=meta['config']
    required_files={
        'sklearn':['model.joblib'],'hierarchy':['model.joblib'],'frozen':['head.joblib'],
        'fewshot':['examples.joblib'],'rubric':['head.joblib'],
        'neural':['head.pt','backbone','tokenizer'],'generative':['adapter','tokenizer']}
    assert kind in required_files, f'Unsupported artifact type: {kind}'
    for file in required_files[kind]: assert (folder/file).exists(), f'Missing artifact file: {folder/file}'
    if kind not in ['sklearn','hierarchy']: GPU=True
    if kind=='generative' or (kind=='neural' and cfg.get('lora')): ENABLED.append('lora')
    if kind=='frozen' and (cfg.get('family') in ['gemma','style'] or any(s.get('family') in ['gemma','style'] for s in cfg.get('embedding_sources',[]))): ENABLED.append('sentence_transformers')
    if cfg.get('quantize'): QUANTIZE=True
    if kind in ['frozen','fewshot','rubric','generative'] or (kind=='neural' and cfg.get('lora')):
        paths=list(cfg.get('model_paths',[]))
        if cfg.get('model_path'): paths.append(cfg['model_path'])
        paths.extend(s['model_path'] for s in cfg.get('embedding_sources',[]))
        for j,old_path in enumerate(paths):
            current=PATH_OVERRIDES.get(old_path,old_path)
            assert Path(current).is_dir(), f'Attach base weights and map PATH_OVERRIDES[{old_path!r}] to their current path.'
            MODELS[f'artifact_{i}_base_{j}']=current
    if RECIPE_PATH is None and WEIGHTS is None:
        metrics=folder.parent/'metrics.json'
        scores=folder.parent/'dev_scores.npz'
        assert metrics.is_file() and scores.is_file(), f'Automatic selection needs full development metrics and dev_scores.npz beside {folder}. For a deliberately selected single pilot model, set WEIGHTS=[1.0] and ARTIFACT_PATHS explicitly.'
        EXTRA_INPUTS[f'component_{i}_metrics']=str(metrics)
        EXTRA_INPUTS[f'component_{i}_scores']=str(scores)
if RECIPE_PATH:
    assert Path(RECIPE_PATH).is_file(), f'Missing ensemble recipe: {RECIPE_PATH}'
    recipe=json.loads(Path(RECIPE_PATH).read_text())
    assert len(recipe['weights'])==len(ARTIFACT_PATHS)
    assert 'component_signatures' in recipe
elif WEIGHTS is not None:
    assert len(WEIGHTS)==len(ARTIFACT_PATHS) and min(WEIGHTS)>=0 and sum(WEIGHTS)>0
EXTRA_INPUTS.update({f'artifact_{i}':str(Path(p)/'artifact.json') for i,p in enumerate(ARTIFACT_PATHS)})
'''
    checks=r'''
import hashlib
_actual_hash=hashlib.sha256(json.dumps(tt[['id','prompt_id','text','model']].to_dict('records'),sort_keys=True,default=str).encode()).hexdigest()
assert all(meta['data_hash']==_actual_hash for meta in ARTIFACT_METADATA), 'Artifacts do not match attached training rows'
assert all(meta['labels']==sorted(tt.model.unique()) for meta in ARTIFACT_METADATA), 'Artifact class-order mismatch'
assert all(meta['data_hash']==ARTIFACT_METADATA[0]['data_hash'] for meta in ARTIFACT_METADATA), 'Artifacts use different training data'
if RECIPE_PATH is None and WEIGHTS is None:
    _splits=[]
    _ignore={'stage','folds','manifest','related_prompts','confirm_frozen_recipe','artifact_dir','path_overrides'}
    for path,meta in zip(ARTIFACT_PATHS,ARTIFACT_METADATA):
        with np.load(Path(path).parent/'dev_scores.npz',allow_pickle=False) as z:
            assert str(z['stage'])=='dev' and str(z['data_hash'])==_actual_hash
            assert np.array_equal(z['labels'],sorted(tt.model.unique()))
            _splits.append(str(z['split_hash']))
            dev_cfg=json.loads(str(z['config']))
            assert {k:v for k,v in dev_cfg.items() if k not in _ignore}=={k:v for k,v in meta['config'].items() if k not in _ignore}, 'Final artifact recipe differs from its development scores'
    assert len(set(_splits))==1, 'Compare models using the same grouped development splits'
# Load trusted CPU objects now so missing serialization classes/packages fail in this first cell.
'''
    # The custom sklearn transformers must exist in __main__ for joblib unpickling.
    tree=ast.parse(B.COMMON)
    declarations=[n for n in tree.body if (isinstance(n,ast.ClassDef) and n.name in ['StyleFeatures','NormalizeText'])
        or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FUNCTION_WORDS' for t in n.targets))]
    checks+= 'import re\n'+ast.unparse(ast.Module(body=declarations,type_ignores=[]))+'\n'
    fingerprint=next(n for n in ast.parse(B.NEURAL).body if isinstance(n,ast.FunctionDef) and n.name=='model_fingerprint')
    checks+=ast.unparse(fingerprint)+'\n'
    checks+=r'''
for path,meta in zip(ARTIFACT_PATHS,ARTIFACT_METADATA):
    if meta['kind'] in ['frozen','fewshot','rubric','generative'] or (meta['kind']=='neural' and meta['config'].get('lora')):
        for old_path,expected in meta.get('model_hashes',{}).items():
            current=PATH_OVERRIDES.get(old_path,old_path)
            assert model_fingerprint(current)==expected, f'Wrong base snapshot: {current}'
    for file in Path(path).glob('*.joblib'): joblib.load(file)
print('ARTIFACT IMPORTS:',ARTIFACT_PATHS,'\nModel path remapping:',PATH_OVERRIDES)
'''
    # Artifact discovery is part of the same first cell, before generic package imports/preflight.
    settings+=discovery+C4_RUNTIME_SETUP
    plan=r'''
try:
    assert PUBLISHED_PREFLIGHT_PASSED, 'Run the published preflight cell before full inference.'
    assert PUBLISHED_PREFLIGHT_SIGNATURE==c6_run_signature(), 'Settings changed after preflight; rerun selection and preflight.'
    weights=SELECTED_WEIGHTS;p=np.zeros((len(test),K))
    for path,weight in zip(ARTIFACT_PATHS,weights):
        if weight==0: continue
        budget_check();t=time.monotonic()
        component=predict_artifact(path,test.text.tolist(),PATH_OVERRIDES,C6_INFERENCE_OPTIONS)
        validate_c6_probabilities(component,len(test),K)
        p+=weight*component
        LEDGER.append({'artifact':path,'weight':float(weight),'seconds':time.monotonic()-t})
    validate_c6_probabilities(p,len(test),K)
    submission(p)
    (WORK/'selected_components.json').write_text(json.dumps({'paths':ARTIFACT_PATHS,'weights':weights.tolist()},indent=2))
    (WORK/'ledger.json').write_text(json.dumps(LEDGER,indent=2))
    # Kaggle expects this file in the root working directory.
    shutil.copy2(WORK/'submission.parquet',EXPORT_ROOT/'submission.parquet')
finally: export_cluster()
'''
    write_cluster('C6_submission','C6 — Import completed models and submit offline',False,settings,checks,plan,
        'Supports T4 ×2 batch-parallel inference for full neural models, ordinary LoRA, Qwen embeddings and decoder hidden features, with one-GPU fallback. CPU models remain on CPU; generative and quantized adapter inference remain single-GPU. Paths and a final published-run preflight are verified before submission inference. Default selection uses one best full-development model.',
        path_sections=[('markdown','## 1. Attachment paths and inference hardware\nEdit these paths after attaching your outputs. Empty OUTPUT_FOLDERS searches every attached input. Keep the C1/C2/C3 output directory structure intact. Select T4 ×2 in Kaggle settings for two-GPU neural inference.'),('code',C6_PATH_SETTINGS),('markdown','## 2. Verify attachment paths\nInspect eligible models, pilot-only skips, and required base checkpoints. This checks paths and metadata without importing ML packages or loading models.'),('code',C6_PATH_VERIFICATION),('markdown','## 3. Setup, dependencies and artifact validation\nPaths above are reused here. Continue only after PATH VERIFICATION PASSED.')],
        pre_inference_sections=[('markdown','## 4. Select components and configure GPU inference\nAutomatic selection chooses the best full-development balanced accuracy. Explicit weights or a recipe enable a deliberate blend. Saved training configurations are preserved.'),('code',C6_SELECTION),('markdown','## 5. Final path and preflight test for the published run\nThis always reruns under Save Version / Run All and scoring. Checks attachment paths again, performs a CUDA operation on each GPU in use, runs a small real prediction through every selected component, validates probabilities and a parquet round trip, and exports published_preflight.json. A failed check stops full inference.'),('code',C6_PUBLISHED_PREFLIGHT)])


if __name__=='__main__':
    build()
