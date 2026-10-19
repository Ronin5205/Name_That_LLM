"""Validate bundle syntax, first-cell contracts and deadline/export handling without ML training."""
from pathlib import Path
import ast
import gc
import importlib.util
import json
import tempfile
import time
import zipfile
from unittest.mock import patch
import nbformat

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('clusters',ROOT/'tools/build_clusters.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def main():
    # Exercise C4's environment repair without changing local packages.
    for enabled, installed, loaded, removes, fails in [
        (['hidden'], '0.10.0', False, False, False),
        (['lora'], None, False, False, False),
        (['lora'], '0.16.0', False, False, False),
        (['lora'], '0.10.0', False, True, False),
        (['lora'], '0.10.0', True, False, True),
    ]:
        with patch('importlib.metadata.version') as version, \
             patch('subprocess.run') as uninstall, \
             patch('importlib.util.find_spec', return_value=None), \
             patch.dict('sys.modules', {'peft': object()} if loaded else {}):
            if installed is None:
                version.side_effect = module.importlib.metadata.PackageNotFoundError('torchao')
            else:
                version.return_value = installed
            try:
                exec(module.C4_RUNTIME_SETUP, {'ENABLED': enabled})
            except RuntimeError as exc:
                assert fails and 'Restart the Kaggle session' in str(exc)
            else:
                assert not fails
            assert uninstall.called == removes
            if removes:
                assert uninstall.call_args.args[0][1:] == ['-m', 'pip', 'uninstall', '-y', 'torchao']
                assert uninstall.call_args.kwargs == {'check': True}
    notebooks=sorted((ROOT/'notebooks').glob('C*.ipynb'))
    assert len(notebooks)==6
    for path in notebooks:
        nb=nbformat.read(path,as_version=4)
        nbformat.validate(nb)
        assert any(c.cell_type=='code' for c in nb.cells)
        first=next(c.source for c in nb.cells if c.cell_type=='code' and 'PACKAGE_IMPORTS=' in c.source)
        for phrase in ['INPUTS=','EXPORTS=','PACKAGE_IMPORTS=','to_parquet(probe','EXTRA_SCHEMAS','DATA_DIR','MIN_FREE_GB']:
            assert phrase in first,(path.name,phrase)
        assert 'HOURS=9' in first if path.name.startswith('C6') else 'HOURS=12' in first
        for cell in nb.cells:
            if cell.cell_type=='code':
                compile(cell.source,str(path),'exec')
                assert not cell.outputs and cell.execution_count is None
        # Every generated implementation loop contains the cooperative deadline check.
        helpers=ast.parse(next(c.source for c in nb.cells if c.cell_type=='code' and 'def neural_fit_predict(' in c.source))
        for node in ast.walk(helpers):
            if isinstance(node,(ast.For,ast.While)):
                assert isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Call)
                assert isinstance(node.body[0].value.func,ast.Name) and node.body[0].value.func.id=='budget_check'
        # Check code stored in plan strings, as that will be executed later by the driver.
        plan=ast.parse(nb.cells[-1].source)
        for node in ast.walk(plan):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['IMPL','IMPLEMENTATIONS','EXACT_IMPLEMENTATION'] for t in node.targets):
                sources=ast.literal_eval(node.value)
                sources=sources.values() if isinstance(sources,dict) else [sources]
                for source in sources: compile(source,'<embedded-approach>','exec')

    # Model setup uses direct paths without discovery, file checks or eager loading.
    for path in notebooks:
        nb=nbformat.read(path,as_version=4)
        first=next(c.source for c in nb.cells if c.cell_type=='code' and 'PACKAGE_IMPORTS=' in c.source)
        assert 'resolve_model' not in first and 'SMOKE_TEST_MODELS' not in first
        assert 'AutoConfig' not in first and 'modules.json' not in first
        assert "rglob('config.json')" not in first
        if path.name.startswith(('C2','C3','C5')):
            assert '/kaggle/input/YOUR-' in first
        if path.name.startswith('C4'):
            assert '/kaggle/input/models/qwen-lm/qwen-3/transformers/0.6b/1' in first
            assert first.index("'pip', 'uninstall'") < first.index("importlib.import_module(module)")
        if path.name.startswith('C3'):
            assert "ENCODER_HANDLE='answer-ai/modernbert/pytorch/base/2'" in first
            assert "MODELS={'encoder':kagglehub.model_download(ENCODER_HANDLE)}" in first
    embedding_nb=nbformat.read(ROOT/'notebooks/C2_frozen_embeddings.ipynb',as_version=4)
    tree=ast.parse(embedding_nb.cells[1].source)
    dependency_if=next(n for n in tree.body if isinstance(n,ast.If) and "CLUSTER.startswith('C2')" in ast.unparse(n.test))
    predicate=compile(ast.Expression(body=dependency_if.test),'<optional-dependencies>','eval')
    assert not eval(predicate,dict(CLUSTER='C2_frozen_embeddings',MODELS={'qwen_embedding':None},ENABLED=['embeddings']))
    assert eval(predicate,dict(CLUSTER='C2_frozen_embeddings',MODELS={'gemma_embedding':None},ENABLED=['embeddings']))

    submission_nb=nbformat.read(ROOT/'notebooks/C6_submission.ipynb',as_version=4)
    submission_setup=next(c.source for c in submission_nb.cells if c.cell_type=='code' and 'PACKAGE_IMPORTS=' in c.source)
    discovery=next(n for n in ast.parse(submission_setup).body
        if isinstance(n,ast.If) and ast.unparse(n.test)=='ARTIFACT_PATHS is None')
    discovery_code=compile(ast.Module(body=[discovery],type_ignores=[]),'<artifact-discovery>','exec')
    verify_function=next(n for n in ast.parse(module.C6_PATH_VERIFICATION).body if isinstance(n,ast.FunctionDef) and n.name=='verify_c6_paths')
    verify_ns=dict(Path=Path,json=json,zipfile=zipfile)
    exec(compile(ast.Module(body=[verify_function],type_ignores=[]),'<verify-paths>','exec'),verify_ns)
    verify=verify_ns['verify_c6_paths']
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        root=Path(temp)
        for name,full in [('full',True),('pilot',False)]:
            trial=root/name;artifact=trial/'artifact';artifact.mkdir(parents=True)
            (artifact/'artifact.json').write_text(json.dumps(dict(kind='sklearn',config=dict(stage='final',name=name),data_hash='same')))
            (trial/'metrics.json').write_text('{}')
            (trial/('dev_scores.npz' if full else 'pilot_scores.npz')).touch()
        ns=dict(ARTIFACT_PATHS=None,RECIPE_PATH=None,WEIGHTS=None,import_roots=[root,root],json=json)
        exec(discovery_code,ns)
        assert ns['ARTIFACT_PATHS']==[str(root/'full'/'artifact')], ns['ARTIFACT_PATHS']
        # Explicit weighting can still deliberately include a final pilot model.
        ns.update(ARTIFACT_PATHS=None,WEIGHTS=[.5,.5])
        exec(discovery_code,ns)
        assert len(ns['ARTIFACT_PATHS'])==2
        competition=root/'competition';competition.mkdir()
        for filename in ['train.csv','test.csv']: (competition/filename).touch()
        report=verify(root,[],[],competition)
        assert not report['errors'],report
        assert [a['eligible'] for a in report['artifacts']]==[True,False]
        assert verify(root,[root/'missing'],[],competition)['errors']
        assert verify(root,[],[],root/'missing-competition')['errors']
        base_model=root/'base-model';base_model.mkdir()
        frozen=root/'frozen'/'artifact';frozen.mkdir(parents=True)
        (frozen/'artifact.json').write_text(json.dumps(dict(kind='frozen',config=dict(stage='final',model_paths=['old-base']),data_hash='same')))
        (frozen.parent/'metrics.json').write_text('{}');(frozen.parent/'dev_scores.npz').touch()
        assert any('Missing base model:' in e for e in verify(root,[],[],competition)['errors'])
        report=verify(root,[],[],competition,path_overrides={'old-base':str(base_model)})
        assert not report['errors'],report
        archive=root/'C1_exports.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for file in (root/'full').rglob('*'):
                if file.is_file(): z.write(file,file.relative_to(root).as_posix())
        # An archive-only input can be verified without extracting it.
        empty=root/'empty';empty.mkdir()
        report=verify(empty,[],[archive],competition)
        assert not report['errors'] and len(report['artifacts'])==1,report
        assert verify(empty,[],[root/'missing.zip'],competition)['errors']

    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        work=Path(temp)/'C_test';work.mkdir()
        (work/'completed_fold.json').write_text('{"status":"completed"}')
        ns=dict(time=time,Path=Path,json=json,zipfile=zipfile,gc=gc,
            EXPORT_ROOT=Path(temp),EXPORT_DIR=work,WORK=work,CLUSTER='C_test',
            DEADLINE=time.monotonic()-1,RESERVE_SECONDS=0,GPU=False,TRAIN_FINAL=False)
        exec(module.RUNTIME,ns)
        try: ns['budget_check']()
        except ns['BudgetExceeded']: pass
        else: raise AssertionError('Expired budget was not enforced')
        # Catching budget exhaustion must still create an archive with completed work.
        ns['cluster_run']([({'name':'too_late','stage':'dev'},'')])
        archive=Path(temp)/'C_test_exports.zip'
        assert archive.is_file()
        with zipfile.ZipFile(archive) as z:
            assert 'completed_fold.json' in z.namelist() and 'plan.json' in z.namelist()

    # This workstation lacks sklearn/pyarrow: verify immediate aggregate import failure,
    # before any expensive implementation or output is invoked.
    import importlib.util
    if importlib.util.find_spec('sklearn') is None:
        nb=nbformat.read(notebooks[0],as_version=4)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            source=nb.cells[1].source.replace("EXPORT_ROOT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()/'cluster_outputs'",f'EXPORT_ROOT=Path({temp!r})')
            try: exec(compile(source,'<first-cell>','exec'),{})
            except RuntimeError as exc:
                assert 'PREFLIGHT FAILED' in str(exc) and 'scikit-learn' in str(exc)
            else: raise AssertionError('Missing dependencies did not fail in the first cell')
    print('PASS: six bundle schemas/syntax, explicit model paths without model preflight, optional dependency selection, embedded approach syntax, first-cell dependency failure, deadline stop and preserved export ZIP.')
    print('NOT RUN: full ML training/GPU benchmarks; completion within 12 hours depends on selected hardware/configuration.')


if __name__=='__main__': main()
