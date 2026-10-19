"""Validate C6 selection and published-preflight gates without loading ML models."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('clusters',ROOT/'tools/build_clusters.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
NB=json.loads((ROOT/'notebooks/C6_submission.ipynb').read_text())
FINAL_PLAN=''.join(NB['cells'][-1]['source'])


class SubmissionChecks(unittest.TestCase):
    def test_actual_completed_output_selection(self):
        paths=[str(p.parent) for p in sorted((ROOT/'Output_Notebooks').rglob('artifact.json'))
               if (p.parent.parent/'dev_scores.npz').exists()]
        self.assertEqual(len(paths),3)
        metadata=[json.loads((Path(p)/'artifact.json').read_text()) for p in paths]
        ns=dict(Path=Path,json=json,np=np,ARTIFACT_PATHS=paths,ARTIFACT_METADATA=metadata,
                DATA_HASH=metadata[0]['data_hash'],LABELS=np.array(metadata[0]['labels']),
                RECIPE_PATH=None,WEIGHTS=None,PATH_OVERRIDES={},
                GPU=True,USE_TWO_GPUS=True,INFERENCE_BATCH_PER_GPU=16,
                INFERENCE_ATTENTION='sdpa',PREFLIGHT_ROWS=4,
                torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:2)),
                digest=lambda obj:json.dumps(obj,sort_keys=True))
        exec(builder.C6_SELECTION,ns)
        selected=[p for p,w in zip(paths,ns['SELECTED_WEIGHTS']) if w>0]
        self.assertEqual(selected,[str(ROOT/'Output_Notebooks/C1/style_combined/artifact')])
        self.assertEqual(ns['C6_INFERENCE_OPTIONS']['gpu_count'],2)
        original=ns['c6_run_signature']()
        ns['C6_INFERENCE_OPTIONS']['gpu_count']=1
        self.assertNotEqual(original,ns['c6_run_signature']())
        # Explicitly choosing C3 changes inference, without inventing a blend.
        ns['WEIGHTS']=[float('/C3/' in p.replace('\\','/')) for p in paths]
        exec(builder.C6_SELECTION,ns)
        self.assertEqual(sum(ns['SELECTED_WEIGHTS']),1.)
        self.assertTrue(any('/C3/' in p.replace('\\','/') and w==1 for p,w in zip(paths,ns['SELECTED_WEIGHTS'])))

    def preflight_namespace(self, root):
        artifact=ROOT/'Output_Notebooks/C1/style_combined/artifact'
        competition=root/'competition';competition.mkdir()
        for filename in ['train.csv','test.csv']: (competition/filename).touch()
        labels=json.loads((artifact/'artifact.json').read_text())['labels']
        ns=dict(Path=Path,json=json,zipfile=zipfile,np=np,pd=pd,time=time,tempfile=tempfile,
            INPUT_ROOT_PATH=str(ROOT/'Output_Notebooks'),OUTPUT_FOLDERS=[],IMPORT_ZIPS=[],
            COMPETITION_PATH=str(competition),ARTIFACT_PATHS=[str(artifact)],PATH_OVERRIDES={},
            RECIPE_PATH=None,WEIGHTS=None,EXPORT_DIR=root,GPU=False,K=18,LABELS=np.array(labels),
            PREFLIGHT_ROWS=4,C6_INFERENCE_OPTIONS=dict(gpu_count=1,batch_per_gpu=16,attn_implementation='sdpa'),
            SELECTED_WEIGHTS=np.array([1.]),test=pd.DataFrame(dict(id=['a','b','c'],text=['x','y','z'])),
            c6_run_signature=lambda:'signature',versions=lambda:{'test':'stub'},
            budget_check=Mock(),export_cluster=Mock(),
            predict_artifact=Mock(return_value=np.full((3,18),1/18)))
        functions=[]
        for source in [builder.C6_PATH_VERIFICATION,builder.C6_PUBLISHED_PREFLIGHT]:
            functions.extend(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef))
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<preflight-functions>','exec'),ns)
        return ns

    def test_probability_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            ns=self.preflight_namespace(Path(temp));validate=ns['validate_c6_probabilities']
            validate(np.full((3,18),1/18),3,18)
            for bad in [np.full((3,17),1/17),np.full((3,18),np.nan),np.full((3,18),-.1),np.full((3,18),.5)]:
                with self.assertRaises(AssertionError): validate(bad,3,18)

    def test_failed_smoke_stops_and_exports_report(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root=Path(temp);ns=self.preflight_namespace(root)
            ns['predict_artifact'].return_value=np.full((3,18),np.nan)
            with self.assertRaises(AssertionError): ns['run_c6_published_preflight']()
            report=json.loads((root/'published_preflight.json').read_text())
            self.assertEqual(report['status'],'failed')
            self.assertIn('Invalid probability',report['error'])
            ns['export_cluster'].assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'Real parquet smoke needs pyarrow')
    def test_successful_smoke_and_real_parquet(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root=Path(temp);ns=self.preflight_namespace(root)
            report=ns['run_c6_published_preflight']()
            self.assertEqual(report['status'],'passed')
            self.assertEqual(report['components'][0]['probability_shape'],[3,18])
            self.assertEqual(json.loads((root/'published_preflight.json').read_text())['status'],'passed')
            ns['export_cluster'].assert_not_called()

    def test_successful_preflight_control_flow_with_stubbed_serialization(self):
        # Exercise successful report writing without claiming a parquet-engine test.
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root=Path(temp);ns=self.preflight_namespace(root)
            def stub_write(frame,path,index=False): frame.to_pickle(path)
            with patch.object(pd.DataFrame,'to_parquet',stub_write), patch.object(pd,'read_parquet',pd.read_pickle):
                report=ns['run_c6_published_preflight']()
            self.assertEqual(report['status'],'passed')
            self.assertEqual(report['signature'],'signature')
            self.assertEqual(report['components'][0]['smoke_rows'],3)
            ns['predict_artifact'].assert_called_once_with(ns['ARTIFACT_PATHS'][0],['x','y','z'],{},ns['C6_INFERENCE_OPTIONS'])
            ns['export_cluster'].assert_not_called()

    def test_full_inference_requires_current_preflight(self):
        for passed,stored,current in [(False,'x','x'),(True,'old','changed')]:
            exported=Mock();predict=Mock()
            ns=dict(PUBLISHED_PREFLIGHT_PASSED=passed,PUBLISHED_PREFLIGHT_SIGNATURE=stored,
                c6_run_signature=lambda:current,export_cluster=exported,predict_artifact=predict)
            with self.assertRaises(AssertionError): exec(FINAL_PLAN,ns)
            predict.assert_not_called();exported.assert_called_once()


if __name__=='__main__': unittest.main()
