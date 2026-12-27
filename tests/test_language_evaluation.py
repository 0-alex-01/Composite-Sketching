"""CPU checks of scoring and failure retention; no measured model-quality claim."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from evaluation.scripts.compare_language_reports import compare
from evaluation.scripts.language_diagnostics import model_input,score_case,summary
from evaluation.scripts.language_evaluation import run
from evaluation.scripts.qwen_workflow import CONTROL_IDS,SUITES,run_qwen_test
from src.face_actions.prepare_colab import build_payload

ROOT=Path(__file__).resolve().parents[1]


def decision(expected):
    if isinstance(expected,dict):
        return dict(schema_version=1,status='edit',action=deepcopy(expected),reason=None,question=None)
    status,reason=expected
    return dict(schema_version=1,status=status,action=None,reason=reason,
                question='Welche konkrete Änderung meinst du?' if status=='clarify' else None)


class ControlledEngine:
    """Explicit test double, never a substitute for real Qwen inference."""
    metadata={'test_double':True,'model':'controlled-test-double'}

    def __init__(self,payload,answer):
        self.payload=payload;self.answer=answer;self.calls=[]

    def interpret(self,text):
        self.calls.append(text)
        return self.answer(text)


class LanguageEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.output=Path(self.temporary.name)
        self.cases=json.loads((ROOT/'evaluation/datasets'/SUITES[0][1]).read_text(encoding='utf-8'))
        self.payload=build_payload()

    def quiet(self,fn,*args,**kwargs):
        with redirect_stdout(StringIO()):return fn(*args,**kwargs)

    def test_missing_decision_keeps_original_raw_answer_and_runtime_error(self):
        evidence=dict(raw='{"schema_version":1,',error='Tokenlimit erreicht',
                      failure_kind='output_token_limit',output_tokens=384)
        engine=ControlledEngine(self.payload,lambda _: (None,evidence))
        row=score_case(engine,self.cases[0])
        self.assertEqual(row['details'],evidence)
        self.assertEqual(row['error'],'Tokenlimit erreicht')
        self.assertEqual(row['failure_kind'],'output_token_limit')
        self.assertFalse(row['schema_valid']);self.assertFalse(row['passed'])

    def test_runtime_contract_and_semantic_errors_are_distinct(self):
        def fail(_):raise RuntimeError('CUDA controlled failure')
        engines=[ControlledEngine(self.payload,fail),
                 ControlledEngine(self.payload,lambda _: ({'status':'edit'},dict(raw='invalid contract'))),
                 ControlledEngine(self.payload,lambda _: (decision(self.cases[1]['expected']),dict(raw='valid but wrong')))]
        rows=[score_case(engine,self.cases[0]) for engine in engines]
        self.assertEqual([r['failure_kind'] for r in rows],['inference_error','validation_error','semantic_mismatch'])
        self.assertEqual(rows[1]['details']['raw'],'invalid contract')
        self.assertTrue(rows[2]['schema_valid']);self.assertFalse(rows[2]['passed'])
        self.assertIn('direction',[r['field'] for r in rows[2]['field_differences']])
        counts=summary(rows)
        self.assertEqual((counts['valid_outputs'],counts['invalid_outputs'],counts['semantic_errors'],counts['inference_errors']),(1,2,1,1))

    def test_all_116_original_expected_decisions_pass_the_unchanged_strict_score(self):
        total=0
        for folder,filename in SUITES:
            path=ROOT/'evaluation/datasets'/filename
            original=path.read_bytes();cases=json.loads(original)
            answers={model_input(case):decision(case['expected']) for case in cases}
            engine=ControlledEngine(self.payload,lambda text:(answers[text],dict(raw='controlled expected answer')))
            report=self.quiet(run,'qwen3-14b',path,self.output/folder,engine=engine,make_plots=False)
            self.assertEqual(report['passed'],len(cases));self.assertEqual(report['valid_outputs'],len(cases))
            self.assertEqual(report['invalid_outputs'],0);self.assertEqual(path.read_bytes(),original)
            self.assertEqual(report['inference_integrity']['system_prompt'],self.payload['integrity']['system_prompt'])
            total+=len(cases)
        self.assertEqual(total,116)

    def test_saved_report_retains_each_failed_answer_without_regrading(self):
        engine=ControlledEngine(self.payload,lambda _: (None,dict(raw='broken',error='original error',failure_kind='output_validation_error')))
        cases_path=self.output/'cases.json';cases_path.write_text(json.dumps(self.cases[:2]),encoding='utf-8')
        report=self.quiet(run,'qwen3-14b',cases_path,self.output,engine=engine,make_plots=False)
        saved=json.loads((self.output/'qwen3-14b.json').read_text(encoding='utf-8'))
        self.assertEqual(report,saved)
        self.assertEqual((saved['passed'],saved['total'],saved['invalid_outputs']),(0,2,2))
        self.assertEqual(saved['status'],'completed_with_errors')
        self.assertTrue(all(row['details']['raw']=='broken' and row['error']=='original error' for row in saved['results']))

    def test_diagnostic_only_failure_still_exports_raw_answers(self):
        engine=ControlledEngine(self.payload,lambda _: (None,dict(raw='truncated output',error='no eos',failure_kind='output_without_eos')))
        result=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],run_full=False,factory=lambda _:engine)
        self.assertEqual(len(engine.calls),len(CONTROL_IDS))
        self.assertEqual(result['models'][0]['status'],'diagnostic_failed')
        self.assertFalse((result['output']/'language').exists())
        with ZipFile(result['archive']) as archive:
            report=json.loads(archive.read('diagnostics/qwen3-14b.json'))
            self.assertTrue(all(row['details']['raw']=='truncated output' for row in report['results']))
            for _,filename in SUITES:
                self.assertEqual(archive.read('cases/'+filename),(ROOT/'evaluation/datasets'/filename).read_bytes())
            self.assertIn('payload.json',archive.namelist());self.assertIn('run-info.json',archive.namelist())

    def test_valid_but_wrong_control_answers_do_not_gate_or_improve_full_score(self):
        wrong=dict(tool='color',operation='recolor',region='hair',color='gray',intensity='small',selection='all',reference='current')
        engine=ControlledEngine(self.payload,lambda _: (decision(wrong),dict(raw='controlled wrong answer')))
        def no_plots(*args,**kwargs):return run(*args,**dict(kwargs,make_plots=False))
        def compare_no_plots(*args,**kwargs):return compare(*args,**dict(kwargs,make_plots=False))
        with patch('evaluation.scripts.qwen_workflow.run',side_effect=no_plots), \
             patch('evaluation.scripts.compare_language_reports.compare',side_effect=compare_no_plots):
            result=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],run_full=True,factory=lambda _:engine,make_plots=False)
        state=result['models'][0]
        self.assertEqual(state['diagnostic_exact'],0);self.assertEqual(state['diagnostic_valid'],5)
        self.assertEqual(state['status'],'completed');self.assertEqual(len(engine.calls),121)
        self.assertEqual(sum(r['total'] for r in state['suites'].values()),116)
        with ZipFile(result['archive']) as archive:
            self.assertIn('dialogue-v15/comparison/comparison.csv',archive.namelist())

    def test_model_load_failure_is_archived_with_original_traceback(self):
        def fail(_):raise RuntimeError('controlled cache missing')
        result=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],factory=fail)
        self.assertEqual(result['models'][0]['status'],'error')
        with ZipFile(result['archive']) as archive:
            info=json.loads(archive.read('run-info.json'))
            self.assertEqual(info['models'][0]['error'],'controlled cache missing')
            self.assertIn('RuntimeError',info['models'][0]['traceback'])

    def test_comparison_export_failure_does_not_discard_single_reports(self):
        engine=ControlledEngine(self.payload,lambda _: (decision(self.cases[0]['expected']),dict(raw='controlled answer')))
        with patch('evaluation.scripts.qwen_workflow.run',side_effect=lambda *a,**k:run(*a,**dict(k,make_plots=False))), \
             patch('evaluation.scripts.compare_language_reports.compare',side_effect=ValueError('controlled comparison failure')):
            result=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],run_full=True,factory=lambda _:engine,make_plots=False)
        with ZipFile(result['archive']) as archive:
            info=json.loads(archive.read('run-info.json'))
            self.assertEqual(len(info['comparison_errors']),3)
            self.assertIn('language/qwen3-14b.json',archive.namelist())

    def test_short_diagnosis_is_default_and_runs_keep_separate_folders(self):
        factory=lambda payload:ControlledEngine(payload,lambda _: (decision(self.cases[0]['expected']),{}))
        first=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],factory=factory)
        second=self.quiet(run_qwen_test,ROOT,self.output,['qwen3-14b'],factory=factory)
        self.assertEqual(first['models'][0]['status'],'diagnostic_only')
        self.assertNotEqual(first['output'],second['output']);self.assertTrue(first['archive'].is_file())

    def test_comparison_rejects_different_cases_versions_or_known_integrity(self):
        base=dict(backend='test',cases_sha256='same',interpreter_version='v1',
                  inference_integrity=dict(system_prompt='a',schema='b',contract_source='c'),
                  results=[dict(id='L01',seconds=.1,schema_valid=True,passed=True)])
        first=self.output/'first.json';first.write_text(json.dumps(base),encoding='utf-8')
        for change in (dict(cases_sha256='other'),dict(interpreter_version='v2'),
                       dict(results=[dict(id='L02',seconds=.1,schema_valid=True,passed=True)]),
                       dict(inference_integrity=dict(base['inference_integrity'],system_prompt='other'))):
            second=self.output/'second.json';second.write_text(json.dumps(dict(base,**change)),encoding='utf-8')
            with self.assertRaises(ValueError):compare([first,second],self.output/'comparison',make_plots=False)

    def test_comparison_counts_invalid_and_semantic_errors_without_removing_cases(self):
        engine=ControlledEngine(self.payload,lambda _: (None,dict(error='controlled error')))
        cases_path=self.output/'cases.json';cases_path.write_text(json.dumps(self.cases[:2]),encoding='utf-8')
        self.quiet(run,'qwen3-14b',cases_path,self.output,engine=engine,make_plots=False)
        rows=compare([self.output/'qwen3-14b.json'],self.output/'comparison',make_plots=False)
        self.assertEqual((rows[0]['count'],rows[0]['exact'],rows[0]['invalid_outputs'],rows[0]['semantic_errors']),(2,0,2,0))
        self.assertTrue(rows[0]['inference_integrity_verified'])
        self.assertIsNone(rows[0]['median_valid_seconds'])

    def test_notebook_defaults_to_full_poster_test_and_mounts_cache_before_inference(self):
        from evaluation.scripts.build_notebooks import build
        notebook=build('qwen')
        cells=[''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code']
        settings=next(cell for cell in cells if cell.startswith('RUN_MODELS='))
        namespace={};exec(compile(settings,'settings','exec'),namespace)
        self.assertTrue(namespace['RUN_MODELS']);self.assertTrue(namespace['RUN_FULL_EVALUATION'])
        self.assertEqual(namespace['MODEL_PROFILES'],['qwen2.5-1.5b','qwen3-4b','qwen3-14b']);self.assertTrue(namespace['USE_DRIVE'])
        self.assertTrue(namespace['ALLOW_MODEL_DOWNLOAD'])
        self.assertEqual(namespace['MODEL_CACHE_ROOT'],'/content/model-cache')
        self.assertTrue(namespace['RESULTS_ROOT'].startswith('/content/drive/'))
        events=[];colab=ModuleType('google.colab')
        colab.drive=SimpleNamespace(mount=lambda _:events.append('mount'))
        google=ModuleType('google');google.colab=colab
        namespace.update(RUN_MODELS=True,PROJECT=ROOT,SHA256='source-test')
        def caches(path):
            self.assertEqual(path,'/content/model-cache')
            events.append('cache');return {'HF_HUB_CACHE':'controlled-cache'}
        def execute(*args,**kwargs):events.append('inference');return dict(archive='controlled.zip')
        model_cell=next(cell for cell in cells if cell.startswith('if RUN_MODELS:\n'))
        with patch.dict('sys.modules',{'google':google,'google.colab':colab}), \
             patch('src.integrated_prototype.colab_setup.configure_caches',side_effect=caches), \
             patch('evaluation.scripts.qwen_workflow.run_qwen_test',side_effect=execute) as workflow:
            self.quiet(exec,compile(model_cell,'model-cell','exec'),namespace)
        self.assertEqual(events,['mount','cache','inference'])
        self.assertTrue(workflow.call_args.kwargs['run_full'])
        self.assertTrue(workflow.call_args.kwargs['allow_download'])

    def test_notebook_rejects_drive_paths_when_drive_is_disabled(self):
        from evaluation.scripts.build_notebooks import build
        cells=[''.join(cell['source']) for cell in build('qwen')['cells'] if cell['cell_type']=='code']
        model_cell=next(cell for cell in cells if cell.startswith('if RUN_MODELS:\n'))
        namespace=dict(RUN_MODELS=True,USE_DRIVE=False,MODEL_CACHE_ROOT='/content/drive/MyDrive/cache',RESULTS_ROOT='/content/results')
        with patch('evaluation.scripts.qwen_workflow.run_qwen_test') as workflow:
            with self.assertRaisesRegex(ValueError,'Ohne Drive'):exec(compile(model_cell,'model-cell','exec'),namespace)
        workflow.assert_not_called()


if __name__=='__main__':unittest.main()
