"""Poster aggregation checks with explicitly synthetic interpreters, no GPU use."""
from contextlib import redirect_stdout
from io import StringIO
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from evaluation.scripts.language_diagnostics import model_input
from evaluation.scripts.qwen_poster import export_poster
from evaluation.scripts.qwen_workflow import SUITES,run_qwen_test
from src.llm_edit.colab_runtime import MODEL_PROFILES
from tests.test_language_evaluation import ControlledEngine,ROOT,decision


def controlled_factory(payload):
    cases=[case for _,filename in SUITES for case in json.loads((ROOT/'evaluation/datasets'/filename).read_text(encoding='utf-8'))]
    answers={model_input(case):decision(case['expected']) for case in cases}
    engine=ControlledEngine(payload,lambda text:(answers[text],dict(raw='CPU test double; not genuine Qwen output')))
    profile=MODEL_PROFILES[payload['model_profile']]
    engine.metadata=dict(test_double=True,model=profile['model'],model_revision=profile['revision'],
        backend='controlled',quantization='controlled',gpu='CPU test double',python_version='test',
        attention_implementation='controlled',grammar_policy='controlled',
        torch_version='test',cuda_version=None,packages={'controlled':'test'},generation_policy='test',settings={'controlled':True})
    return engine


class QwenPosterTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.output=Path(self.temporary.name)

    def execute(self,profiles=('qwen3-14b',),factory=controlled_factory,run_full=True):
        with redirect_stdout(StringIO()):
            return run_qwen_test(ROOT,self.output,list(profiles),run_full=run_full,factory=factory,make_plots=False)

    def test_poster_combines_116_cases_and_keeps_all_models_and_splits(self):
        def factory(payload):
            engine=controlled_factory(payload)
            if payload['model_profile']=='qwen3-14b':
                original=engine.answer
                def answer(text):
                    result,details=original(text)
                    if text=='Neuer Wunsch: Die Nase breiter':
                        return None,dict(raw='truncated synthetic output',error='no eos',failure_kind='output_token_limit')
                    if text=='Neuer Wunsch: Die gesamte Nase ein wenig schmaler':
                        result['action']['direction']='increase'
                    return result,details
                engine.answer=answer
            return engine
        result=self.execute(tuple(MODEL_PROFILES),factory)
        data=json.loads((result['poster']/'poster-results.json').read_text(encoding='utf-8'))
        self.assertEqual(data['planned_cases'],116);self.assertEqual(data['unique_inputs'],115)
        self.assertEqual(data['split_counts'],{'known_regression':104,'development':12})
        self.assertEqual([row['exact'] for row in data['rows']],[116,116,114])
        last=data['rows'][-1]
        self.assertEqual((last['invalid'],last['semantic_errors'],last['evaluated']),(1,1,116))
        self.assertAlmostEqual(last['exact_rate'],114/116)
        self.assertTrue(data['all_models_complete']);self.assertTrue(data['synthetic_data'])
        self.assertTrue(data['conditions_verified']);self.assertFalse(data['semantic_comparison_ready'])
        with (result['poster']/'poster-by-suite.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual([int(row['planned']) for row in rows],[74,20,22]*3)
        with ZipFile(result['archive']) as archive:
            self.assertIn('poster/poster-table.csv',archive.namelist())
            self.assertIn('poster/poster-by-split.csv',archive.namelist())
            self.assertIn('poster/poster-errors.csv',archive.namelist())

    def test_invalid_controls_do_not_remove_a_model_from_full_poster_test(self):
        engine=None
        def factory(payload):
            nonlocal engine
            engine=controlled_factory(payload)
            engine.answer=lambda _:(None,dict(raw='synthetic invalid',error='controlled failure',failure_kind='output_validation_error'))
            return engine
        result=self.execute(factory=factory)
        self.assertEqual(len(engine.calls),121)
        row=json.loads((result['poster']/'poster-results.json').read_text(encoding='utf-8'))['rows'][0]
        self.assertEqual((row['evaluated'],row['invalid'],row['exact_rate']),(116,116,0))
        self.assertEqual(row['status'],'Keine gültige Ausgabe – Ursache prüfen')
        self.assertEqual(result['models'][0]['status'],'completed_with_errors')

    def test_failed_loads_remain_visible_without_fabricated_zero_percent_score(self):
        def fail(_):raise RuntimeError('controlled cache missing')
        result=self.execute(tuple(MODEL_PROFILES),fail)
        data=json.loads((result['poster']/'poster-results.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data['rows']),3);self.assertFalse(data['all_models_complete'])
        for row in data['rows']:
            self.assertEqual((row['evaluated'],row['missing'],row['invalid']),(0,116,0))
            self.assertIsNone(row['exact_rate']);self.assertIn('cache missing',row['runtime_error'])
        with (result['poster']/'poster-table.csv').open(encoding='utf-8-sig',newline='') as stream:
            self.assertTrue(all(row['Erfolgsquote (%)']=='' for row in csv.DictReader(stream)))

    def test_partial_run_has_no_complete_score_and_diagnostics_are_excluded(self):
        result=self.execute()
        path=result['output']/'language/qwen3-14b.json'
        report=json.loads(path.read_text(encoding='utf-8'));report['results']=report['results'][:2]
        path.write_text(json.dumps(report),encoding='utf-8')
        with redirect_stdout(StringIO()):data=export_poster(result['output'],make_plots=False)
        row=data['rows'][0]
        self.assertEqual((row['evaluated'],row['exact'],row['missing']),(44,44,72))
        self.assertIsNone(row['exact_rate']);self.assertFalse(row['complete'])

    def test_poster_rejects_mixed_conditions_or_modified_expectations(self):
        result=self.execute()
        path=result['output']/'language/qwen3-14b.json'
        original=json.loads(path.read_text(encoding='utf-8'))
        for key in ('gpu','system_prompt','expected','cases_sha256'):
            report=json.loads(json.dumps(original))
            if key=='gpu':report['model_metadata']['gpu']='different GPU'
            elif key=='system_prompt':report['inference_integrity']['system_prompt']='different hash'
            elif key=='expected':report['results'][0]['expected']['intensity']='strong'
            else:report['cases_sha256']='different cases'
            path.write_text(json.dumps(report),encoding='utf-8')
            with self.assertRaises(ValueError):export_poster(result['output'],make_plots=False)

    def test_diagnosis_is_not_accepted_as_a_poster_measurement(self):
        result=self.execute(run_full=False)
        self.assertIsNone(result['poster'])
        with self.assertRaisesRegex(ValueError,'Kurzdiagnose'):export_poster(result['output'],make_plots=False)


if __name__=='__main__':unittest.main()
