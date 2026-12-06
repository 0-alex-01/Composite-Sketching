"""Intent validation and adapters, with explicitly substituted language inference."""
import copy
from io import BytesIO
from io import StringIO
from contextlib import redirect_stdout
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

from src.face_actions.contract import validate,decode_semantic,schema,PROMPT_VERSION
from src.face_actions.plans import plan_for
from src.face_actions.prepare_colab import build_payload,build_notebook,bundle
from src.face_actions.check import CASES,run_check,review_report,compare_decision
from src.face_actions.http_service import start_service
from src.face_actions.remote import RemoteActions
from src.llm_edit.colab_runtime import contract_for,MODEL_ID,MODEL_REVISION
from src.appearance.service import AppearanceService,mask_payload
from tests.test_appearance import sample,png,wait

CASES_DATA=json.loads(CASES.read_text(encoding='utf8'))


def decision(case):
    expected=case['expected']
    if isinstance(expected,dict):return dict(schema_version=1,status='edit',action=copy.deepcopy(expected),reason=None,question=None)
    status,reason=expected
    return dict(schema_version=1,status=status,action=None,reason=reason,
        question='Welche konkrete Änderung meinst du?' if status=='clarify' else None)


class ControlledEngine:
    """Test double only. Never used by production code or a claimed GPU report."""
    payload=build_payload()
    metadata=dict(model=MODEL_ID,model_revision=MODEL_REVISION,test_double=True)
    def interpret(self,text):
        value=decision(next(case for case in CASES_DATA if case['text']==text))
        return value,dict(raw=json.dumps(value),test_double=True)


class ActionTests(unittest.TestCase):
    def test_all_twenty_frozen_expectations_are_valid_and_plannable(self):
        self.assertEqual(len(CASES_DATA),20)
        for case in CASES_DATA:
            with self.subTest(case=case['id']):
                value=validate(decision(case));plan=plan_for(value)
                self.assertEqual(plan['executable'],value['status']=='edit')

    def test_invalid_combinations_numeric_injections_and_unknown_styles_fail(self):
        original=decision(CASES_DATA[0])
        invalid=[]
        for change in [dict(tool='shell'),dict(intensity=.5),dict(region='nose',operation='size'),
                       dict(selection='image-left'),dict(path='arbitrary.png')]:
            value=copy.deepcopy(original);value['action'].update(change);invalid.append(value)
        value=decision(CASES_DATA[4]);value['action']=dict(value['action'],color='blond');invalid.append(value)
        value=decision(CASES_DATA[8]);value['action']=dict(value['action'],style='wizard_beard');invalid.append(value)
        value=decision(CASES_DATA[12]);value['action']=dict(value['action'],color='brown');invalid.append(value)
        invalid.extend([dict(original,action=None),dict(original,schema_version=True),dict(original,question='Warum?'),
            dict(original,status='clarify'),dict(original,extra=True)])
        for value in invalid:
            with self.subTest(value=value),self.assertRaises(ValueError):plan_for(value)
        with self.assertRaises(ValueError):decode_semantic('{"schema_version":1,"schema_version":1}')

    def test_color_has_three_distinct_bounded_strengths_and_styles_have_explicit_scopes(self):
        values=[]
        for level in ('small','medium','strong'):
            value=decision(CASES_DATA[2]);value['action']=dict(value['action'],intensity=level)
            values.append(plan_for(value)['job']['parameters']['amount'])
        self.assertEqual(len(set(values)),3);self.assertTrue(all(0<x<=1 for x in values))
        moustache=plan_for(decision(CASES_DATA[9]));goatee=plan_for(decision(CASES_DATA[10]))
        self.assertEqual(moustache['mask']['beard_part'],'moustache')
        self.assertEqual(goatee['mask']['beard_style'],'goatee')
        self.assertIn('chin only',goatee['job']['prompt'])
        value=decision(CASES_DATA[9]);value['action']=dict(value['action'],color='blond')
        self.assertIn('blond facial hair',plan_for(value)['job']['prompt'])

    def test_frozen_gpu_contract_matches_local_validator_without_language_correction(self):
        payload=build_payload();contract=contract_for(payload)
        for case in CASES_DATA:
            value=decision(case)
            self.assertEqual(contract.decode_semantic(json.dumps(value)),validate(value))
        self.assertEqual(contract.schema_for_request('beliebiger Text'),schema())
        self.assertEqual(contract.schema_for_request('Nase'),contract.schema_for_request('Bart'))

    def test_notebook_compiles_has_no_results_and_bundle_has_no_images_or_weights(self):
        notebook=build_notebook()
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),str(index),'exec');self.assertEqual(cell['outputs'],[])
        with ZipFile(BytesIO(bundle())) as archive:
            self.assertFalse(any(name.endswith(('.png','.pt','.safetensors')) for name in archive.namelist()))
            manifest=json.loads(archive.read('manifest.json'))
            import hashlib
            for name,digest in manifest.items():self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),digest)

    def test_benchmark_recomputes_actual_raw_answers_instead_of_trusting_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'controlled.json'
            with redirect_stdout(StringIO()):report=run_check(ControlledEngine(),path)
            self.assertEqual(report['summary']['passed'],20)
            self.assertFalse(report['accepted'])  # A test double is never a genuine Qwen result.
            report['summary']['passed']=0;path.write_text(json.dumps(report),encoding='utf8')
            self.assertEqual(review_report(path)['passed'],20)
            report['results'][0]['details']['raw']='{}';path.write_text(json.dumps(report),encoding='utf8')
            self.assertEqual(review_report(path)['invalid_outputs'],1)

    def test_removal_intensity_equivalence_does_not_inflate_strict_language_score(self):
        value=decision(CASES_DATA[12]);value['action']['intensity']='strong'
        comparison=compare_decision(value,CASES_DATA[12]['expected'])
        self.assertFalse(comparison['passed']);self.assertTrue(comparison['execution_equivalent'])
        self.assertEqual(comparison['field_differences'],[dict(field='intensity',expected='small',actual='strong')])
        value['action']['style']='moustache'
        self.assertFalse(compare_decision(value,CASES_DATA[12]['expected'])['execution_equivalent'])
        value=decision(CASES_DATA[0]);value['action']['operation']='bridge_width'
        comparison=compare_decision(value,CASES_DATA[0]['expected'])
        self.assertFalse(comparison['passed']);self.assertFalse(comparison['execution_equivalent'])
        self.assertEqual(comparison['field_differences'][0]['field'],'operation')

    def test_colab_bundle_can_diagnose_removal_without_local_image_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            with ZipFile(BytesIO(bundle())) as archive:archive.extractall(folder)
            script='''import sys,json
sys.path.insert(0,sys.argv[1])
from src.face_actions.check import compare_decision,CASES
expected=json.loads(CASES.read_text(encoding='utf8'))[12]['expected']
action=dict(expected,intensity='strong')
value=dict(schema_version=1,status='edit',action=action,reason=None,question=None)
result=compare_decision(value,expected)
assert not result['passed'] and result['execution_equivalent']
assert 'src.llm_edit.interpreter' not in sys.modules
'''
            result=subprocess.run([sys.executable,'-I','-c',script,folder],cwd=folder,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_text_http_authentication_and_raw_decision_agreement(self):
        engine=ControlledEngine();server,token=start_service(engine,port=0)
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with self.assertRaises(HTTPError):urlopen(f'http://127.0.0.1:{server.server_port}/health')
        remote=RemoteActions(f'http://127.0.0.1:{server.server_port}',token).connect()
        value,details=remote.interpret(CASES_DATA[8]['text'])
        self.assertEqual(value,decision(CASES_DATA[8]));self.assertIn('raw',details)
        remote.token='wrong-connection-code-123456'
        with self.assertRaises(ValueError):remote.interpret('Text')

    def test_action_execution_needs_matching_preparation_and_current_mask_review(self):
        with tempfile.TemporaryDirectory() as folder:
            image,mask=sample();provider=Mock();provider.generate.return_value=(mask,dict(provider='controlled'))
            service=AppearanceService(folder,provider=provider);self.addCleanup(service.close)
            ident=service.upload(png(image))['image_id'];value=decision(CASES_DATA[2])
            payload=dict(image_id=ident,revision=0,decision=value,mask=mask_payload(mask))
            with self.assertRaises(ValueError):service.apply_action(payload)
            prepared=wait(service,service.prepare_action(payload));self.assertEqual(prepared['status'],'done',prepared)
            blocked=wait(service,service.apply_action(payload));self.assertEqual(blocked['status'],'error')
            token=service.review_mask(dict(payload,confirmed=True))['review_token']
            result=wait(service,service.apply_action(dict(payload,review_token=token,parameters={'color':'#ffffff'})))
            self.assertEqual(result['status'],'done',result)
            self.assertEqual(result['outcome']['request']['parameters']['color'],'#795039')
            self.assertEqual(result['outcome']['request']['validated_action'],value)
            different=decision(CASES_DATA[4])
            with self.assertRaises(ValueError):service.apply_action(dict(payload,decision=different,review_token=token))
            for case in CASES_DATA[14:]:
                with self.assertRaises(ValueError):service.apply_action(dict(payload,decision=decision(case)))


if __name__=='__main__':unittest.main()
