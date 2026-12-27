"""HTTP and warping integration checks; GPU inference is explicitly controlled."""
import base64
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile
from PIL import Image

from src.browser_app.colab_service import start_service
from src.browser_app.remote import RemoteInterpreter
from src.browser_app.server import create_server
from src.browser_app.workbench import Workbench
from tests.test_edit_demo import ExampleEngine as BaseEngine, Detector, REGION, picture
from src.llm_edit.dialogue import PROMPT_VERSION, decode_dialogue,QUESTION_MESSAGES
from src.warping.common.editor import fingerprint


class ExampleEngine(BaseEngine):
    dialogue_protocol='face-dialogue-v3.2'
    metadata=dict(model='controlled-browser-dialogue',prompt_version=PROMPT_VERSION)
    def interpret(self,text):
        self.calls.append(text)
        question={'clarify.multiple_changes':'single_change','clarify.ambiguous':'axis',
                  'clarify.ambiguous_side':'side'}.get(self.action,'none')
        raw=json.dumps(dict(action=self.action,intensity=self.intensity,selection='all',question=question,
            clarification=QUESTION_MESSAGES.get(question) if self.action.startswith('clarify.') else None))
        return decode_dialogue(raw),dict(raw=raw)


@contextmanager
def running_server(server):
    worker=threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown();server.server_close();worker.join(timeout=5)


def request(url, payload=None, headers=None):
    headers={'Content-Type':'application/json','X-Workbench':'1',**(headers or {})}
    return urlopen(Request(url, data=None if payload is None else json.dumps(payload).encode(),headers=headers),timeout=20)


def wait_job(workbench,ident):
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        state=workbench.state(ident)
        if state['status'] in ('done','error'):
            return state
        time.sleep(.02)
    raise AssertionError('Job timeout')


class BrowserAppTests(unittest.TestCase):
    def test_default_browser_detector_uses_existing_mediapipe_bridge(self):
        detection=Detector().detect(picture()[0])
        with tempfile.TemporaryDirectory() as folder, \
             patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})), \
             patch('src.appearance.masks.detect_landmarks',return_value=detection) as bridge:
            workbench=Workbench(folder)
            try:
                ident=workbench.upload(picture()[1],'face.png')['image_id']
                workbench.get(ident)['manual']._detect()
                bridge.assert_called_once()
                self.assertIn('nose',workbench.get(ident)['manual']._recipes)
            finally:workbench.close()

    def test_iterative_undo_and_manual_reference_are_isolated(self):
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            workbench=Workbench(folder,detector_factory=Detector);engine=ExampleEngine();workbench.engine=engine
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                first=wait_job(workbench,workbench.submit(ident,'text',{'text':'Nase schmaler'})['id'])['outcome']
                second=wait_job(workbench,workbench.submit(ident,'text',{'text':'Noch etwas schmaler'})['id'])['outcome']
                self.assertEqual(second['revision'],2)
                transfer=wait_job(workbench,workbench.submit(ident,'manual_reference',{'source_result':second['result_id']})['id'])
                self.assertEqual(transfer['status'],'done',transfer)
                manual=workbench.get(ident)['manual'];session=workbench.get(ident)['session']
                with Image.open(first['result']) as image:
                    self.assertEqual(fingerprint(manual.original),fingerprint(image))
                final_fingerprint=fingerprint(session.current)
                replay=wait_job(workbench,workbench.submit(ident,'manual',{'feature':'nose',
                    'parameters':second['details']['resolved_parameters']})['id'])
                with Image.open(replay['outcome']['result']) as image:
                    self.assertEqual(fingerprint(image),final_fingerprint)
                self.assertEqual(fingerprint(session.current),final_fingerprint)
                undo=wait_job(workbench,workbench.submit(ident,'undo',{})['id'])['outcome']
                self.assertEqual(undo['restored']['result_id'],first['result_id'])
                reset=wait_job(workbench,workbench.submit(ident,'reset',{})['id'])['outcome']
                self.assertIsNone(reset['restored']);self.assertFalse(reset['can_undo'])
                self.assertEqual(len(engine.calls),2)
            finally:workbench.close()

    def test_old_colab_prompt_is_rejected_before_an_image_is_changed(self):
        engine=BaseEngine()
        with self.assertRaisesRegex(ValueError,'Veralteter'):
            start_service(engine,port=0)
        client=RemoteInterpreter('https://test.example','x'*32)
        with patch.object(client,'_request',return_value=dict(service='composite-llm-v1',model={'model':'old'})):
            with self.assertRaisesRegex(ValueError,'veralteten Prompt'):client.connect()

    def test_short_repeat_preserves_provenance_and_does_not_call_remote_again(self):
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            workbench=Workbench(folder,detector_factory=Detector);engine=ExampleEngine();workbench.engine=engine
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                first=wait_job(workbench,workbench.submit(ident,'text',{'text':'Nase schmaler'})['id'])
                second=wait_job(workbench,workbench.submit(ident,'text',{'text':'Noch etwas mehr'})['id'])
                self.assertEqual(second['status'],'done',second)
                outcome=second['outcome']
                self.assertEqual(len(engine.calls),1)
                self.assertEqual(outcome['interpretation']['source'],'dialogue_repeat')
                self.assertEqual(outcome['details']['llm']['resolution_source'],'dialogue_repeat')
                self.assertEqual(outcome['revision'],2)
                self.assertEqual(outcome['decision'],first['outcome']['decision'])
            finally:workbench.close()

    def test_new_topic_error_returns_cleared_pending_and_actual_bad_raw_output(self):
        with tempfile.TemporaryDirectory() as folder:
            workbench=Workbench(folder);engine=ExampleEngine();engine.action='clarify.ambiguous_side';workbench.engine=engine
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                first=wait_job(workbench,workbench.submit(ident,'text',{'text':'Das Auge größer'})['id'])
                self.assertEqual(first['outcome']['dialogue']['pending'][-1]['question'],'side')
                second=wait_job(workbench,workbench.submit(ident,'text',{'text':'Die Oberlippen dicke ist deutlich dicker'})['id'])
                self.assertEqual(second['status'],'error',second)
                self.assertFalse(second['dialogue_status']['dialogue']['pending'])
                self.assertEqual(second['interpretation']['source'],'llm')
                self.assertIn('clarify.ambiguous_side',second['interpretation']['details']['raw'])
                self.assertEqual(second['dialogue_status']['revision'],0)
            finally:workbench.close()

    def test_current_prompt_with_obsolete_runtime_is_also_rejected(self):
        engine=ExampleEngine();engine.dialogue_protocol='face-dialogue-v1'
        with self.assertRaisesRegex(ValueError,'Veraltete Inferenz'):start_service(engine,port=0)
        client=RemoteInterpreter('https://test.example','x'*32)
        with patch.object(client,'_request',return_value=dict(service='composite-llm-v1',model={'model':'old'},
                          prompt_version=PROMPT_VERSION,protocol='face-dialogue-v1')):
            with self.assertRaisesRegex(ValueError,'veralteten Prompt'):client.connect()

    def test_clarification_exposes_latest_raw_reply_and_keeps_previous_image(self):
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            workbench=Workbench(folder,detector_factory=Detector)
            engine=ExampleEngine();workbench.engine=engine
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                first=wait_job(workbench,workbench.submit(ident,'text',{'text':'Nase schmaler'})['id'])
                engine.action='clarify.multiple_changes'
                second=wait_job(workbench,workbench.submit(ident,'text',{'text':'Nase schmaler und Augen größer'})['id'])
                self.assertEqual(second['outcome']['status'],'clarify')
                self.assertIn('clarify.multiple_changes',second['outcome']['interpretation']['details']['raw'])
                self.assertEqual(workbench.get(ident)['session'].last_edit['result'],first['outcome']['result'])
                self.assertNotIn('result_id',second['outcome'])
            finally:workbench.close()

    def test_http_image_to_manual_and_text_to_download_and_difference(self):
        engine=ExampleEngine()
        service,token=start_service(engine,port=0)
        try:
            remote=RemoteInterpreter(f'http://127.0.0.1:{service.server_port}',token,allow_local=True).connect()
            with tempfile.TemporaryDirectory() as folder, \
                 patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
                workbench=Workbench(folder,detector_factory=Detector)
                workbench.engine=remote
                try:
                    with running_server(create_server(workbench,0)) as url:
                        for path in ('/text','/manual','/app.js','/style.css'):
                            with request(url+path) as response:
                                self.assertEqual(response.status,200)
                        content=picture()[1]
                        with request(url+'/api/images',{'filename':'test.png','content':base64.b64encode(content).decode()}) as response:
                            uploaded=json.load(response)
                        ident=uploaded['image_id']
                        with request(url+'/api/jobs',{'image_id':ident,'kind':'text','text':'Nase schmaler'}) as response:
                            job=json.load(response)
                        result=wait_job(workbench,job['id'])
                        self.assertEqual(result['status'],'done',result)
                        outcome=result['outcome']
                        self.assertGreater(outcome['details']['difference']['changed_pixels'],0)
                        params=outcome['details']['resolved_parameters']
                        self.assertEqual(params['nose']['height'],1)
                        self.assertEqual(params['nose']['width'],.92)
                        self.assertEqual(outcome['details']['mapping']['levels'],dict(small=.92,medium=.84,strong=.76))
                        with request(url+f'/api/results/{outcome["result_id"]}/bundle.zip') as response:
                            with ZipFile(BytesIO(response.read())) as archive:
                                self.assertTrue({'result.png','difference.png','run.json','instruction.json'}<=set(archive.namelist()))
                        second=workbench.submit(ident,'manual',{'feature':'nose','parameters':params,'source_result':outcome['result_id']})
                        manual=wait_job(workbench,second['id'])
                        self.assertEqual(manual['status'],'done',manual)
                        self.assertEqual(manual['outcome']['details']['difference'],outcome['details']['difference'])
                        self.assertEqual(len(engine.calls),1)
                        with request(url+f'/api/images/{ident}/diagnostics.zip') as response:
                            with ZipFile(BytesIO(response.read())) as archive:
                                self.assertIn('events.jsonl',archive.namelist())
                finally:workbench.close()
        finally:service.shutdown();service.server_close()

    def test_manual_neutral_is_a_valid_comparison_and_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder,patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            workbench=Workbench(folder,detector_factory=Detector)
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                job=workbench.submit(ident,'manual',dict(feature='nose',parameters={'nose':{'width':1}}))
                neutral=wait_job(workbench,job['id'])
                self.assertEqual(neutral['status'],'done',neutral)
                self.assertEqual(neutral['outcome']['details']['difference']['changed_pixels'],0)
                for params in ({'width':True},{'width':100},{'unknown':1}):
                    with self.assertRaises(ValueError):
                        workbench.manual(workbench.get(ident)['manual'],dict(feature='nose',parameters={'nose':params}))
            finally:workbench.close()

    def test_annotation_import_checks_original_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            workbench=Workbench(folder)
            try:
                original,data=picture();ident=workbench.upload(data,'test.png')['image_id']
                recipe=dict(schema_version=1,feature='nose',image_sha256='wrong',image_size=list(original.size),regions=REGION['nose'])
                with self.assertRaises(ValueError):workbench.import_recipe(ident,recipe)
                recipe['image_sha256']=fingerprint(original)
                workbench.import_recipe(ident,recipe)
                nose=next(f for f in workbench.catalog(ident)['features'] if f['name']=='nose')
                self.assertTrue(nose['available'])
                self.assertTrue(nose['sides']['nose'])
            finally:workbench.close()

    def test_busy_job_rejects_duplicate_but_other_image_remains_usable(self):
        release=threading.Event()
        engine=ExampleEngine()
        with tempfile.TemporaryDirectory() as folder:
            workbench=Workbench(folder)
            workbench.engine=engine
            try:
                ident=workbench.upload(picture()[1],'test.png')['image_id']
                with patch.object(engine,'interpret',side_effect=lambda text:release.wait(timeout=5)):
                    job=workbench.submit(ident,'text',{'text':'Nase schmaler'})
                    with self.assertRaisesRegex(ValueError,'bereits'):
                        workbench.submit(ident,'text',{'text':'Nase schmaler'})
                    release.set()
                    self.assertEqual(wait_job(workbench,job['id'])['status'],'error')
                self.assertFalse(workbench.get(ident)['busy'])
            finally:release.set();workbench.close()

    def test_local_server_rejects_cross_origin_and_missing_custom_header(self):
        with tempfile.TemporaryDirectory() as folder:
            workbench=Workbench(folder)
            try:
                with running_server(create_server(workbench,0)) as url:
                    with self.assertRaises(HTTPError):
                        request(url+'/api/status',headers={'Origin':'https://another-site.example'})
                    with self.assertRaises(HTTPError):
                        request(url+'/api/disconnect',{},headers={'X-Workbench':''})
                    with self.assertRaises(HTTPError):
                        request(url+'/api/images',{'content':'not base64'})
            finally:workbench.close()

    def test_colab_service_auth_and_text_only_contract(self):
        engine=ExampleEngine();server,token=start_service(engine,port=0)
        url=f'http://127.0.0.1:{server.server_port}'
        try:
            with self.assertRaises(HTTPError) as captured:request(url+'/health')
            self.assertEqual(captured.exception.code,401)
            with self.assertRaises(HTTPError) as captured:
                request(url+'/interpret',{'text':'Nase schmaler','image':'forbidden'},headers={'Authorization':'Bearer '+token})
            self.assertEqual(captured.exception.code,400)
            self.assertEqual(engine.calls,[])
            client=RemoteInterpreter(url,token,allow_local=True).connect()
            decision,details=client.interpret('Nase schmaler')
            self.assertEqual(decision['instruction']['region'],'nose')
            self.assertIn('raw',details)
        finally:server.shutdown();server.server_close()

    def test_remote_requires_https_and_does_not_accept_url_credentials(self):
        for url in ('http://example.com','https://user:pass@example.com','https://example.com/path'):
            with self.assertRaises(ValueError):RemoteInterpreter(url,'x'*32)

    def test_service_notebook_is_self_contained_and_has_no_image_upload(self):
        from src.browser_app.prepare_colab import build_notebook
        notebook=build_notebook()
        sources=[''.join(c['source']) for c in notebook['cells']]
        self.assertTrue(any('start_service(engine)' in source for source in sources))
        self.assertFalse(any('files.upload()' in source for source in sources))
        for i,cell in enumerate(notebook['cells']):
            if cell['cell_type']=='code':compile(''.join(cell['source']),f'browser-service-{i}','exec')


if __name__=='__main__':unittest.main()
