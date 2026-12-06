"""Actual HTTP and artifacts; only the diffusion neural network is substituted."""
import ast
import base64
from contextlib import redirect_stderr
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import torch  # Warm the CPU runtime before timing asynchronous transport jobs.
from PIL import Image
from src.appearance.gpu_service import GpuWorker, create_gpu_server, MAX_TRANSFER
from src.appearance.inpainting import SdxlInpainter
from src.appearance.packages import request_for, write_request
from src.appearance.prepare_gpu_colab import build_notebook
from src.appearance.remote_inpainting import RemoteInpainter
from src.appearance.service import AppearanceService, digest, mask_payload
from tests.test_appearance import sample, png


def wait(service,job):
    # Jobs include CPU artifact serialization. This is a correctness check,
    # not a ten-second latency benchmark on a busy development machine.
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        state=service.state(job['id'])
        if state['status']!='running':return state
        time.sleep(.01)
    raise AssertionError('GPU-Testauftrag blieb aktiv: '+str(service.state(job['id'])))


class Pipeline:
    num_timesteps=2
    def __init__(self,entered=None,release=None):
        self.calls=0;self.entered=entered;self.release=release
    def __call__(self,**kwargs):
        self.calls+=1
        if self.entered:self.entered.set()
        if self.release and not self.release.wait(8):raise RuntimeError('Test release missing')
        if kwargs.get('callback_on_step_end'):
            for i in range(2):
                tensors={};result=kwargs['callback_on_step_end'](self,i,0,tensors)
                assert result is tensors
        return SimpleNamespace(images=[Image.new('RGB',(kwargs['width'],kwargs['height']),'white')])


class GpuTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)

    def gpu(self,pipeline=None,engine=None):
        self.pipeline=pipeline or Pipeline()
        engine=engine or SdxlInpainter(pipeline=self.pipeline,device='cpu')
        worker=GpuWorker(engine,self.folder/'gpu')
        server,token=create_gpu_server(worker,0,'test-connection-code-1234567890')
        threading.Thread(target=server.serve_forever,daemon=True).start()
        def close():server.shutdown();server.server_close();worker.close()
        self.addCleanup(close)
        remote=RemoteInpainter(f'http://127.0.0.1:{server.server_port}',token,poll_interval=.01,timeout=30).connect()
        return worker,remote

    def package(self):
        image,mask=sample();request=request_for(image,mask,'beard','add_moustache','A short natural moustache')
        path=write_request(self.folder/'request.zip',image,mask,request)
        return image,mask,request,path

    def test_direct_end_to_end_reuses_pipeline_and_preserves_pixels_and_base(self):
        worker,remote=self.gpu();image,mask,request,path=self.package()
        service=AppearanceService(self.folder/'local',remote=remote);self.addCleanup(service.close)
        ident=service.upload(png(image))['image_id']
        payload=dict(image_id=ident,revision=0,region='beard',action='inpaint',mask=mask_payload(mask),
            operation='add_moustache',prompt=request['prompt'])
        for _ in range(2):
            result=wait(service,service.submit(payload))
            self.assertEqual(result['status'],'done',result)
            outcome=result['outcome'];self.assertTrue(outcome['metrics']['outside_mask_identical'])
            self.assertGreater(outcome['metrics']['changed_pixels'],0)
            self.assertEqual(outcome['request']['transport'],'direct-gpu')
            self.assertNotIn(remote.token,json.dumps(outcome))
            self.assertEqual(digest(service.entry(ident)['base']),digest(image))
            with Image.open(service.artifact(ident,'result.png',outcome['run_id'])) as output:
                self.assertTrue(np.array_equal(np.asarray(output)[np.asarray(mask)==0],np.asarray(image)[np.asarray(mask)==0]))
        self.assertEqual(self.pipeline.calls,2)
        self.assertEqual(len(worker.jobs),2)

    def test_authentication_on_all_remote_endpoints(self):
        worker,remote=self.gpu()
        for path in ('/health','/jobs/missing','/jobs/missing/result'):
            with self.assertRaises(HTTPError) as error:urlopen(remote.url+path)
            self.assertEqual(error.exception.code,401)
        bad=RemoteInpainter(remote.url,'wrong-connection-code-1234567890')
        with self.assertRaisesRegex(ValueError,'Verbindungscode'):bad.connect()
        self.assertEqual(self.pipeline.calls,0)

    def test_glasses_require_updated_worker_before_upload_and_run_on_compatible_worker(self):
        worker,remote=self.gpu();image,mask=sample()
        request=request_for(image,mask,'custom','add_glasses','Visible natural eyeglasses')
        path=write_request(self.folder/'glasses.zip',image,mask,request)
        capabilities=remote.metadata.pop('supported_operations')
        with self.assertRaisesRegex(ValueError,'Brillen-Ausschnitt'):remote.run(path,lambda _:None)
        self.assertFalse(worker.jobs);self.assertEqual(self.pipeline.calls,0)
        remote.metadata['supported_operations']=capabilities
        content=remote.run(path,lambda _:None)
        with ZipFile(BytesIO(content)) as archive:
            recorded=json.loads(archive.read('request.json'))
            self.assertEqual(recorded['operation'],'add_glasses')
            self.assertEqual(recorded['preparation_version'],3)
        self.assertEqual(self.pipeline.calls,1)

    def test_gpu_busy_is_rejected_and_progress_is_observable(self):
        entered,release=threading.Event(),threading.Event()
        worker,remote=self.gpu(Pipeline(entered,release));self.addCleanup(release.set)
        image,mask,request,path=self.package()
        submitted=remote.request('/jobs',path.read_bytes())
        try:
            self.assertTrue(entered.wait(5))
            self.assertTrue(remote.request('/health')['busy'])
            status=remote.request('/jobs/'+submitted['id'])
            self.assertEqual(status['status'],'running');self.assertIn('Diffusion',status['phase'])
            with self.assertRaisesRegex(ValueError,'bereits'):remote.request('/jobs',path.read_bytes())
        finally:release.set()
        deadline=time.monotonic()+5
        while worker.state(submitted['id'])['status']=='running' and time.monotonic()<deadline:time.sleep(.01)
        self.assertEqual(worker.state(submitted['id'])['status'],'done')
        self.assertFalse(worker.health()['busy'])

    def test_invalid_or_oversized_request_does_not_start_model(self):
        worker,remote=self.gpu()
        with self.assertRaisesRegex(ValueError,'abgewiesen'):remote.request('/jobs',b'not a zip')
        with self.assertRaisesRegex(ValueError,'20 MB'):worker.submit(b'x'*(MAX_TRANSFER+1))
        self.assertEqual(self.pipeline.calls,0);self.assertFalse(worker.jobs)

    def test_returned_parameters_must_match_the_actual_submitted_request(self):
        pipeline=Pipeline();engine=SdxlInpainter(pipeline=pipeline,device='cpu');run=engine.run
        def altered(*args,**kwargs):
            outcome=run(*args,**kwargs);path=Path(outcome['folder'])/'request.json'
            request=json.loads(path.read_text(encoding='utf8'));request['parameters']['seed']+=1
            path.write_text(json.dumps(request),encoding='utf8');return outcome
        engine.run=altered
        worker,remote=self.gpu(engine=engine)
        image,mask,request,path=self.package();service=AppearanceService(self.folder/'local',remote=remote)
        self.addCleanup(service.close);ident=service.upload(png(image))['image_id']
        result=wait(service,service.submit(dict(image_id=ident,revision=0,region='beard',action='inpaint',
            operation='add_moustache',prompt=request['prompt'],mask=mask_payload(mask))))
        self.assertEqual(result['status'],'error');self.assertIn('gesendeten Auftrag',result['error'])
        self.assertIsNone(service.entry(ident)['latest'])
        self.assertEqual(digest(service.entry(ident)['base']),digest(image))

    def test_connection_details_never_return_token_and_disconnect_works(self):
        worker,remote=self.gpu();service=AppearanceService(self.folder/'local');self.addCleanup(service.close)
        state=service.configure_remote(remote.url,remote.token)
        self.assertTrue(state['connected']);self.assertNotIn(remote.token,json.dumps(state))
        self.assertFalse(service.configure_remote(disconnect=True)['connected'])
        self.assertIsNone(service.remote)

    def test_disconnect_rejected_while_direct_job_runs(self):
        entered,release=threading.Event(),threading.Event()
        worker,remote=self.gpu(Pipeline(entered,release));self.addCleanup(release.set)
        service=AppearanceService(self.folder/'local',remote=remote)
        image,mask,request,path=self.package();ident=service.upload(png(image))['image_id']
        try:
            job=service.submit(dict(image_id=ident,revision=0,region='beard',action='inpaint',
                operation='add_moustache',prompt=request['prompt'],mask=mask_payload(mask)))
            self.assertTrue(entered.wait(5))
            with self.assertRaisesRegex(ValueError,'abwarten'):service.configure_remote(disconnect=True)
            self.assertIs(service.remote,remote)
            release.set();self.assertEqual(wait(service,job)['status'],'done')
        finally:release.set();service.close()

    def test_gpu_cannot_change_protected_pixels(self):
        engine=SdxlInpainter(pipeline=Pipeline(),device='cpu');run=engine.run
        def altered(*args,**kwargs):
            outcome=run(*args,**kwargs);path=Path(outcome['folder'])/'result.png'
            with Image.open(path) as opened:result=opened.copy()
            result.putpixel((0,0),(255,0,0));result.save(path);return outcome
        engine.run=altered;worker,remote=self.gpu(engine=engine)
        service=AppearanceService(self.folder/'local',remote=remote);self.addCleanup(service.close)
        image,mask,request,path=self.package();ident=service.upload(png(image))['image_id']
        job=service.submit(dict(image_id=ident,revision=0,region='beard',action='inpaint',
            operation='add_moustache',prompt=request['prompt'],mask=mask_payload(mask)))
        result=wait(service,job)
        self.assertEqual(result['status'],'error');self.assertIn('außerhalb',result['error'])
        self.assertIsNone(service.entry(ident)['latest'])
        self.assertEqual(digest(service.entry(ident)['base']),digest(image))

    def test_redirect_does_not_forward_authorization_to_another_server(self):
        calls=[]
        class Target(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):calls.append(self.headers.get('Authorization'));self.send_response(200);self.end_headers()
        target=ThreadingHTTPServer(('127.0.0.1',0),Target)
        class Redirect(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                self.send_response(302);self.send_header('Location',f'http://127.0.0.1:{target.server_port}/health');self.end_headers()
        redirect=ThreadingHTTPServer(('127.0.0.1',0),Redirect)
        for server in (target,redirect):threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            with self.assertRaisesRegex(ValueError,'302'):
                RemoteInpainter(f'http://127.0.0.1:{redirect.server_port}','test-connection-code-1234567890').connect()
            self.assertEqual(calls,[])
        finally:
            for server in (target,redirect):server.shutdown();server.server_close()

    def test_bad_connection_and_unknown_service_fail(self):
        for url,token in [('http://example.com','x'*32),('https://example.com/path','x'*32),
                          ('https://example.com','x'*20+'\n'),('https://user:pass@example.com','x'*32)]:
            with self.assertRaises(ValueError):RemoteInpainter(url,token)
        remote=RemoteInpainter('https://example.com','x'*32)
        remote.request=Mock(return_value={'service':'composite-llm-v1','model_id':'Qwen'})
        with self.assertRaisesRegex(ValueError,'Falscher'):remote.connect()

    def test_interruption_never_automatically_submits_a_second_job(self):
        remote=RemoteInpainter('https://example.com','x'*32,poll_interval=0)
        remote.request=Mock(side_effect=[{'id':'a'*32},ValueError('connection interrupted')])
        _,_,_,path=self.package()
        with self.assertRaisesRegex(ValueError,'interrupted'):remote.run(path,lambda phase:None)
        self.assertEqual(remote.request.call_count,2)
        self.assertEqual(remote.request.call_args_list[0].args[0],'/jobs')

    def test_gpu_memory_failure_is_reported_and_worker_can_accept_a_later_job(self):
        broken=Mock(side_effect=RuntimeError('CUDA out of memory'))
        worker,remote=self.gpu(engine=SdxlInpainter(pipeline=broken,device='cpu'))
        _,_,_,path=self.package()
        with redirect_stderr(StringIO()),self.assertRaisesRegex(ValueError,'GPU-Speicher'):
            remote.run(path,lambda phase:None)
        worker.engine.pipeline=Pipeline()
        content=remote.run(path,lambda phase:None)
        with ZipFile(BytesIO(content)) as archive:self.assertIn('result.png',archive.namelist())
        self.assertEqual(len(worker.jobs),2)

    def test_progress_callback_uses_effective_steps_without_mutating_tensors(self):
        engine=SdxlInpainter(pipeline=Pipeline(),device='cpu');_,_,_,path=self.package();phases=[]
        engine.run(path,self.folder/'outputs',progress=phases.append)
        self.assertIn('Diffusion Schritt 1/2',phases);self.assertIn('Diffusion Schritt 2/2',phases)

    def test_gpu_notebook_contains_complete_verified_sources_and_no_executed_outputs(self):
        notebook=build_notebook();bundle=None;checksum=None
        for cell in notebook['cells']:
            source=''.join(cell['source'])
            if cell['cell_type']!='code':continue
            compile(source,'<gpu-notebook>','exec');self.assertEqual(cell['outputs'],[])
            for node in ast.parse(source).body:
                if not isinstance(node,ast.Assign):continue
                if any(isinstance(t,ast.Name) and t.id=='BUNDLE_SHA256' for t in node.targets):checksum=ast.literal_eval(node.value)
                if any(isinstance(t,ast.Name) and t.id=='bundle' for t in node.targets):
                    bundle=base64.b64decode(ast.literal_eval(node.value.args[0]))
        self.assertEqual(hashlib.sha256(bundle).hexdigest(),checksum)
        with ZipFile(BytesIO(bundle)) as archive:
            for name in ('src/appearance/gpu_service.py','src/appearance/gpu_tunnel.py','src/appearance/remote_inpainting.py'):
                self.assertIn(name,archive.namelist());compile(archive.read(name),name,'exec')
        sources='\n'.join(''.join(c['source']) for c in notebook['cells'])
        self.assertIn('gpu_inpainter.load()',sources)
        self.assertNotIn('files.upload()',sources)
        self.assertNotIn('from src.llm_edit',sources)


if __name__=='__main__':unittest.main()
