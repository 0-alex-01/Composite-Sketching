"""Experimental masks, reviewed geometry, seed exchange and selection invariants."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from zipfile import ZipFile,ZIP_DEFLATED
from urllib.request import urlopen
import numpy as np
from PIL import Image,ImageDraw

from src.experimental_lab.geometry import face_regions,ear_regions,controls
from src.experimental_lab.masks import support,TASKS
from src.experimental_lab.service import LabService
from src.appearance.inpainting import SdxlInpainter
from src.appearance.gpu_service import GpuWorker,create_gpu_server
from src.appearance.remote_inpainting import RemoteInpainter
from src.appearance.packages import load_request,write_request,request_for
from src.appearance.variants import seeds_for,read_batch,run_batch,write_batch
from src.appearance.service import digest,mask_payload
from src.experimental_lab.compare_models import compare
from tests.test_appearance import sample,png
from tests.test_appearance_gpu import wait
from tests.test_mediapipe_landmarks import synthetic_mesh


def mesh():
    points=synthetic_mesh()
    points[[10,54,127,234,172,176,152,400,397,454,356,284]]=[
        [150,25],[80,45],[48,90],[42,150],[70,220],[110,255],
        [150,269],[190,255],[230,220],[258,150],[252,90],[220,45]]
    return points


class SeedPipeline:
    num_timesteps=1
    def __init__(self):self.seeds=[]
    def __call__(self,**options):
        seed=options['generator'].initial_seed();self.seeds.append(seed)
        return SimpleNamespace(images=[Image.new('RGB',(options['width'],options['height']),(seed%200+20,50,80))])


class FileRemote:
    metadata=dict(model='controlled-diffusion',test_double=True)
    url='http://127.0.0.1:1'
    def __init__(self,root):self.root=Path(root);self.pipeline=SeedPipeline();self.engine=SdxlInpainter(pipeline=self.pipeline,device='cpu');self.requests=[]
    def run(self,path,progress):
        self.requests.append(load_request(path)[2]);progress('Test pipeline')
        return Path(self.engine.run(path,self.root)['archive']).read_bytes()


class LabTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name)
        self.remote=FileRemote(self.folder/'gpu');self.service=LabService(self.folder/'local',remote=self.remote);self.addCleanup(self.service.close)
        self.image,self.mask=sample();self.ident=self.service.upload(png(self.image))['image_id']
        self.entry=self.service.entry(self.ident)

    def submit(self,action,**extra):
        result=wait(self.service,self.service.submit_lab(dict(image_id=self.ident,revision=self.entry['revision'],action=action,**extra)))
        self.assertEqual(result['status'],'done',result);return result['outcome']

    def approved(self,mask=None):
        value=mask_payload(mask or self.mask)
        token=self.service.review_mask(dict(image_id=self.ident,revision=self.entry['revision'],mask=value,confirmed=True))['review_token']
        return dict(mask=value,review_token=token,region='custom',operation='custom',prompt='A natural feature',parameters=dict(seed=42,max_side=512))

    def test_seed_variants_share_base_mask_prompt_and_only_selected_result_is_adopted(self):
        before=digest(self.entry['base']);outcome=self.submit('variants',**self.approved());group=outcome['group']
        self.assertEqual(self.remote.pipeline.seeds,[42,43,44]);self.assertEqual(len(group['candidates']),3)
        self.assertIsNone(self.entry['latest']);self.assertEqual(digest(self.entry['base']),before)
        first=self.remote.requests[0]
        for request in self.remote.requests:
            self.assertEqual(request['image_sha256'],first['image_sha256']);self.assertEqual(request['mask_sha256'],first['mask_sha256'])
            self.assertEqual(request['prompt'],first['prompt'])
        selected=group['candidates'][1]
        self.submit('variant_select',group_id=group['group_id'],run_id=selected['run_id'])
        self.assertEqual(self.entry['latest'].name,selected['run_id']);self.assertEqual(digest(self.entry['base']),before)
        adopted=wait(self.service,self.service.submit(dict(image_id=self.ident,revision=0,action='adopt')))
        self.assertEqual(adopted['status'],'done');self.assertEqual(self.entry['revision'],1)
        self.assertNotEqual(digest(self.entry['base']),before)
        with self.assertRaises(ValueError):self.service.group(self.entry,group['group_id'])

    def test_changed_or_unreviewed_mask_never_reaches_diffusion(self):
        payload=self.approved();changed=self.mask.copy();changed.putpixel((1,1),255);payload['mask']=mask_payload(changed)
        result=wait(self.service,self.service.submit_lab(dict(image_id=self.ident,revision=0,action='variants',**payload)))
        self.assertEqual(result['status'],'error');self.assertFalse(self.remote.requests)

    def test_offline_three_request_export_run_and_import_matches_direct_contract(self):
        payload=self.approved();group=self.submit('variants_export',**payload)['group']
        self.assertFalse(self.remote.requests)
        source=self.service.group_artifact(self.ident,group['group_id'],'seed-requests.zip')
        self.assertEqual(len(read_batch(source)),3)
        pipeline=SeedPipeline();result=run_batch(SdxlInpainter(pipeline=pipeline,device='cpu'),source,self.folder/'offline')
        content=base64.b64encode(Path(result['archive']).read_bytes()).decode()
        imported=self.submit('variants_import',group_id=group['group_id'],content=content,review_token=payload['review_token'])
        self.assertEqual(len(imported['group']['candidates']),3);self.assertIsNone(self.entry['latest'])
        for candidate in imported['group']['candidates']:
            self.assertTrue(candidate['diagnostics']['available'])
            self.assertTrue(self.service.artifact(self.ident,'raw_candidate.png',candidate['run_id']).is_file())
        self.assertEqual(pipeline.seeds,[42,43,44])

    def test_remote_failure_keeps_finished_candidates_without_retry_or_auto_selection(self):
        original=self.remote.run
        def fail_second(path,progress):
            if load_request(path)[2]['parameters']['seed']==43:raise ValueError('Connection lost')
            return original(path,progress)
        self.remote.run=fail_second
        group=self.submit('variants',**self.approved())['group']
        self.assertEqual(len(group['candidates']),1);self.assertEqual(group['errors'][0]['seed'],43)
        self.assertEqual(self.remote.pipeline.seeds,[42]);self.assertIsNone(self.entry['latest'])

    def test_three_candidates_through_real_authenticated_http_gpu_transport(self):
        worker=GpuWorker(self.remote.engine,self.folder/'http-gpu')
        server,token=create_gpu_server(worker,0,'laboratory-controlled-token-1234567')
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            self.service.remote=RemoteInpainter(f'http://127.0.0.1:{server.server_port}',token,poll_interval=.01,timeout=30).connect()
            group=self.submit('variants',**self.approved())['group']
            self.assertEqual(len(group['candidates']),3);self.assertEqual(self.remote.pipeline.seeds,[42,43,44])
            self.assertIsNone(self.entry['latest'])
            self.assertTrue(all(item['request']['transport']=='direct-gpu' for item in group['candidates']))
        finally:server.shutdown();server.server_close();worker.close()

    def test_lab_is_mounted_on_browser_server_and_source_copy_is_image_bound(self):
        from src.browser_app.workbench import Workbench
        from src.browser_app.server import create_server
        workbench=Workbench(self.folder/'browser');server=create_server(workbench,0)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            original=workbench.upload(png(self.image),'source.png')
            base=f'http://127.0.0.1:{server.server_port}'
            with urlopen(base+'/lab') as response:html=response.read().decode()
            self.assertIn('/lab/lab.js',html);self.assertIn('geometry-panel',html)
            with urlopen(base+'/lab/api/lab/source?source_image='+original['image_id']) as response:value=json.load(response)
            self.assertEqual(base64.b64decode(value['content']),workbench.get(original['image_id'])['session'].image_path.read_bytes())
            self.assertFalse(workbench.lab.images)  # Reading a source alone does not adopt/upload it.
        finally:server.shutdown();server.server_close();workbench.close()

    def test_candidate_from_other_group_cannot_be_selected(self):
        one=self.submit('variants',**self.approved())['group'];two=self.submit('variants_export',**self.approved())['group']
        result=wait(self.service,self.service.submit_lab(dict(image_id=self.ident,revision=0,action='variant_select',
            group_id=two['group_id'],run_id=one['candidates'][0]['run_id'])))
        self.assertEqual(result['status'],'error');self.assertIsNone(self.entry['latest'])

    def test_preserved_hair_cannot_be_overpainted_even_with_new_review(self):
        labels=np.zeros((48,64),dtype=int);labels[5:20,15:45]=1
        allowed,protected=support(labels,['background','hair'],self.image.size,'extend-hair',reach=8)
        self.entry['lab_protected']=(0,protected)
        self.approved(allowed)
        bad=allowed.copy();bad.putpixel((20,10),255)
        with self.assertRaisesRegex(ValueError,'geschützte'):self.approved(bad)
        failed=wait(self.service,self.service.submit(dict(image_id=self.ident,action='adopt')))
        self.assertEqual(failed['status'],'error')
        with self.assertRaisesRegex(ValueError,'geschützte'):self.approved(bad)

    def test_geometry_review_is_bound_to_points_and_only_chin_controls_are_allowed(self):
        image=Image.fromarray(np.random.default_rng(42).integers(0,256,(300,300,3),dtype='uint8'))
        self.ident=self.service.upload(png(image))['image_id'];self.entry=self.service.entry(self.ident)
        self.service.landmarks=lambda entry:dict(pixel_xy=mesh().tolist())
        prepared=self.submit('geometry_prepare',feature='chin')
        regions={name:dict(points=value['points']) for name,value in prepared['regions'].items()}
        token=self.service.review_geometry(dict(image_id=self.ident,revision=0,regions=regions,confirmed=True))['review_token']
        outcome=self.submit('geometry_apply',regions=regions,review_token=token,parameters=dict(chin_width=.92))
        self.assertGreater(outcome['metrics']['changed_pixels'],0);self.assertTrue(outcome['metrics']['outside_mask_identical'])
        bad=wait(self.service,self.service.submit_lab(dict(image_id=self.ident,revision=0,action='geometry_apply',
            regions=regions,review_token=token,parameters=dict(cheek_width=.9))))
        self.assertEqual(bad['status'],'error')
        regions['face']['points'][6][1]-=1
        bad=wait(self.service,self.service.submit_lab(dict(image_id=self.ident,revision=0,action='geometry_apply',
            regions=regions,review_token=token,parameters=dict(chin_width=.92))))
        self.assertEqual(bad['status'],'error')

    def test_manual_scar_mask_does_not_guess_a_location(self):
        outcome=self.submit('lab_mask',task='scar')
        with Image.open(self.entry['folder']/'mask.png') as mask:self.assertIsNone(mask.getbbox())
        self.assertEqual(outcome['mask']['protected_pixels'],0)

    def test_glasses_support_preserves_eyes_during_all_three_generations_and_rejects_repainting(self):
        image=Image.fromarray(np.random.default_rng(42).integers(0,256,(600,600,3),dtype='uint8'))
        self.ident=self.service.upload(png(image))['image_id'];self.entry=self.service.entry(self.ident)
        self.service.landmarks=lambda entry:dict(pixel_xy=mesh().tolist())
        outcome=self.submit('lab_mask',task='add_glasses')
        self.assertEqual(outcome['mask']['protection_kind'],'eyes')
        with Image.open(self.entry['folder']/'protected.png') as opened:protected=np.array(opened)>0
        with Image.open(self.entry['folder']/'mask.png') as opened:mask=opened.copy()
        self.assertTrue(protected.any());self.assertFalse((np.asarray(mask)[protected]>0).any())
        payload=self.approved(mask)
        payload.update(operation='add_glasses',prompt=TASKS['add_glasses']['prompt'])
        group=self.submit('variants',**payload)['group']
        for candidate in group['candidates']:
            with Image.open(self.entry['folder']/'runs'/candidate['run_id']/'result.png') as result:
                np.testing.assert_array_equal(np.asarray(result)[protected],np.asarray(image)[protected])
            self.assertEqual(candidate['request']['operation'],'add_glasses')
            self.assertLess(candidate['request']['inference_crop'][2]-candidate['request']['inference_crop'][0],image.width)
        bad=mask.copy();yy,xx=np.argwhere(protected)[0];bad.putpixel((int(xx),int(yy)),255)
        with self.assertRaisesRegex(ValueError,'Augen'):self.approved(bad)

    def test_named_glasses_job_requires_prepared_eye_protection_even_for_reviewed_manual_mask(self):
        payload=self.approved();payload['operation']='add_glasses'
        result=wait(self.service,self.service.submit_lab(dict(action='variants',image_id=self.ident,revision=0,**payload)))
        self.assertEqual(result['status'],'error');self.assertIn('Augenschutz',result['error'])
        self.assertFalse(self.remote.requests)


class GeometryMaskTests(unittest.TestCase):
    def test_forehead_requires_actual_hair_skin_contact_and_missing_hair_does_not_fall_back(self):
        p=mesh()
        with self.assertRaises(ValueError):face_regions(p,(300,300),require_hairline=True)
        labels=np.full((300,300),1);labels[:60,60:240]=2
        regions,meta=face_regions(p,(300,300),labels=labels,names=['background','face','hair'],require_hairline=True)
        self.assertTrue(meta['hairline_segmented']);self.assertAlmostEqual(regions['face']['points'][0][1],59)
        with self.assertRaises(ValueError):face_regions(p,(300,300),labels=np.ones_like(labels),names=['background','face','hair'],require_hairline=True)

    def test_ear_regions_are_spatially_named_and_occluded_side_is_not_invented(self):
        mask=Image.new('L',(300,300));draw=ImageDraw.Draw(mask);draw.ellipse((10,90,35,170),fill=1)
        regions,meta=ear_regions(np.asarray(mask),['background','lr','rr'],mask.size,150)
        self.assertEqual(set(regions),{'image-left'});self.assertEqual(len(regions['image-left']['points']),8)
        with self.assertRaises(ValueError):ear_regions(np.zeros((300,300)),['background','lr','rr'],mask.size,150)

    def test_extension_preserves_original_hairs_and_selected_brow_side(self):
        labels=np.zeros((100,160),dtype=int);labels[35:42,20:55]=1;labels[35:42,105:140]=2
        allowed,protected=support(labels,['background','rb','lb'],(160,100),'extend-brows',reach=8,side='image-right')
        self.assertFalse(np.any((np.asarray(allowed)>0)&(np.asarray(protected)>0)))
        self.assertEqual(int((np.asarray(allowed)[:,:80]>0).sum()),0)
        self.assertGreater(int((np.asarray(allowed)[:,80:]>0).sum()),0)
        labels[:,80:]=0
        with self.assertRaises(ValueError):support(labels,['background','rb','lb'],(160,100),'extend-brows',side='image-right',center_x=80)

    def test_missing_glasses_does_not_authorize_an_unrelated_mask(self):
        with self.assertRaises(ValueError):support(np.zeros((100,160)),['background','eyeg'],(160,100),'glasses-detect')

    def test_seed_wrap_and_changed_prompt_batch_rejected_before_model_call(self):
        self.assertEqual(seeds_for(2**32-1),[2**32-1,0,1])
        image,mask=sample()
        with tempfile.TemporaryDirectory() as folder:
            paths=[]
            for seed in (42,43,44):
                request=request_for(image,mask,'custom','custom','different' if seed==43 else 'same',{'seed':seed})
                paths.append(write_request(Path(folder)/f'{seed}.zip',image,mask,request))
            batch=write_batch(Path(folder)/'batch.zip',paths);model=Mock()
            with self.assertRaises(ValueError):run_batch(model,batch,Path(folder)/'out')
            model.run.assert_not_called()

    def test_external_model_comparison_keeps_raw_changes_visible_and_protects_composite(self):
        image,mask=sample()
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);source=write_request(folder/'request.zip',image,mask,
                request_for(image,mask,'custom','custom','A feature'))
            candidate=folder/'raw.png';Image.new('RGB',image.size,'white').save(candidate)
            result=compare(source,candidate,folder/'comparisons',model_label='external-test-pipeline')
            self.assertGreater(result['raw_changed_outside_mask'],0)
            self.assertTrue(result['metrics']['outside_mask_identical'])
            self.assertTrue((Path(result['folder'])/'raw.png').is_file())
            with ZipFile(Path(result['folder'])/'bundle.zip') as archive:self.assertIn('raw.png',archive.namelist())
            Image.new('RGB',(5,5),'white').save(candidate)
            with self.assertRaises(ValueError):compare(source,candidate,folder/'comparisons',model_label='external-test-pipeline')


if __name__=='__main__':unittest.main()
