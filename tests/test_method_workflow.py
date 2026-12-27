"""Frozen inputs and isolated runs with synthetic renderers, never model-quality tests."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import Mock,MagicMock,patch
from zipfile import ZipFile

import numpy as np
from PIL import Image,ImageDraw

from evaluation.scripts.method_workflow import prepare_experiment,load_experiment,run_model,collect
from evaluation.scripts.method_notebooks import build,NOTEBOOKS
from evaluation.scripts.method_models import MethodModel

ROOT=Path(__file__).resolve().parents[1]


class MethodWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup);self.base=Path(temporary.name)
        self.images=[]
        for i in range(3):
            path=self.base/(str(i)+'.png');Image.new('RGB',(64,64),(50+i,80,120)).save(path);self.images.append(path)
        self.root=self.base/'experiment';self.detect=Mock(return_value=dict(pixel_xy=np.zeros((478,2)).tolist()))
        def mask(image,points,task,allow):
            result=Image.new('L',image.size);ImageDraw.Draw(result).rectangle((220,220,280,280),fill=255);return result
        self.mask=Mock(side_effect=mask)
        prepare_experiment(self.root,self.images,detector=self.detect,mask_builder=self.mask)
        self.models=[]

    def factory(self,profile,protocol,**kwargs):
        model=SimpleNamespace(profile=profile,metadata=dict(test_double=True,model='synthetic-renderer'),load=Mock(),close=Mock(),calls=[])
        def render(method,image,points,mask,prompt,seed,folder):
            model.calls.append((method,image.getpixel((0,0)),prompt['id']))
            return Image.new('RGB',image.size,(200,30,40)),dict(test_double=True)
        model.render=Mock(side_effect=render);self.models.append(model);return model

    def run_profile(self,profile,factory=None):
        with redirect_stdout(StringIO()):return run_model(self.root,profile,factory=factory or self.factory,source_sha256='controlled')

    def test_shared_inputs_are_reused_without_detection_and_tampering_is_rejected(self):
        first=load_experiment(self.root)
        self.assertEqual(self.detect.call_count,3);self.assertEqual(self.mask.call_count,9)
        second=prepare_experiment(self.root,self.images,detector=self.detect,mask_builder=self.mask)
        self.assertEqual(first,second);self.assertEqual(self.detect.call_count,3)
        mask=self.root/'shared/0/M01-mask.png';Image.new('L',(512,512),255).save(mask)
        with self.assertRaisesRegex(ValueError,'Eingabe verändert'):load_experiment(self.root)

    def test_changed_sources_or_prompts_require_a_new_experiment(self):
        Image.new('RGB',(64,64),'white').save(self.images[0])
        with self.assertRaisesRegex(ValueError,'EXPERIMENT_NAME'):prepare_experiment(self.root,self.images)

    def test_v2_softens_common_masks_without_expanding_permission_and_preserves_v1_behavior(self):
        path=self.root/'shared/0/M01-mask.png'
        with Image.open(path) as opened:new=np.asarray(opened).copy()
        original=np.asarray(self.mask(Image.new('RGB',(512,512)),None,None,None))
        self.assertTrue(np.all(new<=original));self.assertTrue(np.any((new>0)&(new<255)))
        protocol=load_experiment(self.root)['protocol'];protocol.pop('mask_feather_px');protocol['version']='methods-three-prompts-v1'
        old=self.base/'old'
        prepare_experiment(old,self.images,protocol=protocol,detector=self.detect,mask_builder=self.mask)
        with Image.open(old/'shared/0/M01-mask.png') as opened:self.assertTrue(np.array_equal(np.asarray(opened),original))

    def test_maskgan_loads_one_generator_for_both_variants_and_all_prompts_start_from_original(self):
        outcome=self.run_profile('maskgan');model=self.models[0]
        model.load.assert_called_once();model.close.assert_called_once();self.assertEqual(len(self.models),1)
        self.assertEqual(model.render.call_count,12)
        self.assertEqual({m for m,_,_ in model.calls},{'maskgan-global','maskgan-local'})
        self.assertEqual({pixel for _,pixel,_ in model.calls},{(50,80,120),(51,80,120),(52,80,120)})
        info=json.loads((outcome['run']/'run.json').read_text(encoding='utf-8'))
        self.assertEqual(sum(r['status']=='N/A' for r in info['results']),6)
        with ZipFile(outcome['archive']) as archive:
            self.assertIn('shared/manifest.json',archive.namelist());self.assertEqual(archive.testzip(),None)

    def test_warp_keeps_unsupported_beard_cells_and_exports_54_comparison_cells(self):
        outcome=self.run_profile('warp')
        self.assertEqual(self.models[0].render.call_count,6)
        comparison=collect(self.root)
        self.assertEqual(len(comparison['rows']),54)
        self.assertEqual(sum(r['status']=='executed' for r in comparison['rows']),6)
        self.assertEqual(sum(r['status']=='N/A' for r in comparison['rows']),9)
        self.assertEqual(len(comparison['pages']),3)
        html=(comparison['folder']/'index.html').read_text(encoding='utf-8')
        self.assertIn('Noch kein Ergebnis',html);self.assertIn('Nicht unterstützt',html)
        self.assertLess(html.index('<th>SDXL Inpainting'),html.index('<th>FLUX Fill'))
        with ZipFile(comparison['archive']) as archive:
            self.assertIn('index.html',archive.namelist());self.assertIn('images/0/M01/warp.png',archive.namelist())
        result=outcome['run']/'outputs/0/M01/warp/result.png';Image.new('RGB',(512,512),'white').save(result)
        with self.assertRaisesRegex(ValueError,'Ergebnisbild verändert'):collect(self.root)

    def test_memory_failure_stops_after_first_attempt_and_preserves_a_failed_zip(self):
        def factory(*args,**kwargs):
            model=self.factory(*args,**kwargs);model.render.side_effect=RuntimeError('CUDA out of memory controlled test');return model
        outcome=self.run_profile('sdxl',factory)
        self.assertEqual(self.models[0].render.call_count,1);self.assertEqual(outcome['status'],'failed')
        info=json.loads((outcome['run']/'run.json').read_text(encoding='utf-8'))
        self.assertEqual([r['status'] for r in info['results']].count('not_run'),8)
        self.assertTrue(outcome['archive'].is_file());self.assertIn('Traceback',info['traceback'])

    def test_different_source_versions_cannot_be_merged(self):
        first=self.run_profile('warp');second=self.run_profile('sdxl')
        path=second['run']/'run.json';info=json.loads(path.read_text(encoding='utf-8'));info['source_sha256']='different'
        path.write_text(json.dumps(info),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Quellversionen'):collect(self.root)


class MethodNotebookTests(unittest.TestCase):
    def test_maskgan_missing_drive_weights_can_be_uploaded_once_and_reused(self):
        cell=next(''.join(c['source']) for c in build('maskgan')['cells']
                  if c['cell_type']=='code' and 'from evaluation.scripts.method_checkpoints import' in ''.join(c['source']))
        with TemporaryDirectory() as directory:
            base=Path(directory)
            def upload(*,target_dir):
                (Path(target_dir)/'latest_net_G.pth').write_bytes(b'controlled local weights')
                return {'latest_net_G.pth':b'controlled local weights'}
            colab=ModuleType('google.colab');colab.files=SimpleNamespace(upload=Mock(side_effect=upload))
            google=ModuleType('google');google.colab=colab
            namespace=dict(Path=Path,MODEL_CACHE_ROOT=base/'cache',PROJECT_FOLDER=base/'project/shared',
                MASKGAN_CHECKPOINT='',MASKGAN_UPLOAD_IF_MISSING=True)
            with patch.dict('sys.modules',{'google':google,'google.colab':colab}),redirect_stdout(StringIO()):
                exec(cell,namespace)
                self.assertEqual(namespace['MASKGAN_CHECKPOINT'].read_bytes(),b'controlled local weights')
                namespace['MASKGAN_CHECKPOINT']='';exec(cell,namespace)
            colab.files.upload.assert_called_once()

    def test_each_notebook_runs_only_its_selected_model_and_all_generated_cells_compile(self):
        for profile,name in NOTEBOOKS.items():
            with self.subTest(profile=profile):
                notebook=build(profile);path=ROOT/'evaluation/notebooks'/name
                self.assertEqual(json.loads(path.read_text(encoding='utf-8')),notebook)
                codes=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
                for i,code in enumerate(codes):compile(code,name+':'+str(i),'exec')
                bootstrap=next(c for c in codes if 'state=install_environment(' in c)
                exec(bootstrap[:bootstrap.index('if sys.version_info')],{})
                namespace={'EXPERIMENT':Path('controlled'),'SHA256':'controlled'};exec(codes[0],namespace)
                cell=next(c for c in codes if 'outcome=run_model(' in c)
                colab=ModuleType('google.colab');colab.files=SimpleNamespace(download=Mock())
                google=ModuleType('google');google.colab=colab
                with patch.dict('sys.modules',{'google':google,'google.colab':colab}), \
                     patch('evaluation.scripts.method_workflow.run_model',return_value=dict(status='controlled',run='controlled',archive='controlled.zip')) as run, \
                     redirect_stdout(StringIO()):exec(cell,namespace)
                self.assertEqual(run.call_args.args,(Path('controlled'),profile));self.assertTrue(run.call_args.kwargs['allow_download'])
                colab.files.download.assert_called_once_with('controlled.zip')

    def test_collector_needs_no_gpu_and_never_installs_or_calls_a_diffusion_model(self):
        notebook=build();self.assertNotIn('accelerator',notebook['metadata'])
        code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'SOURCE=base64.b64decode' not in ''.join(c['source']))
        self.assertNotIn('run_model(',code);self.assertNotIn('download_model(',code);self.assertNotIn('diffusers==',code)
        self.assertIn('comparison=collect(EXPERIMENT)',code)


class ImageModelPolicyTests(unittest.TestCase):
    def test_sdxl_uses_prototype_beard_request_and_native_resolution_with_protected_pixels(self):
        from src.appearance.inpainting import SdxlInpainter
        from src.face_actions.plans import plan_for
        from evaluation.scripts import method_comparison as legacy
        protocol=json.loads((ROOT/'evaluation/configs/methods_three_prompts.json').read_text(encoding='utf-8'))
        image=Image.new('RGB',(512,512),(40,60,80));mask=Image.new('L',image.size)
        ImageDraw.Draw(mask).rectangle((220,220,280,280),fill=255);mask.putpixel((225,225),128)
        pipe=Mock(side_effect=lambda **kw:SimpleNamespace(images=[Image.new('RGB',(kw['width'],kw['height']),'white')]))
        editor=SdxlInpainter(pipeline=pipe,device='cpu');model=MethodModel('sdxl',protocol)
        with TemporaryDirectory() as directory,patch.dict(legacy.MODELS,{'sdxl':editor},clear=True):
            for prompt in protocol['prompts']:
                folder=Path(directory)/prompt['id'];folder.mkdir()
                result,details=model.render('sdxl',image,np.zeros((478,2)),mask,prompt,42,folder)
                request=details['request'];call=pipe.call_args.kwargs
                self.assertEqual((call['width'],call['height']),(1024,1024))
                self.assertEqual(call['prompt'],prompt['model_prompt'])
                self.assertEqual(call['generator'].initial_seed(),42)
                self.assertEqual(request['resolution_policy'],'requested_max_side')
                self.assertEqual(result.size,image.size)
                self.assertTrue(np.array_equal(np.asarray(result)[np.asarray(mask)==0],np.asarray(image)[np.asarray(mask)==0]))
                self.assertEqual(result.getpixel((225,225)),Image.composite(Image.new('RGB',image.size,'white'),image,mask).getpixel((225,225)))
                if prompt['task']=='add_beard':
                    prototype=plan_for(dict(schema_version=1,status='edit',reason=None,question=None,action=dict(
                        tool='inpaint',region='beard',operation='add',style='full_beard',color='current',
                        intensity='medium',selection='all',reference='current')))['job']
                    for field in ('region','operation','parameters','negative_prompt'):self.assertEqual(request[field],prototype[field])
                    self.assertNotEqual(request['inference_crop'],[0,0,512,512])
                else:
                    self.assertEqual(request['operation'],'custom')
                    self.assertEqual(request['inference_crop'],[0,0,512,512])

    def test_flux_nf4_encodes_all_prompts_before_loading_only_the_selected_image_transformer(self):
        import torch
        protocol=json.loads((ROOT/'evaluation/configs/methods_three_prompts.json').read_text(encoding='utf-8'))
        events=[];text_pipe=MagicMock();image_pipe=MagicMock()
        text_pipe.encode_prompt.side_effect=lambda **kw:(torch.full((1,2,4),len(events)),torch.ones(1,4),None)
        def pipeline(*args,**kw):
            phase='text' if kw.get('transformer','missing') is None else 'image'
            events.append(phase);return text_pipe if phase=='text' else image_pipe
        loader=Mock(side_effect=pipeline)
        diffusers=ModuleType('diffusers');transformers=ModuleType('transformers')
        diffusers.FluxFillPipeline=SimpleNamespace(from_pretrained=loader)
        unused=Mock();diffusers.FluxKontextPipeline=SimpleNamespace(from_pretrained=unused)
        diffusers.FluxTransformer2DModel=SimpleNamespace(from_pretrained=Mock(side_effect=lambda *a,**kw:events.append('transformer') or object()))
        diffusers.BitsAndBytesConfig=lambda **kw:kw
        transformers.T5EncoderModel=SimpleNamespace(from_pretrained=Mock(side_effect=lambda *a,**kw:events.append('encoder') or object()))
        transformers.BitsAndBytesConfig=lambda **kw:kw
        with patch.dict('sys.modules',{'diffusers':diffusers,'transformers':transformers}), \
             patch('torch.cuda.is_bf16_supported',return_value=False), \
             patch('evaluation.scripts.method_models.release',side_effect=lambda:events.append('released-text')):
            model=MethodModel('flux-fill',protocol);model._load_flux('controlled/model','fixed-revision')
        self.assertEqual(events,['encoder','text','released-text','transformer','image'])
        self.assertEqual(text_pipe.encode_prompt.call_count,3);unused.assert_not_called()
        self.assertIs(model.pipeline,image_pipe);self.assertEqual(len(model.embeddings),3)
        image_kwargs=loader.call_args_list[1].kwargs
        self.assertIsNone(image_kwargs['text_encoder']);self.assertIsNone(image_kwargs['text_encoder_2'])
        self.assertEqual(image_kwargs['revision'],'fixed-revision')
        self.assertTrue(model.metadata['quantization'].startswith('NF4'))

    def test_flux_fill_preserves_outside_mask_while_kontext_keeps_global_output(self):
        protocol=json.loads((ROOT/'evaluation/configs/methods_three_prompts.json').read_text(encoding='utf-8'))
        image=Image.new('RGB',(32,32),'white');mask=Image.new('L',image.size)
        ImageDraw.Draw(mask).rectangle((10,10,20,20),fill=255)
        with TemporaryDirectory() as directory:
            for profile in ('flux-fill','flux-kontext'):
                model=MethodModel(profile,protocol,flux_quantization='full')
                model.pipeline=Mock(return_value=SimpleNamespace(images=[Image.new('RGB',image.size,'blue')]))
                folder=Path(directory)/profile;folder.mkdir()
                result,details=model.render(profile,image,np.zeros((478,2)),mask,protocol['prompts'][0],42,folder)
                self.assertEqual(result.getpixel((15,15)),(0,0,255))
                self.assertEqual(result.getpixel((0,0)),(255,255,255) if profile=='flux-fill' else (0,0,255))
                self.assertEqual(image.getpixel((0,0)),(255,255,255))
                kwargs=model.pipeline.call_args.kwargs
                self.assertEqual(kwargs['prompt'],protocol['prompts'][0]['model_prompt'])
                if profile=='flux-kontext':self.assertFalse(kwargs['_auto_resize']);self.assertNotIn('mask_image',kwargs)


if __name__=='__main__':unittest.main()
