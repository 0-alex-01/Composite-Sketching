"""GPU exchange and compositing contracts. Inference is explicitly substituted."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.appearance.inpainting import SdxlInpainter
from src.appearance.packages import load_request, parameters, request_for, write_request
from src.appearance.prepare_colab import build_notebook
from src.appearance.service import AppearanceService, digest
from tests.test_appearance import sample, png, encoded, wait, Provider


def package(folder):
    image,mask=sample()
    request=request_for(image,mask,'beard','remove_beard','A clean-shaven face',{'seed':123})
    path=write_request(Path(folder)/'request.zip',image,mask,request)
    return image,mask,request,path


def pipeline():
    return Mock(side_effect=lambda **kwargs:SimpleNamespace(images=[Image.new('RGB',(kwargs['width'],kwargs['height']),'white')]))


class AppearanceInpaintingTests(unittest.TestCase):
    def test_package_roundtrip_and_wrong_mask_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            image,mask,request,path=package(folder)
            restored=load_request(path)
            self.assertEqual(digest(restored[0]),digest(image));self.assertEqual(restored[2],request)
            changed=mask.copy();changed.putpixel((2,2),255)
            bad=write_request(Path(folder)/'bad.zip',image,changed,request)
            with self.assertRaisesRegex(ValueError,'passen nicht'):load_request(bad)

    def test_parameters_and_operation_scope_are_bounded(self):
        for options in ({'steps':1},{'seed':True},{'max_side':4096},{'strength':1},
                        {'guidance':float('inf')},{'unexpected':42}):
            with self.subTest(options=options),self.assertRaises(ValueError):parameters(options)
        image,mask=sample()
        with self.assertRaises(ValueError):request_for(image,mask,'skin','remove_beard','clean-shaven')
        with self.assertRaises(ValueError):request_for(image,mask,'hair','hairstyle','')
        with self.assertRaises(ValueError):request_for(image,mask,'beard','remove_beard','clean-shaven',[])

    def test_padding_soft_compositing_seed_and_pipeline_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            image,mask,request,path=package(folder);model=pipeline()
            editor=SdxlInpainter(pipeline=model,device='cpu')
            first=editor.run(path,Path(folder)/'results');second=editor.run(path,Path(folder)/'results')
            self.assertEqual(model.call_count,2)
            call=model.call_args.kwargs
            self.assertEqual((call['width'],call['height']),(64,64))
            self.assertEqual(call['mask_image'].getpixel((0,60)),0)
            self.assertEqual(call['generator'].initial_seed(),123)
            with Image.open(Path(first['folder'])/'result.png') as output:
                source,after=np.asarray(image),np.asarray(output)
                self.assertTrue(np.array_equal(source[np.asarray(mask)==0],after[np.asarray(mask)==0]))
                self.assertTrue(np.any(source!=after))
            self.assertNotEqual(first['folder'],second['folder'])

    def test_bad_manifest_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            image,mask,request,path=package(folder)
            bad=write_request(Path(folder)/'bad.zip',image,mask,dict(request,image_sha256='wrong'))
            editor=SdxlInpainter()
            with patch.object(editor,'load') as load:
                with self.assertRaises(ValueError):editor.run(bad,folder)
                load.assert_not_called()

    def test_browser_export_generation_and_bound_import(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(Path(folder)/'work',provider=Provider());self.addCleanup(service.close)
            image,mask=sample();ident=service.upload(png(image))['image_id']
            exported=wait(service,service.submit(dict(image_id=ident,action='export_inpaint',revision=0,
                region='beard',operation='remove_beard',prompt='A clean-shaven face',mask=encoded(mask))))
            self.assertEqual(exported['status'],'done',exported)
            self.assertIsNone(service.entry(ident)['latest'])
            source=service.artifact(ident,'request.zip',exported['outcome']['run_id'])
            outcome=SdxlInpainter(pipeline=pipeline(),device='cpu').run(source,Path(folder)/'gpu')
            payload=dict(image_id=ident,action='import_inpaint',region='beard',revision=0,
                content=base64.b64encode(Path(outcome['archive']).read_bytes()).decode())
            imported=wait(service,service.submit(payload))
            self.assertEqual(imported['status'],'done',imported)
            self.assertTrue(imported['outcome']['metrics']['outside_mask_identical'])
            self.assertGreater(imported['outcome']['metrics']['changed_pixels'],0)
            other=service.upload(png(Image.new('RGB',image.size,'black')))['image_id']
            wrong=wait(service,service.submit(dict(payload,image_id=other)))
            self.assertEqual(wrong['status'],'error')
            self.assertIsNone(service.entry(other)['latest'])

    def test_import_rejects_unauthorized_pixel_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(Path(folder)/'work',provider=Provider());self.addCleanup(service.close)
            image,mask,request,path=package(folder);ident=service.upload(png(image))['image_id']
            stream=BytesIO()
            with ZipFile(stream,'w') as archive:
                archive.writestr('base.png',png(image));archive.writestr('mask.png',png(mask))
                archive.writestr('result.png',png(Image.new('RGB',image.size,'white')))
                archive.writestr('request.json',json.dumps(request))
            result=wait(service,service.submit(dict(image_id=ident,action='import_inpaint',region='beard',revision=0,
                content=base64.b64encode(stream.getvalue()).decode())))
            self.assertEqual(result['status'],'error')
            self.assertIn('außerhalb',result['error'])
            self.assertIsNone(service.entry(ident)['latest'])

    def test_notebook_self_contained_compiles_and_has_no_outputs(self):
        notebook=build_notebook()
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),f'appearance-cell-{index}','exec')
                self.assertFalse(cell['outputs']);self.assertIsNone(cell['execution_count'])
        sources='\n'.join(''.join(cell['source']) for cell in notebook['cells'])
        self.assertIn('load_request(request_path)',sources)
        self.assertIn("getattr(previous, 'pipeline', None)",sources)
        self.assertNotIn('from src.llm_edit',sources)


if __name__=='__main__':unittest.main()
