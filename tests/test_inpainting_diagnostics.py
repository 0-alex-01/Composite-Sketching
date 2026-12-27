"""Raw model results survive transport without gaining adoption privileges."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from zipfile import ZipFile,ZIP_DEFLATED
from urllib.request import urlopen

import numpy as np
from PIL import Image

from src.appearance.diagnostics import FILES,manifest
from src.appearance.inpainting import SdxlInpainter
from src.appearance.packages import request_for,write_request
from src.appearance.service import AppearanceService,digest
from src.appearance.server import create_server
from tests.test_appearance import sample,png,wait
from tests.test_appearance_inpainting import pipeline


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name)
        self.image,self.mask=sample();self.mask.putpixel((20,20),128)
        self.service=AppearanceService(self.folder/'local');self.addCleanup(self.service.close)
        self.ident=self.service.upload(png(self.image))['image_id']
        request=request_for(self.image,self.mask,'custom','custom','A new feature',{'max_side':512})
        source=write_request(self.folder/'request.zip',self.image,self.mask,request)
        self.output=SdxlInpainter(pipeline=pipeline(),device='cpu').run(source,self.folder/'gpu')
        with ZipFile(self.output['archive']) as archive:self.data={name:archive.read(name) for name in archive.namelist()}

    def archive(self,data):
        result=BytesIO()
        with ZipFile(result,'w',ZIP_DEFLATED) as archive:
            for name,content in data.items():archive.writestr(name,content)
        return base64.b64encode(result.getvalue()).decode()

    def submit(self,data):
        return wait(self.service,self.service.submit(dict(image_id=self.ident,revision=0,region='custom',
            action='import_inpaint',content=self.archive(data))))

    def test_raw_outside_changes_and_soft_blending_visible_but_only_composite_can_be_adopted(self):
        outcome=self.submit(self.data);self.assertEqual(outcome['status'],'done',outcome)
        details=outcome['outcome'];diagnostic=details['diagnostics']
        self.assertTrue(diagnostic['available']);self.assertGreater(diagnostic['raw_changed_outside_mask'],0)
        self.assertGreater(diagnostic['compositing_changed_pixels'],0);self.assertEqual(diagnostic['soft_mask_pixels'],1)
        self.assertTrue(details['metrics']['outside_mask_identical'])
        for name in FILES:self.assertTrue(self.service.artifact(self.ident,name,details['run_id']).is_file())
        entry=self.service.entry(self.ident)
        with Image.open(entry['latest']/'raw_candidate.png') as raw,Image.open(entry['latest']/'result.png') as result:
            self.assertNotEqual(digest(raw),digest(result));expected=digest(result)
        adopted=wait(self.service,self.service.submit(dict(image_id=self.ident,revision=0,action='adopt')))
        self.assertEqual(adopted['status'],'done');self.assertEqual(digest(entry['base']),expected)

    def test_missing_or_changed_raw_artifact_is_rejected_without_overwriting_latest(self):
        good=self.submit(self.data);latest=self.service.entry(self.ident)['latest']
        self.assertEqual(good['status'],'done',good)
        for change in ('missing','hash','self-consistent-forgery'):
            with self.subTest(change=change):
                data=dict(self.data)
                if change=='missing':del data['model_output.png']
                else:
                    with Image.open(BytesIO(data['model_output.png'])) as opened:image=opened.copy()
                    image.putpixel((10,10),(0,0,0));data['model_output.png']=png(image)
                    if change=='self-consistent-forgery':
                        request=json.loads(data['request.json']);images={}
                        for name in FILES:
                            with Image.open(BytesIO(data[name])) as opened:images[name]=opened.copy()
                        request['diagnostics']=manifest(images);data['request.json']=json.dumps(request).encode()
                result=self.submit(data);self.assertEqual(result['status'],'error',result)
                self.assertEqual(self.service.entry(self.ident)['latest'],latest)

    def test_legacy_result_has_no_invented_raw_image(self):
        request=json.loads(self.data['request.json']);del request['diagnostics']
        data={name:content for name,content in self.data.items() if name not in FILES}
        data['request.json']=json.dumps(request).encode()
        result=self.submit(data);self.assertEqual(result['status'],'done',result)
        self.assertFalse(result['outcome']['diagnostics']['available'])
        self.assertFalse((self.service.entry(self.ident)['latest']/'raw_candidate.png').exists())

    def test_result_mask_endpoint_is_frozen_while_current_mask_changes(self):
        result=self.submit(self.data)['outcome'];entry=self.service.entry(self.ident)
        changed=Image.new('L',self.image.size,255);changed.save(entry['folder']/'mask.png')
        server=create_server(self.service,0);threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            prefix=f'http://127.0.0.1:{server.server_port}/api/images/{self.ident}/'
            with urlopen(prefix+'mask-data') as response:live=json.load(response)
            with urlopen(prefix+'runs/'+result['run_id']+'/mask-data') as response:used=json.load(response)
            self.assertEqual(base64.b64decode(live['data']),changed.tobytes())
            self.assertEqual(base64.b64decode(used['data']),self.mask.tobytes())
            for name in FILES:
                with urlopen(prefix+'runs/'+result['run_id']+'/'+name) as response:self.assertEqual(response.status,200)
        finally:server.shutdown();server.server_close()


if __name__=='__main__':unittest.main()
