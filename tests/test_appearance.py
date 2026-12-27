"""Manual color editing, iris geometry and real HTTP/artifact contracts."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.appearance.colors import recolor, to_lab
from src.appearance.masks import iris_mask, feather_inside
from src.appearance.server import create_server
from src.appearance.service import AppearanceService, digest, read_mask, mask_payload
from src.landmarks.mapping import EYES


def png(image):
    buffer=BytesIO();image.save(buffer,format='PNG');return buffer.getvalue()


def encoded(image):return base64.b64encode(png(image)).decode()


def sample():
    yy,xx=np.mgrid[:48,:64]
    image=Image.fromarray(np.stack((80+xx,100+yy,80+xx//2),axis=-1).astype('uint8'))
    mask=Image.new('L',image.size);mask.paste(255,(12,10,40,32))
    return image,mask


def landmarks():
    points=np.zeros((478,2))
    for center,(upper,lower,center_id,rim_ids) in zip(((30,40),(90,40)),EYES):
        cx,cy=center
        for chain,sign in ((upper,-1),(lower,1)):
            for index,ident in enumerate(chain):
                t=index/(len(chain)-1)
                points[ident]=(cx-15+30*t,cy+sign*6*np.sin(np.pi*t))
        points[center_id]=center
        for ident,offset in zip(rim_ids,((10,0),(0,-10),(-10,0),(0,10))):points[ident]=np.array(center)+offset
    return points


def wait(service,job):
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        state=service.state(job['id'])
        if state['status']!='running':return state
        time.sleep(.01)
    raise AssertionError('Auftrag blieb aktiv')


class Provider:
    def generate(self,image,region,**options):
        return sample()[1],dict(provider='controlled-mask-test',note='Synthetic geometry')


class AppearanceTests(unittest.TestCase):
    def test_neutral_is_exact_and_outside_soft_mask_stays_identical(self):
        image,mask=sample();mask=feather_inside(mask,2)
        self.assertEqual(recolor(image,mask,amount=0).tobytes(),image.tobytes())
        result=recolor(image,mask,color='#567bb3',amount=.7)
        source,after=np.asarray(image),np.asarray(result)
        self.assertTrue(np.array_equal(source[np.asarray(mask)==0],after[np.asarray(mask)==0]))
        self.assertGreater(np.count_nonzero(source!=after),0)
        self.assertLess(float(np.max(np.abs(to_lab(source)[...,0]-to_lab(after)[...,0]))),1.)

    def test_brightness_and_target_lightness_keep_local_detail(self):
        image,mask=sample();inside=np.asarray(mask)==255
        lighter=recolor(image,mask,amount=0,brightness=10)
        self.assertGreater(np.mean(to_lab(np.asarray(lighter))[...,0][inside]),np.mean(to_lab(np.asarray(image))[...,0][inside])+9)
        target=recolor(image,mask,color='#c6ad93',amount=.6,preserve_luminance=False)
        self.assertGreater(float(np.std(to_lab(np.asarray(target))[...,0][inside])),1)

    def test_invalid_requests_never_silently_clip(self):
        image,mask=sample()
        for options in ({'amount':2},{'amount':float('nan')},{'brightness':True},{'saturation':-1},
                        {'color':'blue'},{'preserve_luminance':'yes'}):
            with self.subTest(options=options),self.assertRaises(ValueError):recolor(image,mask,**options)
        for invalid in (Image.new('L',(1,1)),Image.new('L',image.size)):
            with self.assertRaises(ValueError):recolor(image,invalid)

    def test_iris_side_pupil_eyelid_and_reflection_are_protected(self):
        image=Image.new('RGB',(120,80),'#786b56');image.putpixel((35,40),(250,250,250))
        mask=iris_mask(image,landmarks(),side='image-left',feather=0)
        values=np.asarray(mask)
        self.assertEqual(values[40,30],0)  # geometric pupil
        self.assertEqual(values[40,35],0)  # bright reflection
        self.assertEqual(values[31,30],0)  # iris disk behind upper eyelid
        self.assertEqual(values[40,38],255)
        self.assertFalse(values[:,60:].any())
        right=iris_mask(image,landmarks(),side='image-right',feather=0)
        self.assertFalse(np.asarray(right)[:,:60].any())
        self.assertTrue(np.asarray(right)[:,60:].any())
        with self.assertRaises(ValueError):iris_mask(image,np.zeros((468,2)))

    def test_feather_only_shrinks_authorized_support(self):
        mask=sample()[1];soft=feather_inside(mask,4)
        self.assertTrue(np.all(np.asarray(soft)<=np.asarray(mask)))
        self.assertGreater(len(np.unique(soft)),2)

    def test_canvas_rgba_mask_roundtrip_and_invalid_mask_rejection(self):
        image,mask=sample()
        self.assertEqual(read_mask(encoded(mask.convert('RGBA')),image.size).tobytes(),mask.tobytes())
        transparent=Image.new('RGBA',image.size,(255,255,255,0))
        with self.assertRaises(ValueError):read_mask(encoded(transparent),image.size)
        for invalid in (Image.new('L',(2,2)),Image.new('RGB',image.size,'red')):
            with self.assertRaises(ValueError):read_mask(encoded(invalid),image.size)

    def test_gray8_mask_transfer_is_exact_and_rejects_bad_dimensions_or_bytes(self):
        values=Image.fromarray(np.array([[0,1,127],[255,200,0]],dtype='uint8'))
        raw=mask_payload(values)
        self.assertEqual(read_mask(raw,values.size).tobytes(),values.tobytes())
        for invalid in (dict(raw,width=2),dict(raw,width=True),dict(raw,data='AA=='),
                        dict(raw,encoding='rgb'),dict(raw,extra='ignored'),
                        mask_payload(Image.new('L',values.size))):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):read_mask(invalid,values.size)

    def test_neutral_color_job_reports_no_change_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(folder,provider=Provider());self.addCleanup(service.close)
            image,mask=sample();ident=service.upload(png(image))['image_id']
            state=wait(service,service.submit(dict(image_id=ident,revision=0,action='color',region='skin',
                mask=mask_payload(mask),parameters={'amount':0})))
            self.assertEqual(state['status'],'done',state)
            self.assertEqual(state['outcome']['metrics']['changed_pixels'],0)
            self.assertIn('Keine Pixel',state['outcome']['message'])

    def test_exports_preserve_original_and_do_not_modify_base_until_adopted(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(folder,provider=Provider());self.addCleanup(service.close)
            image,mask=sample();uploaded=service.upload(png(image));ident=uploaded['image_id']
            first=wait(service,service.submit(dict(image_id=ident,revision=0,action='color',region='skin',mask=encoded(mask),parameters={'color':'#586c96'})))
            self.assertEqual(first['status'],'done',first)
            run=first['outcome']['run_id'];entry=service.entry(ident)
            self.assertEqual(digest(entry['base']),digest(image))
            self.assertTrue(first['outcome']['metrics']['outside_mask_identical'])
            with ZipFile(service.artifact(ident,'bundle.zip',run)) as archive:
                self.assertTrue({'original.png','base.png','mask.png','result.png','difference.png','request.json','metrics.json'}<=set(archive.namelist()))
                self.assertEqual(json.loads(archive.read('request.json'))['image_sha256'],digest(image))
            adopted=wait(service,service.submit(dict(image_id=ident,action='adopt')))
            self.assertEqual(adopted['status'],'done',adopted)
            self.assertNotEqual(digest(entry['base']),digest(image))
            stale=wait(service,service.submit(dict(image_id=ident,revision=0,action='color',region='skin',mask=encoded(mask))))
            self.assertEqual(stale['status'],'error')
            wait(service,service.submit(dict(image_id=ident,action='reset')))
            self.assertEqual(digest(entry['base']),digest(image))
            self.assertTrue(service.artifact(ident,'bundle.zip',run).is_file())

    def test_bad_color_or_empty_mask_does_not_create_result(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(folder,provider=Provider());self.addCleanup(service.close)
            image,mask=sample();ident=service.upload(png(image))['image_id']
            outcome=wait(service,service.submit(dict(image_id=ident,revision=0,action='color',region='skin',mask=encoded(mask),parameters={'amount':9})))
            self.assertEqual(outcome['status'],'error')
            self.assertIsNone(service.entry(ident)['latest'])
            for name,run in (('../original.png',None),('result.png','../../x')):
                with self.assertRaises(ValueError):service.artifact(ident,name,run)

    def test_http_upload_mask_apply_and_download(self):
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(folder,provider=Provider());server=create_server(service,0)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url=f'http://127.0.0.1:{server.server_port}'
            def call(path,payload=None,**headers):
                return urlopen(Request(url+path,data=None if payload is None else json.dumps(payload).encode(),
                    headers={'Content-Type':'application/json','X-Appearance':'1',**headers}),timeout=10)
            try:
                with call('/') as response:self.assertIn(b'mask-editor',response.read())
                with call('/api/images',dict(content=encoded(sample()[0]),filename='test.png')) as response:ident=json.load(response)['image_id']
                with call('/api/jobs',dict(image_id=ident,action='mask',region='skin',revision=0)) as response:job=json.load(response)
                self.assertEqual(wait(service,job)['status'],'done')
                with call(f'/api/images/{ident}/mask-data') as response:raw=json.load(response)
                self.assertEqual(read_mask(raw,sample()[0].size).tobytes(),sample()[1].tobytes())
                with call('/api/masks/png',dict(image_id=ident,mask=raw)) as response:
                    content=response.read()
                    self.assertIn('mask.png',response.headers['Content-Disposition'])
                with Image.open(BytesIO(content)) as exported:
                    self.assertEqual(exported.mode,'L');self.assertEqual(exported.tobytes(),sample()[1].tobytes())
                with call('/api/masks/decode',dict(image_id=ident,mask=base64.b64encode(content).decode())) as response:
                    self.assertEqual(json.load(response),raw)
                with call('/api/jobs',dict(image_id=ident,action='color',region='skin',revision=0,mask=raw)) as response:job=json.load(response)
                state=wait(service,job);self.assertEqual(state['status'],'done',state)
                with call(f"/api/images/{ident}/runs/{state['outcome']['run_id']}/result.png") as response:self.assertEqual(Image.open(response).size,sample()[0].size)
                with self.assertRaises(HTTPError):call('/api/images',dict(content='bad'),Origin='https://example.com')
            finally:server.shutdown();server.server_close();service.close();thread.join(timeout=5)


if __name__=='__main__':unittest.main()
