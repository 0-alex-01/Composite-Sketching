"""Critical integration checks; models here are deliberately synthetic adapters."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.face_actions.contract import schema,validate
from src.face_actions.plans import plan_for
from src.integrated_prototype.language import GermanInterpreter
from src.integrated_prototype.model_pool import ModelPool
from src.warping.face.parameters import FaceParameters
from src.warping.face.shapes import target_shape
from src.experimental_lab.geometry import face_regions,protection
from tests.test_experimental_lab import mesh


class ContourIntegrationTests(unittest.TestCase):
    def test_all_new_operations_reach_the_real_warp_and_preserve_protected_pixels(self):
        from src.warping.common.deformation import warp_regions
        from src.warping.face.model import SPEC
        from src.warping.common.geometry import polygon_distance
        points=mesh()
        region=face_regions(points,(300,300))[0]['face']
        region['protected_polygons']=protection(points)
        region['protection_fade_px']=20
        image=Image.fromarray(np.random.default_rng(42).integers(0,256,(300,300,3),dtype='uint8'))
        y,x=np.mgrid[:300,:300]
        protected=np.zeros((300,300),dtype=bool)
        for polygon in region['protected_polygons']:protected |= polygon_distance(x,y,np.asarray(polygon))>=0
        for operation in ('jaw_angularity','chin_roundness','chin_angularity','cheekbone_definition','forehead_height'):
            with self.subTest(operation=operation):
                result,mask,metrics=warp_regions(image,{'face':region},{'face':FaceParameters(**{operation:.01})},SPEC,fit_grid_step=4)
                self.assertGreater(np.count_nonzero(np.any(np.asarray(result)!=np.asarray(image),axis=2)),0)
                np.testing.assert_array_equal(np.asarray(result)[protected],np.asarray(image)[protected])

    def test_silhouette_operations_are_distinct_from_width_and_have_opposite_directions(self):
        region=face_regions(mesh(),(300,300))[0]['face'];source=np.asarray(region['points'])
        for operation in ('jaw_angularity','chin_roundness','chin_angularity','cheekbone_definition','forehead_height'):
            up=target_shape(region,FaceParameters(**{operation:.02}),'face')
            down=target_shape(region,FaceParameters(**{operation:-.02}),'face')
            np.testing.assert_allclose(up-source,source-down,atol=1e-10)
            self.assertTrue(np.allclose(up[[2,10]],source[[2,10]]))
            self.assertGreater(np.linalg.norm(up-source),0)

    def test_new_german_wishes_use_exact_controls_and_validated_plans(self):
        cases=[('Der Kiefer kantiger','jaw_angularity','increase'),('Die Kieferkontur weicher','jaw_angularity','decrease'),
               ('Das Kinn runder','chin_roundness','increase'),('Das Kinn spitzer','chin_roundness','decrease'),
               ('Das Kinn kantiger','chin_angularity','increase'),('Das Kinn weicher','chin_angularity','decrease'),
               ('Die Wangenknochen ausgeprägter','cheekbone_definition','increase'),
               ('Die Wangenkonturen weicher','cheekbone_definition','decrease'),
               ('Die Stirn höher','forehead_height','increase'),('Die Stirn niedriger','forehead_height','decrease')]
        for text,operation,direction in cases:
            value,_=GermanInterpreter().interpret(text)
            self.assertEqual(value['action']['operation'],operation)
            self.assertEqual(value['action']['direction'],direction)
            self.assertTrue(plan_for(value)['executable'])

    def test_hairstyles_use_reviewed_mask_and_three_five_variant_path(self):
        from src.appearance.hair import hairstyle_mask
        labels=np.zeros((300,300),dtype='uint8');labels[10:60,45:255]=1
        points=mesh()
        short=hairstyle_mask(labels,['background','hair'],points,(300,300),'short')
        long=hairstyle_mask(labels,['background','hair'],points,(300,300),'long')
        self.assertGreater(np.count_nonzero(long),np.count_nonzero(short))
        self.assertEqual(np.asarray(long)[int(points[1,1]),int(points[1,0])],0)
        for text,style in [('Die Haare lockiger','curly'),('Die Haare länger','long'),('Kurze blonde Haare','short')]:
            value,_=GermanInterpreter().interpret(text);self.assertEqual(value['action']['style'],style)
            plan=plan_for(value);self.assertEqual(plan['tool'],'inpaint');self.assertEqual(plan['mask']['hairstyle'],style)
            self.assertTrue(plan['requires_visual_review'])
            self.assertEqual(plan['job']['operation'],'hairstyle')
        with self.assertRaises(ValueError):hairstyle_mask(np.zeros_like(labels),['background','hair'],points,(300,300),'long')


class ResourceTests(unittest.TestCase):
    def test_switch_evicts_model_and_releases_hooks_before_next_factory(self):
        events=[];pool=ModelPool()
        pipeline=SimpleNamespace(remove_all_hooks=lambda:events.append('unhooked'))
        model=SimpleNamespace(pipeline=pipeline,model=object(),tokenizer=object(),tokenizer_data=object())
        with pool.lease('sdxl',lambda:model):pass
        def qwen():
            self.assertIsNone(model.pipeline);self.assertIsNone(model.model)
            self.assertEqual(events,['unhooked'])
            return SimpleNamespace(model=object())
        with pool.lease('qwen',qwen) as loaded:
            with pool.lease('qwen',lambda:self.fail('same model reloaded')) as same:self.assertIs(same,loaded)
        with self.assertRaises(RuntimeError):
            with pool.lease('failed',lambda:(_ for _ in ()).throw(RuntimeError('controlled failure'))):pass
        self.assertIsNone(pool.model);self.assertIsNone(pool.name)

    def test_proxy_access_requires_explicit_origin_and_retains_csrf_checks(self):
        from src.integrated_prototype.browser import BrowserWorkbench,create_server
        from urllib.request import Request,urlopen
        from urllib.error import HTTPError
        import threading
        studio=BrowserWorkbench();server=create_server(studio,0,trusted_origins=('https://private.example',))
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(studio.close);self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url=f'http://127.0.0.1:{server.server_port}'
        with urlopen(Request(url+'/api/state',headers={'Host':'private.example','Origin':'https://private.example'})) as response:self.assertEqual(response.status,200)
        for headers in ({'Host':'attacker.example'},{'Origin':'https://attacker.example'}):
            with self.assertRaises(HTTPError):urlopen(Request(url+'/api/state',headers=headers))
        with self.assertRaises(HTTPError):urlopen(Request(url+'/api/action',data=b'{}',headers={'Host':'private.example','Origin':'https://private.example'}))

    def test_authenticated_proxy_accepts_rewritten_host_but_rejects_missing_key_and_foreign_origin(self):
        import threading
        from urllib.request import Request,urlopen
        from urllib.error import HTTPError
        from src.integrated_prototype.browser import BrowserWorkbench,create_server
        key='a'*40
        studio=BrowserWorkbench();server=create_server(studio,0,trusted_origins=('https://private.example',),proxy_token=key)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(studio.close);self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url=f'http://127.0.0.1:{server.server_port}'
        with urlopen(Request(url+'/?studio_key='+key,headers={'Host':'rewritten.internal:8080'})) as response:
            self.assertEqual(response.status,200)
            self.assertIn('HttpOnly',response.headers['Set-Cookie'])
        headers={'Host':'rewritten.internal:8080','Cookie':'studio_key='+key,'Origin':'https://private.example'}
        with urlopen(Request(url+'/api/state',headers=headers)) as response:self.assertEqual(response.status,200)
        for bad in ({'Host':'rewritten.internal:8080'},dict(headers,Origin='https://attacker.example')):
            with self.assertRaises(HTTPError):urlopen(Request(url+'/api/state',headers=bad))
        with self.assertRaises(HTTPError):urlopen(Request(url+'/api/action',data=b'{}',headers=headers))


class OcclusionTests(unittest.TestCase):
    def test_hand_presence_alone_is_not_face_occlusion(self):
        from src.data_pipeline.occlusion import hand_overlap,review_reasons
        from src.data_pipeline.quality import DEFAULTS
        points=mesh()
        away=hand_overlap(points,[[[1,1],[10,1],[10,10],[1,10]]],(300,300))
        self.assertEqual(review_reasons({'hands':away},DEFAULTS),[])
        over=hand_overlap(points,[[[100,100],[200,100],[200,200],[100,200]]],(300,300))
        self.assertIn('hand_overlaps_face',review_reasons({'hands':over},DEFAULTS))

    def test_unknown_objects_stay_unknown_after_successful_hand_detection(self):
        from src.data_pipeline.quality import assess,DEFAULTS
        image=Image.new('RGB',(300,300),'gray')
        detection=dict(pixel_xy=mesh().tolist(),facial_transformation_matrix=np.eye(4).tolist(),
            occlusions={'hands':{'hands_detected':0,'overlap':{'face':0.}}})
        result=assess(image,detection,dict(DEFAULTS,require_occlusion_check=True))
        self.assertEqual(result['occlusions']['status'],'partially_measured')
        self.assertIn('face_mask',result['occlusions']['unavailable'])
        self.assertIn('occlusion_unverified',result['preferences'])


if __name__=='__main__':unittest.main()
