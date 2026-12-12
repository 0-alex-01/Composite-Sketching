from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
import numpy as np
from PIL import Image

from src.data_pipeline.prepare import prepare
from src.data_pipeline.embeddings import build_index,SearchIndex
from tests.test_mediapipe_landmarks import synthetic_mesh


class Encoder:
    metadata=dict(model_id='test-only-encoder',version=1)
    def __init__(self):self.calls=0
    def encode_images(self,images):
        self.calls+=len(images)
        return np.asarray([np.asarray(image).mean(axis=(0,1))+1 for image in images])
    def encode_text(self,text):return np.array([[1.,2.,3.]])


class PipelineTests(unittest.TestCase):
    def test_missing_model_never_calls_http(self):
        from unittest.mock import patch
        from src.data_pipeline.embeddings import HFEncoder
        with patch('huggingface_hub.snapshot_download',side_effect=FileNotFoundError('missing')),patch('requests.sessions.Session.request',side_effect=AssertionError('network forbidden')):
            with self.assertRaisesRegex(ValueError,'fehlt im HF-Cache'):HFEncoder()

    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);self.root=self.base/'daten';self.root.mkdir()
        (self.root/'00000').mkdir();(self.root/'01000').mkdir()
        self.out=self.base/'prepared';self.calls=0
        self.config=dict(min_sharpness=0,max_mouth_open=10,min_eye_open=0,max_yaw=180,max_pitch=180,max_roll=180,min_side=10)
    def detect(self,path):
        self.calls+=1
        points=synthetic_mesh();points[[234,454,10,152]]=[[40,150],[260,150],[150,40],[150,265]]
        return dict(pixel_xy=points.tolist(),facial_transformation_matrix=np.eye(4).tolist(),model={'test':True})
    def run_prepare(self,**kwargs):return prepare(self.root,self.out,config=self.config,detector=self.detect,progress=lambda _:None,**kwargs)
    def image(self,path,color):Image.new('RGB',(300,300),color).save(self.root/path)

    def test_partial_run_after_config_change_does_not_accept_stale_decisions(self):
        self.image('00000/a.png','red');self.image('00000/b.png','blue')
        self.run_prepare()
        encoder=Encoder();indexdir=self.base/'index'
        build_index(self.out,indexdir,encoder,progress=lambda _:None)
        self.config['max_yaw']=170
        result=self.run_prepare(limit=1)
        stale=next(row for row in result['images'] if row['relative_path']=='00000/b.png')
        self.assertEqual(stale['status'],'review')
        self.assertIn('filter_config_outdated',stale['preferences'])
        from src.integrated_prototype.retrieval import StartingFaces
        faces=StartingFaces(self.out,indexdir);faces.index=SearchIndex(indexdir,encoder=encoder)
        with self.assertRaisesRegex(ValueError,'Suchindex ist veraltet'):faces.search('Ein Gesicht')

    def test_two_subsets_new_changed_unchanged_and_versioned_embeddings(self):
        self.image('00000/a.png','red');self.image('00000/b.png','blue')
        before={p:p.read_bytes() for p in self.root.rglob('*.png')}
        first=self.run_prepare();self.assertEqual(first['statistics']['filtered'],2)
        encoder=Encoder();indexdir=self.base/'index'
        i1=build_index(self.out,indexdir,encoder,progress=lambda _:None)
        self.assertEqual(i1['statistics']['encoded'],2)
        self.image('01000/c.png','green')
        second=self.run_prepare()
        self.assertEqual(second['statistics']['filtered'],1);self.assertEqual(second['statistics']['cache_hits'],2)
        i2=build_index(self.out,indexdir,encoder,progress=lambda _:None)
        self.assertEqual(i2['statistics']['encoded'],1);self.assertEqual(i2['statistics']['cache_hits'],2)
        for path,content in before.items():self.assertEqual(path.read_bytes(),content)
        self.image('00000/a.png','yellow');third=self.run_prepare()
        self.assertEqual(third['statistics']['filtered'],1)
        i3=build_index(self.out,indexdir,encoder,progress=lambda _:None)
        self.assertEqual(i3['statistics']['encoded'],1)
        encoder.metadata=dict(encoder.metadata,version=2)
        i4=build_index(self.out,indexdir,encoder,progress=lambda _:None)
        self.assertEqual(i4['statistics']['encoded'],3)
        self.assertNotEqual(i3['model_signature'],i4['model_signature'])
        search=SearchIndex(indexdir,encoder=encoder)
        results=search.search('Eine Beschreibung',top_k=5)
        self.assertEqual(len(results['results']),3)
        self.assertEqual(search.search('x',exclude_hashes=[r['sha256'] for r in i4['images']])['results'],[])
        self.image('00000/a.png','black')
        with self.assertRaisesRegex(ValueError,'seit Import geändert'):build_index(self.out,indexdir,encoder,progress=lambda _:None)

    def test_corruption_duplicates_overrides_and_deleted_files(self):
        self.image('00000/a.png','red');self.image('01000/duplicate.png','red')
        (self.root/'01000/broken.png').write_bytes(b'broken')
        manifest=self.run_prepare()
        self.assertEqual(manifest['statistics']['statuses'],{'accepted':1,'rejected':2})
        row=manifest['images'][0]
        (self.out/'overrides.csv').write_text('id,status,reason\n'+row['id']+',review,manual inspection\n',encoding='utf-8')
        manifest=self.run_prepare();self.assertEqual(manifest['images'][0]['status'],'review')
        (self.root/'00000/a.png').unlink();manifest=self.run_prepare()
        self.assertEqual(len(manifest['images']),2)
        self.assertEqual(manifest['statistics']['cache_hits'],2)

    def test_metadata_change_is_not_refiltered_and_rebuild_is(self):
        self.image('00000/a.png','red');self.run_prepare()
        path=self.root/'00000/a.png';stat=path.stat();os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+100_000_000))
        self.assertEqual(self.run_prepare()['statistics']['metadata_only'],1)
        self.assertEqual(self.calls,1)
        self.run_prepare(rebuild=True);self.assertEqual(self.calls,2)
        with self.assertRaises(ValueError):prepare(self.root,self.root/'output',detector=self.detect)

    def test_interrupted_import_resumes_from_committed_images(self):
        for i,color in enumerate(['red','blue','green','yellow']):self.image(f'00000/{i}.png',color)
        def interrupted(path):
            if self.calls==2:raise RuntimeError('simulated interruption')
            return self.detect(path)
        with self.assertRaisesRegex(RuntimeError,'interruption'):prepare(self.root,self.out,config=self.config,detector=interrupted,progress=lambda _:None)
        resumed=self.run_prepare()
        self.assertEqual(resumed['statistics']['cache_hits'],2);self.assertEqual(resumed['statistics']['filtered'],2)
        with self.assertRaises(ValueError):prepare(self.root,self.out,config={'max_yaw':float('nan')},detector=self.detect)

    def test_remote_search_binds_ids_and_hashes_to_local_originals(self):
        import threading
        from src.data_pipeline.search_service import create_server
        from src.integrated_prototype.retrieval import StartingFaces
        self.image('00000/a.png','red');self.image('01000/b.png','blue');self.run_prepare()
        encoder=Encoder();indexdir=self.base/'index'
        build_index(self.out,indexdir,encoder,progress=lambda _:None)
        index=SearchIndex(indexdir,encoder=encoder)
        token='test-search-connection-token-123456'
        server=create_server(index,token);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            faces=StartingFaces(self.out,indexdir)
            faces.connect(f'http://127.0.0.1:{server.server_port}',token)
            result=faces.search('Eine deutsche Beschreibung')
            self.assertEqual(len(result['results']),2)
            self.assertTrue(faces.choose(result['results'][0]['id'],result['ticket']).is_file())
            with self.assertRaises(ValueError):faces.choose(result['results'][0]['id'],'stale')
            with self.assertRaises(ValueError):StartingFaces(self.out,indexdir).connect(f'http://127.0.0.1:{server.server_port}','wrong-token-long-enough-123')
        finally:server.shutdown();server.server_close();thread.join()
