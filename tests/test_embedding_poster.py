import csv
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from evaluation.scripts.poster_gallery import freeze_gallery,freeze_protocol,sample_gallery
from evaluation.scripts.poster_retrieval import catalog,run_models,read_results,reuse_vectors,_validate_search
from evaluation.scripts.poster_review import prepare_review,read_annotations,calculate_metrics,evaluate
from evaluation.scripts.poster_figures import export_grids,export_blind,hit_chart
from evaluation.scripts.poster_smoke import smoke
from src.data_pipeline.prepare import atomic_json
from src.face_retrieval.dataset import signature


class Encoder:
    metadata={'model_id':'TEST-DOUBLE','revision':'controlled','preprocessing':'RGB identity','scoring':'cosine'}
    def __init__(self):self.images=0;self.texts=[]
    def encode_images(self,images):
        self.images+=len(images)
        return np.asarray([[1.,image.getpixel((0,0))[0]/255.,.2] for image in images])
    def encode_text(self,text):self.texts.append(text);return np.asarray([[1.,.5,.1]])
    def close(self):pass


class PosterTest(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name);self.data=self.root/'data';self.data.mkdir()
        self.source=self.root/'filter';self.source.mkdir();self.output=self.root/'output'
        rows=[]
        for i in range(8):
            path=self.data/'05000'/f'{i}.png';path.parent.mkdir(exist_ok=True)
            Image.new('RGB',(25,25),(i*25,10,20)).save(path)
            rows.append(dict(id=f'image-{i}',relative_path=f'05000/{i}.png',sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,size=[25,25],status='accepted' if i<6 else 'review',filter_version='v1'))
        self.manifest=dict(root=str(self.data),images=rows,filter_version='v1')
        atomic_json(self.source/'manifest.json',self.manifest)
        self.gallery=freeze_gallery(self.source,self.output/'gallery')
        prompts=json.loads(Path('evaluation/datasets/embedding_poster_prompts.json').read_text(encoding='utf-8'))
        self.experiment=self.output/'de';self.protocol=freeze_protocol(self.experiment,prompts)
    def tearDown(self):self.temp.cleanup()
    def run_model(self):
        encoder=Encoder()
        result=run_models(self.output/'gallery',self.experiment,[catalog()['clip']],device='cpu',factory=lambda *a:encoder,progress=lambda *a:None)
        self.assertEqual(result[0]['status'],'complete',result)
        return encoder,read_results(self.experiment,self.gallery)[0]
    def test_freeze_accepted_complete_immutable_and_root_guard(self):
        self.assertEqual(self.gallery['count'],6)
        self.assertEqual(self.gallery['batch_file_count'],8)
        self.manifest['images'][6]['status']='accepted';atomic_json(self.source/'manifest.json',self.manifest)
        self.assertEqual(freeze_gallery(self.source,self.output/'gallery'),self.gallery)
        with self.assertRaises(ValueError):freeze_gallery(self.source,self.output/'gallery',data_root=self.root)
    def test_incomplete_batch_is_not_used(self):
        Image.new('RGB',(5,5)).save(self.data/'05000/unfiltered.png')
        with self.assertRaisesRegex(ValueError,'vollständig'):freeze_gallery(self.source,self.output/'new')
    def test_all_accepted_folders_and_expected_counts_are_enforced_before_freezing(self):
        # Two complete folders, no review/rejected images in the accepted gallery.
        row=deepcopy(self.manifest['images'][0]);row.update(id='second-folder',relative_path='06000/0.png')
        path=self.data/row['relative_path'];path.parent.mkdir();Image.new('RGB',(25,25),(123,234,100)).save(path)
        row.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
        self.manifest['images'].append(row);atomic_json(self.source/'manifest.json',self.manifest)
        target=self.output/'all'
        with self.assertRaisesRegex(ValueError,'statt erwarteter 13163'):
            freeze_gallery(self.source,target,batch='all',expected_count=13163,expected_source_count=70000)
        self.assertFalse((target/'manifest.json').exists())
        with self.assertRaisesRegex(ValueError,'Ausgangsbestand'):
            freeze_gallery(self.source,target,batch='all',expected_count=7,expected_source_count=70000)
        all_gallery=freeze_gallery(self.source,target,batch='all',expected_count=7,expected_source_count=9)
        self.assertEqual(all_gallery['batch'],'all');self.assertEqual(all_gallery['count'],7)
        self.assertEqual(all_gallery['batch_file_count'],9)
        self.assertIn('second-folder',[r['id'] for r in all_gallery['images']])
        with self.assertRaisesRegex(ValueError,'statt erwarteter 8'):
            freeze_gallery(self.source,target,batch='all',expected_count=8)
        with self.assertRaisesRegex(ValueError,'Andere Galerie'):
            freeze_gallery(self.source,self.output/'gallery',batch='all')
    def test_all_mode_refuses_unfiltered_files_in_any_folder(self):
        folder=self.data/'06000';folder.mkdir();Image.new('RGB',(5,5)).save(folder/'not-filtered.png')
        with self.assertRaisesRegex(ValueError,'vollständig'):freeze_gallery(self.source,self.output/'all',batch='all')
    def test_seeded_subset_is_fixed_accepted_only_and_preserves_full_gallery(self):
        parent=self.output/'gallery';original=(parent/'manifest.json').read_bytes()
        sample=sample_gallery(parent,self.output/'sample',size=5,seed=42)
        repeated=sample_gallery(parent,self.output/'repeat',size=5,seed=42)
        self.assertEqual(sample['fingerprint'],repeated['fingerprint']);self.assertEqual(sample['count'],5)
        self.assertTrue(all(r['status']=='accepted' for r in sample['images']))
        self.assertEqual(sample['sampling']['population_count'],6)
        self.assertEqual(original,(parent/'manifest.json').read_bytes())
        self.assertEqual(sample_gallery(parent,self.output/'sample',size=5,seed=42),sample)
        with self.assertRaisesRegex(ValueError,'Andere Stichprobe'):sample_gallery(parent,self.output/'sample',size=5,seed=43)
        with self.assertRaisesRegex(ValueError,'größer'):sample_gallery(parent,self.output/'oversized',size=7)
        full=sample_gallery(parent,self.output/'sample-six',size=6,seed=42)
        self.assertTrue({r['id'] for r in sample['images']}<={r['id'] for r in full['images']})
    def test_subset_uses_matching_vectors_from_an_interrupted_population_index(self):
        self.run_model();encoder=Encoder();identity=signature(encoder.metadata)
        source=self.experiment/'indexes';(source/identity/'index.json').unlink()
        sample=sample_gallery(self.output/'gallery',self.output/'sample',size=5,seed=42)
        target=self.output/'sample-index'
        reuse=reuse_vectors(sample,encoder,[source],target)
        self.assertEqual(reuse['imported_vectors'],5)
        from src.data_pipeline.embeddings import build_index
        index=build_index(self.output/'sample',target,encoder,progress=lambda *a:None)
        self.assertEqual(index['statistics']['encoded'],0)
        other=Encoder();other.metadata=dict(other.metadata,revision='different')
        self.assertEqual(reuse_vectors(sample,other,[source],target)['imported_vectors'],0)
    def test_own_guidelines_are_frozen_and_exported_to_blind_review(self):
        target=self.output/'custom';guidelines='Eigene festgelegte Anker: nur sichtbare Merkmale bewerten.'
        protocol=freeze_protocol(target,self.protocol['prompt_spec'],guidelines=guidelines)
        self.assertEqual(protocol['rating_guidelines'],guidelines)
        with self.assertRaisesRegex(ValueError,'Kriterien'):freeze_protocol(target,self.protocol['prompt_spec'],guidelines='geändert')
        _,results=self.run_model()
        tasks,key=prepare_review(target,self.gallery,protocol,results)
        export_blind(target,self.gallery,tasks,key)
        self.assertIn(guidelines,(target/'blind/ANLEITUNG.txt').read_text(encoding='utf-8'))
    def test_no_model_results_stops_before_creating_empty_review_files(self):
        atomic_json(self.experiment/'last-run-status.json',dict(models=[dict(model='siglip2',status='blocked',error='weights unavailable')]))
        with self.assertRaisesRegex(RuntimeError,'weights unavailable'):
            prepare_review(self.experiment,self.gallery,self.protocol,[])
        self.assertFalse((self.experiment/'blind').exists())
    def test_first_complete_batch_while_other_folder_in_progress(self):
        partial=self.data/'04000';partial.mkdir();Image.new('RGB',(5,5)).save(partial/'new.png')
        row=dict(self.manifest['images'][0],relative_path='04000/old.png')
        self.manifest['images'].append(row);atomic_json(self.source/'manifest.json',self.manifest)
        gallery=freeze_gallery(self.source,self.output/'new')
        self.assertEqual(gallery['batch'],'05000');self.assertEqual(gallery['skipped_batches'][0]['batch'],'04000')
    def test_sqlite_checkpoint_without_published_manifest(self):
        (self.source/'manifest.json').unlink()
        with closing(sqlite3.connect(self.source/'manifest.sqlite')) as db:
            db.execute('CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT)')
            db.execute('INSERT INTO meta VALUES (?,?)',('root',str(self.data)))
            db.execute('CREATE TABLE images (path TEXT PRIMARY KEY,record TEXT)')
            db.executemany('INSERT INTO images VALUES (?,?)',[(r['relative_path'],json.dumps(r)) for r in self.manifest['images']])
            db.commit()
        gallery=freeze_gallery(self.source,self.output/'checkpoint')
        self.assertEqual(gallery['count'],6);self.assertIn('SQLite',gallery['source_kind'])
    def test_protocol_is_fixed_and_languages_are_separate(self):
        changed=deepcopy(self.protocol['prompt_spec']);changed['prompts'][0]['de']='different'
        with self.assertRaises(ValueError):freeze_protocol(self.experiment,changed)
        en=freeze_protocol(self.output/'en',self.protocol['prompt_spec'],language='en')
        self.assertNotEqual(en['queries'][0]['search_text'],self.protocol['queries'][0]['search_text'])
    def test_full_gallery_exact_text_and_resume_without_loading(self):
        encoder,results=self.run_model()
        self.assertEqual(encoder.images,6)
        self.assertEqual(encoder.texts,[q['de'] for q in self.protocol['queries']])
        self.assertEqual(len(results),10)
        self.assertTrue(all(r['gallery_count']==6 and len(r['rows'])==5 for r in results))
        status=run_models(self.output/'gallery',self.experiment,[catalog()['clip']],factory=lambda *a:(_ for _ in ()).throw(AssertionError('must not load')))
        self.assertTrue(status[0]['reused_results'])
        changed=deepcopy(results[0]);changed['gallery_count']=5
        with self.assertRaises(ValueError):_validate_search(changed,self.gallery)
        changed=deepcopy(results[0]);changed['rows'][0]['rank']=2
        with self.assertRaises(ValueError):_validate_search(changed,self.gallery)
    def test_matching_content_cache_reuses_all_vectors(self):
        self.run_model();encoder=Encoder();target=self.output/'other-index'
        reuse=reuse_vectors(self.gallery,encoder,[self.experiment/'indexes'],target)
        self.assertEqual(reuse['imported_vectors'],6)
        from src.data_pipeline.embeddings import build_index
        index=build_index(self.output/'gallery',target,encoder,progress=lambda *a:None)
        self.assertEqual(index['statistics']['encoded'],0);self.assertEqual(encoder.images,0)
        mismatch=Encoder();mismatch.metadata=dict(mismatch.metadata,revision='other')
        self.assertEqual(reuse_vectors(self.gallery,mismatch,[self.experiment/'indexes'],target)['imported_vectors'],0)
    def test_original_npz_cache_requires_exact_ids_content_and_preprocessing(self):
        old=self.output/'legacy/indexes/example';old.mkdir(parents=True)
        records=[{k:r[k] for k in ('id','relative_path','sha256','size','bytes')} for r in self.gallery['images']]
        np.savez(old/'embeddings.npz',ids=np.asarray([r['id'] for r in records]),embeddings=np.ones((6,3),dtype=np.float32))
        meta=dict(configuration=dict(model=Encoder.metadata,dataset_fingerprint=signature(records)),
            embeddings_sha256=hashlib.sha256((old/'embeddings.npz').read_bytes()).hexdigest())
        atomic_json(old/'manifest.json',meta)
        reuse=reuse_vectors(self.gallery,Encoder(),[old.parent],self.output/'import')
        self.assertEqual(reuse['imported_vectors'],6)
        changed=deepcopy(self.gallery);changed['images'][0]['sha256']='changed'
        self.assertEqual(reuse_vectors(changed,Encoder(),[old.parent],self.output/'wrong')['imported_vectors'],0)
    def test_filled_annotations_survive_additional_model_and_keep_positions(self):
        _,results=self.run_model();tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        rows[0].update(rating='teilweise erfüllt',usable='ja',reason='Meine echte Notiz')
        from evaluation.scripts.poster_review import FIELDS
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
        previous=path.read_bytes();prepare_review(self.experiment,self.gallery,self.protocol,results)
        self.assertEqual(previous,path.read_bytes())
        extra=deepcopy(results)
        for result in extra:
            result['model']='farl';result['rows'][0].update(image_id='image-0')
            # Select an ID outside the initial five, independently of score order.
            present={r['image_id'] for r in results[0]['rows']}
            result['rows'][0]['image_id']=next(r['id'] for r in self.gallery['images'] if r['id'] not in present)
        new_tasks,_=prepare_review(self.experiment,self.gallery,self.protocol,results+extra)
        self.assertEqual(len(new_tasks),60)
        labels=read_annotations(self.experiment,new_tasks)
        self.assertEqual(labels[rows[0]['task_id']]['attributes'][rows[0]['attribute_id']],'teilweise erfüllt')
        self.assertTrue(all(next(t for t in new_tasks if t['task_id']==old['task_id'])['display_order']==old['display_order'] for old in tasks))
    def test_mixed_language_saved_result_is_rejected(self):
        self.run_model();path=self.experiment/'models/clip/results.json'
        state=json.loads(path.read_text(encoding='utf-8'));state['queries'][0]['search_text']='English replacement'
        atomic_json(path,state)
        with self.assertRaisesRegex(ValueError,'Suchtext'):read_results(self.experiment,self.gallery)
    def test_blind_union_preserves_csv_and_no_metrics_without_annotations(self):
        _,results=self.run_model();duplicate=deepcopy(results)
        for r in duplicate:r['model']='farl'
        tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results+duplicate)
        self.assertEqual(len(tasks),50)
        self.assertTrue(all('model' not in task and 'rank' not in task and 'image_id' not in task for task in tasks))
        self.assertTrue(all(len(item['references'])==2 for item in key.values()))
        path=self.experiment/'blind/annotations.csv'
        original=path.read_bytes();prepare_review(self.experiment,self.gallery,self.protocol,results+duplicate)
        self.assertEqual(path.read_bytes(),original)
        metrics=evaluate(self.experiment,self.gallery,self.protocol,results+duplicate,['clip','farl'])
        self.assertEqual(metrics['common_prompts'],[])
        self.assertTrue(all(r['hit_at_5'] is None for r in metrics['models']))
        with (self.experiment/'poster-table.csv').open(encoding='utf-8-sig',newline='') as stream:
            table=list(csv.reader(stream))
        self.assertEqual(len(table[0]),4);self.assertEqual(table[1][1:3],['',''])
        self.assertIsNone(hit_chart(self.experiment,metrics))
        self.assertFalse((self.experiment/'poster-hit-at-5.png').exists())
        export_blind(self.experiment,self.gallery,tasks,key)
        self.assertTrue((self.experiment/'blind/P01-kontakt-01.pdf').is_file())
    def test_hand_checkable_real_image_smoke(self):
        report=smoke(self.gallery,self.experiment/'technical-smoke')
        self.assertTrue(report['passed']);self.assertEqual(len(report['checked_real_images']),6)
        self.assertEqual(report['measured']['models'][0]['hit_at_5'],.5)
        self.assertEqual(report['measured']['models'][1]['hit_at_5'],1.)
        self.assertEqual(report['measured']['models'][0]['precision_at_5'],.2)
    def test_missing_attributes_and_unassessable_are_distinct(self):
        _,results=self.run_model();tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        labels={task['task_id']:dict(usable=True,attributes={a['id']:'nicht beurteilbar' for a in task['attributes']}) for task in tasks}
        measured=calculate_metrics(results,self.protocol['queries'],key,labels,['clip'])
        self.assertEqual(len(measured['common_prompts']),10)
        self.assertTrue(all(r['mean'] is None and r['not_assessable']==5 for r in measured['attributes']))
        labels[tasks[0]['task_id']]['attributes']={}
        measured=calculate_metrics(results,self.protocol['queries'],key,labels,['clip'])
        self.assertNotIn('P01',measured['common_prompts'])
        measured=calculate_metrics(results,self.protocol['queries'],key,labels,['clip','MISSING'])
        self.assertEqual(measured['common_prompts'],[])
    def test_numeric_ratings_preserve_csv_and_match_text_metrics(self):
        _,results=self.run_model();tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        aliases={'2':'erfüllt','1':'teilweise erfüllt','0':'nicht erfüllt','NB':'nicht beurteilbar'}
        def write_rows():
            with path.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        for i,row in enumerate(rows):row.update(rating=list(aliases)[i%4],usable='ja')
        write_rows();original=path.read_bytes()
        numeric=read_annotations(self.experiment,tasks)
        self.assertEqual(original,path.read_bytes())
        for row in rows:
            self.assertEqual(numeric[row['task_id']]['attributes'][row['attribute_id']],aliases[row['rating']])
            row['rating']=aliases[row['rating']]
        measured=calculate_metrics(results,self.protocol['queries'],key,numeric,['clip'])
        write_rows();text=read_annotations(self.experiment,tasks)
        self.assertEqual(numeric,text)
        self.assertEqual(measured,calculate_metrics(results,self.protocol['queries'],key,text,['clip']))
        self.assertEqual(len(measured['common_prompts']),10)
        self.assertTrue(any(r['not_assessable'] for r in measured['attributes']))
    def test_numeric_zero_nb_and_missing_remain_distinct(self):
        _,results=self.run_model();tasks,_=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        for row,value in zip(rows,['0',' nb ','']):row['rating']=value
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        labels=read_annotations(self.experiment,tasks)
        self.assertEqual(labels[rows[0]['task_id']]['attributes'][rows[0]['attribute_id']],'nicht erfüllt')
        self.assertEqual(labels[rows[1]['task_id']]['attributes'][rows[1]['attribute_id']],'nicht beurteilbar')
        self.assertNotIn(rows[2]['attribute_id'],labels[rows[2]['task_id']]['attributes'])
    def test_invalid_annotation_is_rejected(self):
        _,results=self.run_model();tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        text=path.read_text(encoding='utf-8-sig').replace('Frontales Porträt,,','Frontales Porträt,invalid,',1)
        path.write_text(text,encoding='utf-8-sig')
        with self.assertRaisesRegex(ValueError,'Ungültige Bewertung'):read_annotations(self.experiment,tasks)
    def test_grid_pdf_png_and_real_annotations_chart(self):
        _,results=self.run_model();tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        # Test fixture ratings only, never persisted to real experiment paths.
        labels={task['task_id']:dict(usable=True,attributes={a['id']:'erfüllt' for a in task['attributes']}) for task in tasks}
        metrics=calculate_metrics(results,self.protocol['queries'],key,labels,['clip']);metrics['gallery_count']=6
        path=hit_chart(self.experiment,metrics)
        self.assertTrue(path.with_suffix('.pdf').is_file())
        cleared=dict(metrics,common_prompts=[])
        self.assertIsNone(hit_chart(self.experiment,cleared))
        self.assertFalse(path.with_suffix('.pdf').exists())
        self.assertTrue(list((self.experiment/'chart-history').glob('*/poster-hit-at-5.pdf')))
        export_grids(self.experiment,self.gallery,self.protocol,results,['clip','farl'])
        self.assertTrue((self.experiment/'grids/poster-P03-P04.png').is_file())
        self.assertTrue((self.experiment/'grids/clip-P10-top5.pdf').is_file())


if __name__=='__main__':unittest.main()
