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
from evaluation.scripts.poster_resume import evaluate_saved,import_annotations,make_results_archive,resolve_models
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
        self.assertEqual(len(table[0]),14);self.assertEqual(table[1][1:3],['',''])
        self.assertEqual(table[0][6:8],['Hit@5 möglich','Precision@5 möglich'])
        self.assertEqual(table[1][10:14],['','','',''])
        self.assertIn('bewertungsstatus.csv',table[1][table[0].index('Status')])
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
        self.assertIn('P01',measured['common_prompts'])
        self.assertNotIn('P01',measured['fully_rated_common_prompts'])
        self.assertTrue(any(r['missing'] for r in measured['attributes']))
        measured=calculate_metrics(results,self.protocol['queries'],key,labels,['clip','MISSING'])
        self.assertEqual(measured['common_prompts'],[])

    def test_resume_evaluates_one_complete_prompt_without_models_originals_or_filter(self):
        from zipfile import ZipFile
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        tasks,_=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        first_attributes={task['task_id']:task['attributes'][0]['id'] for task in tasks}
        for row in rows:
            if row['prompt_id']=='P01':
                row['rating']='NB' if row['attribute_id']=='visual_man' else '2'
                if row['attribute_id']==first_attributes[row['task_id']]:row['usable']='ja'
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        original=path.read_bytes();protocol=(self.experiment/'protocol.json').read_bytes()
        self.data.rename(self.root/'offline-images');self.source.rename(self.root/'offline-filter')
        with patch('evaluation.scripts.poster_retrieval.load_model',side_effect=AssertionError('Model loaded')):
            evaluation=evaluate_saved(self.output)
        self.assertEqual(evaluation['models'],['clip'])
        self.assertEqual(evaluation['metrics']['common_prompts'],['P01'])
        self.assertEqual(evaluation['metrics']['models'][0]['hit_at_5'],1.)
        self.assertEqual(evaluation['metrics']['models'][0]['precision_at_5'],1.)
        self.assertEqual(evaluation['metrics']['annotation_source']['usable_images'],5)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual((self.experiment/'protocol.json').read_bytes(),protocol)
        with (self.experiment/'offene-bewertungen.csv').open(encoding='utf-8-sig',newline='') as stream:
            missing=list(csv.DictReader(stream))
        self.assertTrue(missing);self.assertTrue(all(r['prompt_id']!='P01' and r['display_order'] for r in missing))
        archive=make_results_archive(evaluation,self.root/'results.zip')
        with ZipFile(archive) as zipped:
            self.assertEqual(zipped.read('blind/annotations.csv'),original)
            self.assertEqual(json.loads(zipped.read('metrics.json'))['common_prompts'],['P01'])
            self.assertIn('poster-hit-at-5.png',zipped.namelist())
            self.assertIn('bewertungsstatus.csv',zipped.namelist())
            self.assertIn('gallery/manifest.json',zipped.namelist())
        rows[0]['rating']='1'
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        with self.assertRaisesRegex(ValueError,'Bewertungen seit'):make_results_archive(evaluation,self.root/'stale.zip')
        self.assertFalse((self.root/'stale.zip').exists())

    def test_both_notebooks_ship_cpu_resume_and_skip_generation_in_evaluation_mode(self):
        import ast
        import base64
        from io import BytesIO
        import subprocess
        import sys
        from zipfile import ZipFile
        from evaluation.scripts.poster_notebook import build_notebook
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        bundle=None
        for legacy in (False,True):
            notebook=build_notebook(legacy)
            code=[''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code']
            for index,cell in enumerate(code):compile(cell,f'retrieval-{legacy}:{index}','exec')
            settings={};exec(code[0],settings)
            self.assertEqual(settings['MODE'],'evaluate');self.assertEqual(settings['EVALUATION_MODELS'],'saved')
            self.assertFalse(settings['RUN_MODELS']);self.assertFalse(settings['RUN_SMOKE_TEST'])
            with patch('builtins.print'),patch('evaluation.scripts.poster_retrieval.run_models') as model_run,patch('evaluation.scripts.poster_gallery.freeze_gallery') as scan:
                for cell in code:
                    if cell.startswith("if MODE == 'generate':") and 'Auswertungsmodus' in cell:exec(cell,settings)
                model_run.assert_not_called();scan.assert_not_called()
            encoded=next(cell for cell in code if 'SOURCE=base64.b64decode' in cell)
            assignment=next(node for node in ast.parse(encoded).body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCE' for t in node.targets))
            payload=base64.b64decode(ast.literal_eval(assignment.value.args[0]))
            if bundle is not None:self.assertEqual(payload,bundle)
            bundle=payload
        extracted=self.root/'extracted';extracted.mkdir()
        with ZipFile(BytesIO(bundle)) as archive:archive.extractall(extracted)
        self.data.rename(self.root/'offline-images');self.source.rename(self.root/'offline-filter')
        script=("import sys\nfrom evaluation.scripts.poster_resume import evaluate_saved,make_results_archive\n"
                f"result=evaluate_saved({str(self.output)!r})\n"
                "assert result['metrics']['common_prompts']==[]\n"
                "assert result['metrics']['annotation_source']['rated_attributes']==0\n"
                "assert 'torch' not in sys.modules and 'transformers' not in sys.modules\n"
                f"make_results_archive(result,{str(self.root/'extracted-results.zip')!r})\n")
        process=subprocess.run([sys.executable,'-c',script],cwd=extracted,capture_output=True,text=True,timeout=60)
        self.assertEqual(process.returncode,0,process.stdout+process.stderr)
        with ZipFile(self.root/'extracted-results.zip') as archive:
            self.assertIn('poster-table.csv',archive.namelist());self.assertIn('bewertungsstatus.csv',archive.namelist())

    def test_resume_reports_blank_csv_and_missing_explicit_model_without_shrinking_comparison(self):
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        evaluation=evaluate_saved(self.output,comparison_models=['clip','siglip2'])
        self.assertEqual(evaluation['models'],['clip','siglip2'])
        self.assertEqual(evaluation['metrics']['common_prompts'],[])
        text=(self.experiment/'auswertung.txt').read_text(encoding='utf-8')
        self.assertIn('Google Tabellen',text);self.assertIn('Keine gespeicherten Suchtreffer für: siglip2',text)
        absent=[r for r in evaluation['metrics']['progress'] if r['model']=='siglip2']
        self.assertTrue(all(r['status']=='Suchtreffer fehlen' for r in absent))
        self.assertEqual(resolve_models('saved',{'clip':{},'partial':{'queries':[]}}),['clip','partial'])

    def test_resume_recovers_missing_manifest_from_gallery_csv_without_reading_images(self):
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        (self.output/'gallery/manifest.json').rename(self.root/'old-manifest.json')
        self.data.rename(self.root/'offline-images')
        evaluation=evaluate_saved(self.output)
        recovered=evaluation['gallery']
        self.assertEqual(recovered['fingerprint'],self.gallery['fingerprint'])
        self.assertTrue(recovered['verification']['full_snapshot'])
        self.assertEqual(recovered['verification']['method'],'gallery_csv')
        self.assertFalse((self.output/'gallery/manifest.json').exists())
        self.assertTrue((evaluation['gallery_dir']/'manifest.json').is_file())
        repeated=evaluate_saved(self.output)
        self.assertEqual(repeated['gallery']['fingerprint'],self.gallery['fingerprint'])

    def test_resume_recovers_exact_seeded_sample_from_population_without_originals(self):
        sample=self.root/'sample';gallery=sample_gallery(self.output/'gallery',sample/'gallery',size=5,seed=42)
        experiment=sample/'de';protocol=freeze_protocol(experiment,self.protocol['prompt_spec'])
        run_models(sample/'gallery',experiment,[catalog()['clip']],device='cpu',factory=lambda *a:Encoder(),progress=lambda *a:None)
        results,_=read_results(experiment,gallery);prepare_review(experiment,gallery,protocol,results)
        (sample/'gallery').rename(self.root/'offline-sample')
        self.data.rename(self.root/'offline-images')
        with patch('evaluation.scripts.poster_retrieval.load_model',side_effect=AssertionError('Model loaded')):
            evaluation=evaluate_saved(sample,full_gallery_dir=self.output/'gallery')
        self.assertEqual(evaluation['gallery']['fingerprint'],gallery['fingerprint'])
        self.assertEqual(evaluation['gallery']['verification']['method'],'seeded_population_recovery')
        self.assertEqual(evaluation['gallery']['sampling']['population_count'],6)
        self.assertEqual(evaluation['gallery']['sampling']['seed'],42)
        self.assertEqual(json.loads((self.output/'gallery/manifest.json').read_text(encoding='utf-8'))['count'],6)

    def test_resume_without_any_gallery_snapshot_uses_rankings_and_marks_missing_proof(self):
        from zipfile import ZipFile
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        tasks,_=prepare_review(self.experiment,self.gallery,self.protocol,results)
        path=self.experiment/'blind/annotations.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        first={task['task_id']:task['attributes'][0]['id'] for task in tasks}
        for row in rows:
            if row['prompt_id']=='P01':
                row['rating']='2'
                if row['attribute_id']==first[row['task_id']]:row['usable']='ja'
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        original=path.read_bytes()
        (self.output/'gallery').rename(self.root/'offline-gallery')
        self.data.rename(self.root/'offline-images');self.source.rename(self.root/'offline-filter')
        unrelated=self.root/'unrelated-index';unrelated.mkdir()
        atomic_json(unrelated/'manifest.json',dict(configuration={'index':'different-format'}))
        evaluation=evaluate_saved(self.output,full_gallery_dir=unrelated)
        self.assertIsNone(evaluation['gallery_dir']);self.assertNotIn('images',evaluation['gallery'])
        self.assertFalse(evaluation['metrics']['gallery_verification']['full_snapshot'])
        self.assertEqual(evaluation['metrics']['common_prompts'],['P01'])
        self.assertEqual(evaluation['metrics']['models'][0]['hit_at_5'],1.)
        self.assertEqual(path.read_bytes(),original)
        self.assertIn('Vollständiger Galerie-Snapshot fehlt',(self.experiment/'auswertung.txt').read_text(encoding='utf-8'))
        archive=make_results_archive(evaluation,self.root/'without-gallery.zip')
        with ZipFile(archive) as zipped:
            self.assertNotIn('gallery/manifest.json',zipped.namelist())
            self.assertFalse(json.loads(zipped.read('gallery-status.json'))['full_snapshot'])
            self.assertEqual(zipped.read('blind/annotations.csv'),original)
        # A conflicting saved checksum must still fail even without the snapshot.
        state_path=self.experiment/'models/clip/results.json'
        state=json.loads(state_path.read_text(encoding='utf-8'))
        state['queries'][1]['rows'][0]['sha256']='0'*64
        atomic_json(state_path,state)
        with self.assertRaisesRegex(ValueError,'Widersprüchliche Bildpfade'):evaluate_saved(self.output)

    def test_resume_accepts_language_blind_and_portable_export_paths(self):
        from zipfile import ZipFile
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        evaluation=evaluate_saved(self.experiment/'blind')
        self.assertEqual(evaluation['experiment'],self.experiment)
        self.assertEqual(evaluate_saved(self.experiment)['experiment'],self.experiment)
        archive=make_results_archive(evaluation,self.root/'portable.zip')
        exported=self.root/'exported'
        with ZipFile(archive) as zipped:zipped.extractall(exported)
        self.data.rename(self.root/'offline-images')
        reopened=evaluate_saved(exported)
        self.assertEqual(reopened['experiment'],exported)
        self.assertTrue(reopened['gallery']['verification']['full_snapshot'])

    def test_resume_does_not_replace_mismatched_gallery_or_review_mapping(self):
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        original=self.experiment/'models/clip/results.json';state=json.loads(original.read_text(encoding='utf-8'))
        state['gallery_fingerprint']='0'*64;atomic_json(original,state)
        with self.assertRaisesRegex(ValueError,'Galerie passt nicht'):evaluate_saved(self.output)
        state['gallery_fingerprint']=self.gallery['fingerprint'];atomic_json(original,state)
        (self.output/'gallery').rename(self.root/'offline-gallery')
        key_path=self.experiment/'private/blind-key.json';key=json.loads(key_path.read_text(encoding='utf-8'))
        first=next(iter(key));key[first]['image_id']='different-image';atomic_json(key_path,key)
        with self.assertRaisesRegex(ValueError,'Bildzuordnung passen nicht'):evaluate_saved(self.output)

    def test_imported_sheet_is_validated_backed_up_and_never_replaces_csv_on_failure(self):
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        target=self.experiment/'blind/annotations.csv';original=target.read_bytes()
        with target.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        rows[0].update(rating='1',usable='nein')
        exported=self.root/'google-sheet.csv'
        def write_export(values):
            with exported.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(values)
        write_export(rows)
        evaluation=evaluate_saved(self.output,annotations_file=exported)
        self.assertEqual(evaluation['metrics']['annotation_source']['rated_attributes'],1)
        self.assertEqual(target.read_bytes(),exported.read_bytes())
        backups=list((self.experiment/'annotations-history').glob('*.csv'))
        self.assertEqual(len(backups),1);self.assertEqual(backups[0].read_bytes(),original)
        import_annotations(self.experiment,exported)
        self.assertEqual(len(list((self.experiment/'annotations-history').glob('*.csv'))),1)
        current=target.read_bytes();write_export(rows[:1])
        with self.assertRaisesRegex(ValueError,'nicht alle Bewertungszeilen'):import_annotations(self.experiment,exported)
        self.assertEqual(target.read_bytes(),current)
        exported.write_text('rating;usable\n2;ja\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'CSV-Spalten fehlen'):import_annotations(self.experiment,exported)
        self.assertEqual(target.read_bytes(),current)

    def test_tab_export_upload_evaluation_review_repeat_and_archives_preserve_file(self):
        from zipfile import ZipFile
        from evaluation.scripts.poster_archive import make_review_archive
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        tasks,key=prepare_review(self.experiment,self.gallery,self.protocol,results)
        target=self.experiment/'blind/annotations.csv'
        with target.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        first={task['task_id']:task['attributes'][0]['id'] for task in tasks}
        for row in rows:
            if row['prompt_id']=='P01':
                row['rating']='1' if row['attribute_id']==first[row['task_id']] else 'NB'
                if row['attribute_id']==first[row['task_id']]:row['usable']='ja'
        exported=self.root/'ratings.tsv'
        with exported.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0],delimiter='\t');writer.writeheader();writer.writerows(rows)
        original=exported.read_bytes()
        evaluation=evaluate_saved(self.output,annotations_file=exported)
        self.assertEqual(evaluation['metrics']['common_prompts'],['P01'])
        self.assertEqual(evaluation['metrics']['annotation_source']['format']['delimiter'],'tab')
        self.assertEqual(target.read_bytes(),original)
        self.assertIn('Trennzeichen Tabulator',(self.experiment/'auswertung.txt').read_text(encoding='utf-8'))
        prepare_review(self.experiment,self.gallery,self.protocol,results)
        self.assertEqual(target.read_bytes(),original)
        export_blind(self.experiment,self.gallery,tasks,key)
        for archive in (make_results_archive(evaluation,self.root/'result.zip'),
                        make_review_archive(self.experiment/'blind',self.root/'review.zip')):
            with ZipFile(archive) as zipped:
                name='blind/annotations.csv' if 'blind/annotations.csv' in zipped.namelist() else 'annotations.csv'
                self.assertEqual(zipped.read(name),original)

    def test_uncertain_upload_keeps_prompt_and_exports_confirmed_and_possible_values(self):
        from zipfile import ZipFile
        self.run_model();results,_=read_results(self.experiment,self.gallery)
        tasks,_=prepare_review(self.experiment,self.gallery,self.protocol,results)
        target=self.experiment/'blind/annotations.csv'
        with target.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        for row in rows:row.update(rating='2',usable='ja')
        tentative=next(row for row in rows if row['prompt_id']=='P01' and row['attribute_id']=='visual_man')
        tentative['usable']='ja/unsicher'
        source=self.root/'uncertain.tsv'
        def write(path):
            with path.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0],delimiter='\t');writer.writeheader();writer.writerows(rows)
        write(source);original=source.read_bytes()
        evaluation=evaluate_saved(self.output,annotations_file=source)
        metrics=evaluation['metrics']
        self.assertEqual(metrics['common_prompts'],[f'P{i:02}' for i in range(1,11)])
        self.assertEqual(metrics['fully_rated_common_prompts'],[f'P{i:02}' for i in range(2,11)])
        self.assertEqual(metrics['models'][0]['prompts'],10)
        self.assertEqual(metrics['models'][0]['hit_at_5'],1.)
        self.assertEqual(metrics['models'][0]['hit_at_5_upper'],1.)
        self.assertEqual(metrics['models'][0]['precision_at_5'],49/50)
        self.assertEqual(metrics['models'][0]['precision_at_5_upper'],1.)
        self.assertEqual(metrics['models'][0]['uncertain_usable_top5'],1)
        self.assertEqual(metrics['annotation_source']['uncertain_usable_images'],1)
        self.assertEqual(metrics['annotation_source']['usable_images'],49)
        self.assertEqual(metrics['uncertain_reviews'][0]['original_value'],'ja/unsicher')
        pending=metrics['missing_reviews']
        self.assertEqual(len(pending),1);self.assertEqual(pending[0]['uncertain_usable'],'ja/unsicher')
        self.assertEqual(pending[0]['display_order'],next(t['display_order'] for t in tasks if t['task_id']==tentative['task_id']))
        self.assertEqual(target.read_bytes(),original)
        archive=make_results_archive(evaluation,self.root/'uncertain-results.zip')
        with ZipFile(archive) as zipped:
            self.assertEqual(zipped.read('blind/annotations.csv'),original)
            self.assertIn('ja/unsicher',zipped.read('unsichere-bewertungen.csv').decode('utf-8-sig'))
            self.assertIn('prompt-summary.csv',zipped.namelist())
            thresholds=list(csv.DictReader(zipped.read('success-thresholds.csv').decode('utf-8-sig').splitlines()))
            self.assertEqual(len(thresholds),3)
            self.assertTrue(all(int(r['confirmed_successful_prompts'])==10 for r in thresholds))
            self.assertIn('success-thresholds.pdf',zipped.namelist())
            table=list(csv.DictReader(zipped.read('poster-table.csv').decode('utf-8-sig').splitlines()))
            self.assertEqual(float(table[0]['Precision@5']),49/50)
            self.assertEqual(float(table[0]['Precision@5 möglich']),1.)
        tentative['usable']='ja';write(target)
        resolved=evaluate_saved(self.output)
        self.assertEqual(len(resolved['metrics']['common_prompts']),10)
        self.assertEqual(resolved['metrics']['uncertain_reviews'],[])
        with (self.experiment/'unsichere-bewertungen.csv').open(encoding='utf-8-sig',newline='') as stream:
            self.assertEqual(list(csv.DictReader(stream)),[])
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
        self.assertTrue((self.experiment/'success-thresholds.pdf').is_file())
        cleared=dict(metrics,common_prompts=[])
        self.assertIsNone(hit_chart(self.experiment,cleared))
        self.assertFalse(path.with_suffix('.pdf').exists())
        self.assertFalse((self.experiment/'success-thresholds.pdf').exists())
        self.assertTrue(list((self.experiment/'chart-history').glob('*/poster-hit-at-5.pdf')))
        export_grids(self.experiment,self.gallery,self.protocol,results,['clip','farl'])
        self.assertTrue((self.experiment/'grids/poster-P03-P04.png').is_file())
        self.assertTrue((self.experiment/'grids/clip-P10-top5.pdf').is_file())


if __name__=='__main__':unittest.main()
