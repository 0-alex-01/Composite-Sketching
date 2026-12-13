"""Parallel equivalence, bounded in-flight work, cache continuity and durability."""
import json
from contextlib import closing
from io import StringIO
import sqlite3
import threading
import time
import unittest
from unittest.mock import patch

from src.data_pipeline.prepare import prepare
from src.data_pipeline.execution import worker_settings
from src.data_pipeline.quality import DEFAULTS
from tests import test_data_pipeline as fixtures


class ParallelFilterTests(unittest.TestCase):
    setUp=fixtures.PipelineTests.setUp
    detect=fixtures.PipelineTests.detect
    image=fixtures.PipelineTests.image
    run_prepare=fixtures.PipelineTests.run_prepare

    def test_parallel_statuses_and_fingerprint_match_serial_with_batched_commits(self):
        for i in range(12):self.image(f'00000/{i:02}.png',(i*18,50,100))
        serial=self.run_prepare(workers=1,checkpoint_every=4)
        active=peak=0;lock=threading.Lock()
        def detect(path):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            try:
                time.sleep(.015)
                return self.detect(path)
            finally:
                with lock:active-=1
        with patch('src.data_pipeline.execution.worker_settings',wraps=worker_settings):
            with patch('src.integrated_prototype.resources.available_ram',return_value=8*1024**3),patch('os.cpu_count',return_value=4):
                parallel=prepare(self.root,self.base/'parallel',config=self.config,detector=detect,
                    workers=2,batch_size=4,checkpoint_every=4,progress=lambda _:None)
        self.assertGreater(peak,1);self.assertLessEqual(peak,2)
        self.assertEqual(serial['images'],parallel['images'])
        self.assertEqual(serial['fingerprint'],parallel['fingerprint'])
        self.assertEqual(parallel['statistics']['database_commits'],3)
        self.assertTrue(all('landmarks' not in row for row in parallel['images']))
        with closing(sqlite3.connect(self.base/'parallel/manifest.sqlite')) as db:
            self.assertTrue(all('landmarks' not in json.loads(row[0]) for row in db.execute('SELECT record FROM images')))

    def test_changing_runtime_knobs_reuses_all_previous_decisions_and_skips_models(self):
        for i in range(4):self.image(f'00000/{i}.png',(i*60,40,90))
        first=self.run_prepare(workers=1,checkpoint_every=1)
        old_calls=self.calls
        with patch('src.data_pipeline.prepare.WorkerFleet',side_effect=AssertionError('models must stay unloaded')):
            second=self.run_prepare(workers='auto',batch_size=50,checkpoint_every=500,progress_every=1)
        self.assertEqual(second['statistics']['cache_hits'],4)
        self.assertEqual(second['statistics']['filtered'],0)
        self.assertEqual(first['filter_version'],second['filter_version'])
        self.assertEqual(first['fingerprint'],second['fingerprint'])
        self.assertEqual(self.calls,old_calls)

    def test_partial_checkpoint_is_committed_on_graceful_failure(self):
        for i in range(5):self.image(f'00000/{i}.png',(i*40,30,70))
        def fail(path):
            if path.name=='2.png':raise RuntimeError('controlled model failure')
            return self.detect(path)
        with self.assertRaisesRegex(RuntimeError,'model failure'):
            prepare(self.root,self.out,config=self.config,detector=fail,workers=1,
                    batch_size=3,checkpoint_every=100,progress=lambda _:None)
        resumed=self.run_prepare()
        self.assertEqual(resumed['statistics']['cache_hits'],2)
        self.assertEqual(resumed['statistics']['filtered'],3)

    def test_pending_window_never_exceeds_batch_size(self):
        for i in range(9):self.image(f'00000/{i}.png',(i*25,30,70))
        active=peak=0;lock=threading.Lock()
        def detect(path):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            try:
                time.sleep(.025)
                return self.detect(path)
            finally:
                with lock:active-=1
        with patch('src.integrated_prototype.resources.available_ram',return_value=8*1024**3),patch('os.cpu_count',return_value=4):
            prepare(self.root,self.out,config=self.config,detector=detect,workers=4,batch_size=3,progress=lambda _:None)
        self.assertGreater(peak,1);self.assertLessEqual(peak,3)

    def test_hardware_limits_workers_and_large_optional_parser_is_serial(self):
        with patch('src.integrated_prototype.resources.available_ram',return_value=3*1024**3):
            settings=worker_settings(16)
            self.assertLessEqual(settings['workers'],2)
            self.assertEqual(worker_settings('auto',semantic=True)['workers'],1)
        for value in (0,-1,50,True,'bad'):
            with self.assertRaises(ValueError):worker_settings(value)

    def test_review_summary_does_not_change_filter_thresholds(self):
        self.image('00000/a.png','red')
        self.config['min_sharpness']=100
        result=self.run_prepare()
        self.assertEqual(result['statistics']['statuses'],{'review':1})
        self.assertEqual(result['statistics']['review_reasons']['low_sharpness'],1)
        self.assertEqual(result['filter_config']['min_sharpness'],100)
        self.assertGreater(result['statistics']['filtered_per_second'],0)

    def test_worker_protocol_reads_images_and_reuses_detector_without_library_stdout_noise(self):
        from src.data_pipeline import worker
        self.image('00000/a.png','red');self.image('00000/b.png','blue')
        (self.root/'00000/c.png').write_bytes(b'broken image')
        request=lambda path:json.dumps(dict(operation='filter',path=str(path),hand_model=None,
            config=dict(DEFAULTS,**self.config),version='test',previous=None))
        incoming=StringIO('\n'.join(request(path) for path in sorted(self.root.rglob('*.png')))+'\n')
        protocol=StringIO();logs=StringIO();fixture=self
        loaded=closed=0
        class Detector:
            def __init__(self):
                nonlocal loaded
                loaded+=1;print('library initialization diagnostics')
            def detect(self,image):return fixture.detect(None)
            def close(self):
                nonlocal closed
                closed+=1
        with patch.object(worker,'FaceLandmarkDetector',Detector),patch('sys.stdin',incoming),patch('sys.stdout',protocol),patch('sys.stderr',logs):
            worker.main()
        replies=[json.loads(line) for line in protocol.getvalue().splitlines()]
        self.assertEqual(len(replies),3)
        self.assertEqual([reply['record']['status'] for reply in replies],['accepted','accepted','rejected'])
        self.assertEqual(loaded,1);self.assertEqual(closed,1)
        self.assertIn('library initialization diagnostics',logs.getvalue())
        self.assertTrue(all('landmarks' not in reply['record'] for reply in replies))


if __name__=='__main__':unittest.main()
