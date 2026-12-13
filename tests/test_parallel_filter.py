"""Parallel equivalence, bounded in-flight work, cache continuity and durability."""
import json
from contextlib import closing
from io import StringIO
import sqlite3
import threading
import time
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from pathlib import Path
import queue
import subprocess
import sys

from src.data_pipeline.prepare import prepare
from src.data_pipeline.execution import worker_settings,WorkerFleet,LandmarkWorker,WorkerTransportError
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
        with patch('src.data_pipeline.prepare.WORKER_RUNTIME_VERSION','older-worker-runtime'):
            first=self.run_prepare(workers=1,checkpoint_every=1)
        old_calls=self.calls
        with patch('src.data_pipeline.prepare.WorkerFleet',side_effect=AssertionError('models must stay unloaded')):
            second=self.run_prepare(workers='auto',batch_size=50,checkpoint_every=500,progress_every=1)
        self.assertEqual(second['statistics']['cache_hits'],4)
        self.assertEqual(second['statistics']['filtered'],0)
        self.assertEqual(first['filter_version'],second['filter_version'])
        self.assertEqual(first['fingerprint'],second['fingerprint'])
        self.assertEqual(self.calls,old_calls)
        self.assertNotEqual(first['statistics']['runtime']['worker_runtime'],second['statistics']['runtime']['worker_runtime'])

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
        failures=list((self.out/'runs').glob('failure-*.json'))
        self.assertEqual(len(failures),1)
        self.assertIn('controlled model failure',json.loads(failures[0].read_text())['error'])

    def test_timed_out_worker_is_replaced_once_and_same_image_is_retried(self):
        first=Mock();first.filter.side_effect=WorkerTransportError('controlled timeout')
        second=Mock();second.filter.return_value={'record':{'status':'accepted'},'kind':'filtered'}
        path=Path('same-image.png');previous={'previous':'unchanged'}
        with patch('src.data_pipeline.execution.LandmarkWorker',side_effect=[first,second]) as factory,patch('sys.stderr',StringIO()) as log:
            fleet=WorkerFleet(1,dict(DEFAULTS),'version',None)
            try:
                result=fleet.submit(path,previous).result(timeout=3)
                self.assertEqual(result['record']['status'],'accepted')
                self.assertEqual(factory.call_count,2)
                first.close.assert_called_once_with(force=True)
                self.assertEqual(first.filter.call_args,second.filter.call_args)
                self.assertIn('einmal neu gestartet',log.getvalue())
                # The healthy replacement is reused for the next image.
                fleet.submit(Path('next.png'),None).result(timeout=3)
                self.assertEqual(factory.call_count,2)
            finally:fleet.close()
        first.close.assert_called_once_with(force=True)
        second.close.assert_called_once_with()

    def test_second_timeout_stops_without_a_rejection_or_infinite_retries(self):
        first=Mock();second=Mock()
        for worker in (first,second):worker.filter.side_effect=WorkerTransportError('controlled timeout')
        with patch('src.data_pipeline.execution.LandmarkWorker',side_effect=[first,second]) as factory,patch('sys.stderr',StringIO()):
            fleet=WorkerFleet(1,dict(DEFAULTS),'version',None)
            try:
                with self.assertRaisesRegex(WorkerTransportError,'auch nach einmaligem Neustart'):
                    fleet.submit(Path('stuck.png'),None).result(timeout=3)
                self.assertEqual(factory.call_count,2)
            finally:fleet.close()
        for worker in (first,second):worker.close.assert_called_once_with(force=True)

    def test_persistent_worker_timeout_keeps_checkpoint_and_resume_skips_completed_images(self):
        for i in range(5):self.image(f'00000/{i}.png',(i*40,30,70))
        fixture=self
        class Worker:
            def __init__(self,*args):pass
            def filter(self,path,config,version,previous,semantic):
                if path.name=='2.png':raise WorkerTransportError('controlled stalled process')
                from src.data_pipeline.processing import inspect_file
                return inspect_file(path,config,version,previous,lambda image,p:fixture.detect(p))
            def close(self,**kwargs):pass
        with patch('src.data_pipeline.execution.LandmarkWorker',Worker),patch('sys.stderr',StringIO()):
            with self.assertRaises(WorkerTransportError):
                prepare(self.root,self.out,config=self.config,workers=1,batch_size=1,checkpoint_every=100,progress=lambda _:None)
        with closing(sqlite3.connect(self.out/'manifest.sqlite')) as db:
            saved=[json.loads(r[0]) for r in db.execute('SELECT record FROM images')]
        self.assertEqual(len(saved),2)
        self.assertNotIn('00000/2.png',[r['relative_path'] for r in saved])
        resumed=self.run_prepare()
        self.assertEqual(resumed['statistics']['cache_hits'],2)
        self.assertEqual(resumed['statistics']['filtered'],3)

    def test_force_close_terminates_a_real_idle_process_and_is_idempotent(self):
        worker=object.__new__(LandmarkWorker)
        worker._close_lock=threading.Lock();worker._closed=False
        worker.stderr=(self.base/'idle-worker.log').open('w',encoding='utf-8')
        worker.process=subprocess.Popen([sys.executable,'-u','-c','import time; time.sleep(3600)'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=worker.stderr,text=True,encoding='utf-8')
        worker.replies=queue.Queue();worker.reader=threading.Thread(target=worker._read,daemon=True);worker.reader.start()
        try:
            worker.close(force=True);worker.close(force=True)
            self.assertIsNotNone(worker.process.poll());self.assertFalse(worker.reader.is_alive())
        finally:
            if worker.process.poll() is None:worker.process.kill();worker.process.wait(timeout=5)

    def test_model_initialization_error_is_not_retried_as_transport_failure(self):
        worker=Mock();worker.filter.side_effect=RuntimeError('model weights missing')
        with patch('src.data_pipeline.execution.LandmarkWorker',return_value=worker) as factory:
            fleet=WorkerFleet(1,dict(DEFAULTS),'version',None)
            try:
                with self.assertRaisesRegex(RuntimeError,'model weights missing'):
                    fleet.submit(Path('image.png'),None).result(timeout=3)
                self.assertEqual(factory.call_count,1)
            finally:fleet.close()

    def test_transport_timeout_has_image_log_tail_and_exit_code(self):
        worker=object.__new__(LandmarkWorker)
        worker.log=self.base/'worker.log';worker.log.write_text('diagnostic tail',encoding='utf-8')
        worker.process=Mock();worker.process.poll.return_value=None
        worker.stderr=StringIO();worker.replies=Mock();worker.replies.get.side_effect=queue.Empty
        with self.assertRaises(WorkerTransportError) as raised:worker.request({'path':'specific-image.png'})
        self.assertIn('specific-image.png',str(raised.exception));self.assertIn('diagnostic tail',str(raised.exception))
        self.assertIn('180 Sekunden',str(raised.exception))

    def test_protocol_corruption_is_transport_failure_but_model_error_is_not(self):
        worker=object.__new__(LandmarkWorker)
        worker.log=self.base/'worker.log';worker.log.write_text('diagnostic',encoding='utf-8')
        worker.process=Mock();worker.process.poll.return_value=None;worker.stderr=StringIO();worker.replies=queue.Queue()
        worker.replies.put('invalid-json')
        with self.assertRaises(WorkerTransportError):worker.request({'path':'image.png'})
        worker.replies.put(json.dumps({'infrastructure_error':'missing model'}))
        with self.assertRaises(RuntimeError) as raised:worker.request({'path':'image.png'})
        self.assertNotIsInstance(raised.exception,WorkerTransportError)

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
