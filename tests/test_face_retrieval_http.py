"""Real loopback protocol and exports with explicitly substituted GPU encoders."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.face_retrieval.browser import Workbench, create_server
from src.face_retrieval.engine import RetrievalEngine
from src.face_retrieval.remote import RemoteRetrieval
from src.face_retrieval.service import Worker, start_service
from src.face_retrieval.dataset import signature
from tests.test_face_retrieval import FakeEncoder, images


def wait(workbench):
    deadline = time.monotonic() + 30
    while workbench.busy and time.monotonic() < deadline: time.sleep(.02)
    if workbench.busy: raise AssertionError('Local worker timeout')
    state = workbench.state()
    if state['error']: raise AssertionError(state['error'])
    return state


@contextmanager
def local_server(workbench):
    server = create_server(workbench, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try: yield f'http://127.0.0.1:{server.server_port}'
    finally: server.shutdown(); server.server_close(); thread.join(timeout=5)


def request(url, payload=None, headers=None):
    return urlopen(Request(url, data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json', 'X-Retrieval': '1', **(headers or {})}), timeout=20)


class RetrievalHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.dataset = images(self.root / 'images')
        engine = RetrievalEngine(self.root / 'remote', device='cpu', factory=lambda name, *_: FakeEncoder(name))
        self.worker = Worker(self.root / 'remote', engine=engine)
        self.server, _, self.token = start_service(worker=self.worker, port=0)
        self.addCleanup(self.worker.close)
        self.addCleanup(self.server.server_close); self.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def test_authenticated_upload_resume_and_same_dataset_retrieval(self):
        with self.assertRaises(HTTPError): request(self.url + '/health')
        remote = RemoteRetrieval(self.url, self.token).connect()
        self.assertEqual(remote.upload(self.dataset)['transferred'], 3)
        self.assertEqual(remote.upload(self.dataset)['reused'], 3)
        result = remote.run(dict(kind='retrieve', fingerprint=self.dataset['fingerprint'], models=['clip','flip_itm'],
            queries=[dict(id='Q01', text='A face')], top_k=3))
        self.assertEqual(len(result['results']), 6)
        self.assertFalse(result['failures'])
        bad = dict(self.dataset, images=[dict(self.dataset['images'][0], relative_path='../escape.png')])
        bad['fingerprint'] = signature(bad['images'])
        with self.assertRaises(ValueError): remote.request('/dataset', bad)

    def test_browser_search_annotation_selection_and_archive(self):
        workbench = Workbench(self.root / 'images', self.root / 'local-results'); self.addCleanup(workbench.close)
        with local_server(workbench) as url:
            with request(url + '/') as response: self.assertIn('Facial Retrieval Lab', response.read().decode())
            for payload in [dict(kind='dataset'), dict(kind='connect', url=self.url, token=self.token),
                            dict(kind='retrieve', models=['clip'], query_id='Q01')]:
                with request(url + '/api/action', payload) as response: self.assertEqual(response.status, 202)
                state = wait(workbench)
            self.assertEqual(len(state['results']), 3)
            self.assertNotIn(self.token, json.dumps(state))
            task = state['tasks'][0]
            workbench.submit(dict(kind='annotate', query_id=task['query_id'], image_id=task['image_id'],
                labels={attribute:'present' for attribute in task['attributes']})); wait(workbench)
            self.assertEqual(workbench.state()['metrics']['overall'][0]['macro_at_5'], 1)
            workbench.submit(dict(kind='select', image_id=task['image_id'])); state = wait(workbench)
            original = Path(state['selected']['original_path']).read_bytes()
            with request(url + '/selected') as response: self.assertEqual(response.read(), original)
            workbench.submit(dict(kind='export')); wait(workbench)
            with request(url + '/export.zip') as response: self.assertTrue(response.read().startswith(b'PK'))
            restored = Workbench(self.root / 'images', self.root / 'local-results')
            self.addCleanup(restored.close); restored.submit(dict(kind='dataset')); restored_state = wait(restored)
            self.assertEqual(restored_state['annotations'], state['annotations'])

    def test_local_origin_and_unknown_image_rejected(self):
        workbench = Workbench(self.root / 'images', self.root / 'results'); self.addCleanup(workbench.close)
        with local_server(workbench) as url:
            with self.assertRaises(HTTPError): request(url + '/api/state', headers={'Origin':'https://elsewhere.test'})
            with self.assertRaises(HTTPError): request(url + '/image/../../private')


if __name__ == '__main__': unittest.main()
