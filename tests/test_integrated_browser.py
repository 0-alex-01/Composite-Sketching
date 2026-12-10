"""Local HTTP flows, real color execution, concurrency and revision protection."""
import base64
from contextlib import contextmanager
from io import BytesIO
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from src.integrated_prototype.browser import BrowserWorkbench, create_server
from src.integrated_prototype.session import IntegratedSession, ExistingTools
from tests.test_integrated_prototype import decision


def wait(workbench):
    deadline = time.monotonic() + 10
    while workbench.state()['busy'] and time.monotonic() < deadline:
        time.sleep(.01)
    state = workbench.state()
    if state['busy']: raise AssertionError('Job did not finish')
    return state


@contextmanager
def serve(workbench):
    server = create_server(workbench, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def request(url, data=None, headers=None):
    return urlopen(Request(url, data=None if data is None else json.dumps(data).encode(),
        headers={'Content-Type': 'application/json', 'X-Workbench': '1', **(headers or {})}), timeout=10)


class BrowserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        masks = Mock()
        masks.generate.return_value = (Image.new('L', (80, 80), 255), {})
        session = IntegratedSession(self.temp.name, tools=ExistingTools(masks=masks))
        self.workbench = BrowserWorkbench(session=session)
        self.addCleanup(self.workbench.close)
        stream = BytesIO(); Image.new('RGB', (80, 80), '#967558').save(stream, format='PNG')
        self.content = base64.b64encode(stream.getvalue()).decode()

    def action(self, kind, **payload):
        self.workbench.submit(kind, dict(revision=self.workbench.session.revision, **payload))
        return wait(self.workbench)

    def test_http_upload_color_review_history_download(self):
        with serve(self.workbench) as url:
            with request(url + '/') as response:
                self.assertIn('Original & aktueller Stand', response.read().decode())
            with request(url + '/api/catalog') as response:
                self.assertIn('nose', json.load(response)['regions'])
            with request(url + '/api/action', dict(kind='upload', content=self.content)) as response:
                self.assertEqual(response.status, 202)
            state = wait(self.workbench)
            self.assertTrue(state['loaded'])
            with request(url + '/images/current.png') as response:
                baseline = response.read()
            state = self.action('prepare', decision=decision('color'))
            self.assertTrue(state['needs_review'])
            with request(url + '/images/mask.png') as response:
                self.assertEqual(Image.open(BytesIO(response.read())).size, (80, 80))
            state = self.action('apply', reviewed=True, pending_id=state['pending_id'])
            self.assertIsNone(state['error'])
            self.assertEqual(state['cursor'], 1)
            with request(url + '/export.png') as response:
                self.assertNotEqual(response.read(), baseline)
                self.assertIn('attachment', response.headers['Content-Disposition'])
            with request(url + '/export.json') as response:
                self.assertEqual(len(json.load(response)['transformations']), 1)
            self.action('control', action='undo')
            self.assertEqual(self.action('control', action='redo')['cursor'], 1)
            self.assertEqual(self.action('control', action='reset')['cursor'], 0)

    def test_review_is_bound_to_prepared_action_not_only_revision(self):
        self.action('upload', content=self.content)
        first = self.action('prepare', decision=decision('color'))
        second = self.action('prepare', decision=decision('color', color='black'))
        self.assertNotEqual(first['pending_id'], second['pending_id'])
        state = self.action('apply', reviewed=True, pending_id=first['pending_id'])
        self.assertIn('Auswahl hat sich geändert', state['error'])
        self.assertEqual(state['cursor'], 0)
        state = self.action('apply', reviewed=False, pending_id=second['pending_id'])
        self.assertIn('Maske', state['error'])

    def test_stale_revisions_and_concurrent_jobs_rejected(self):
        self.action('upload', content=self.content)
        with self.assertRaises(ValueError):
            self.workbench.submit('text', dict(revision=0, text='Nase schmaler'))
        with self.workbench.lock:
            self.workbench.busy = True
        with self.assertRaises(ValueError): self.workbench.submit('upload', {})
        self.workbench.busy = False

    def test_text_response_uses_same_state_and_clarifies_without_edit(self):
        self.action('upload', content=self.content)
        engine = Mock()
        engine.interpret.return_value = (dict(schema_version=1, status='clarify', action=None,
            reason='multiple_changes', question='Welche Änderung zuerst?'), {})
        self.workbench.session.engine = engine
        state = self.action('text', text='Nase schmaler und Haare braun')
        self.assertEqual(state['cursor'], 0)
        self.assertIn('Welche Änderung zuerst?', state['message'])
        self.assertFalse(state['needs_review'])

    def test_remote_connection_does_not_expose_token_in_state(self):
        engine = Mock()
        with patch('src.face_actions.remote.RemoteActions') as remote:
            remote.return_value.connect.return_value = engine
            state = self.action('connect', backend='qwen', url='https://example.test', token='private-test-token')
            self.assertTrue(state['qwen'])
            self.assertNotIn('private-test-token', json.dumps(state))
        self.assertFalse(self.action('disconnect', backend='qwen')['qwen'])

    def test_cross_origin_and_host_rejected_and_static_paths_bounded(self):
        with serve(self.workbench) as url:
            for path, headers in (('/api/state', {'Host': 'evil.example'}),
                                  ('/api/state', {'Origin': 'https://evil.example'}),
                                  ('/../session.py', {})):
                with self.assertRaises(HTTPError): request(url + path, headers=headers)
            with self.assertRaises(HTTPError):
                request(url + '/api/action', dict(kind='upload', content=self.content),
                        headers={'X-Workbench': '0'})


if __name__ == '__main__':
    unittest.main()
