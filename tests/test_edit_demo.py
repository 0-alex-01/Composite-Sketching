"""Interactive controller contracts with real warping and controlled inference."""
import asyncio
from contextlib import redirect_stdout
from io import BytesIO
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.edit_demo.session import EditSession
from src.edit_demo.prepare_colab import build_bundle, build_notebook, demo_payload
from src.llm_edit.semantic import decode_semantic
from src.warping.common.editor import fingerprint


class ExampleEngine:
    metadata = dict(model='Qwen/Qwen3-14B', model_revision='controlled-test')

    def __init__(self):
        self.action = 'nose.width.decrease'
        self.intensity = 'small'
        self.calls = []

    def interpret(self, text):
        self.calls.append(text)
        raw = json.dumps(dict(action=self.action, intensity=self.intensity, selection='all'))
        return decode_semantic(raw), dict(raw=raw)


class Detector:
    calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def detect(self, image):
        Detector.calls += 1
        return dict(pixel_xy=[[0,0]]*478, model=dict(sha256='controlled-test'), face_index=0)


REGION = {'nose': {'nose': {'points': [[100,30],[90,50],[110,50],[92,85],[100,90],[108,85],
                                     [78,100],[122,100],[90,103],[110,103],[100,113]]}}}


def picture():
    image = Image.fromarray(np.random.default_rng(12).integers(0,256,(160,240,3),dtype=np.uint8))
    content = BytesIO()
    image.save(content, format='PNG')
    return image, content.getvalue()


class EditDemoTests(unittest.TestCase):
    def test_reuses_engine_and_landmarks_and_renders_from_original(self):
        Detector.calls = 0
        engine = ExampleEngine()
        original, data = picture()
        with tempfile.TemporaryDirectory() as directory, \
             patch('src.edit_demo.session.build_annotations', return_value=(REGION, {})):
            session = EditSession(engine, directory, detector_factory=Detector, prompt_version='test')
            session.set_image(data, 'face.png')
            first = session.apply('Nase leicht schmaler')
            engine.intensity = 'medium'
            second = session.apply('Nase mittel schmaler')
            self.assertEqual(session.progress['phase'], 'done')
            self.assertEqual(second['timings']['landmark_seconds'], 0.)
            self.assertGreater(second['timings']['warp_seconds'], 0.)
            self.assertEqual(Detector.calls, 1)
            self.assertEqual(len(engine.calls), 2)
            with Image.open(first['result']) as one, Image.open(second['result']) as two:
                self.assertTrue(np.any(np.asarray(one) != np.asarray(two)))
            for outcome in (first, second):
                folder = Path(outcome['folder'])
                with Image.open(folder/'original.png') as image:
                    self.assertEqual(fingerprint(image), fingerprint(original))
                record = json.loads((folder/'instruction.json').read_text(encoding='utf-8'))
                self.assertEqual(record['model']['demo_prompt_version'], 'test')
                self.assertTrue((folder/'llm_request.json').is_file())
            self.assertAlmostEqual(json.loads((Path(second['folder'])/'instruction.json').read_text())
                                   ['resolved_parameters']['nose']['width'], .84)
            with ZipFile(session.result_archive()) as archive:
                self.assertTrue({'result.png','original.png','comparison.png','llm_request.json'} <= set(archive.namelist()))
            old = session.image_path
            session.set_image(data, 'face.png')
            self.assertNotEqual(old, session.image_path)
            self.assertIsNone(session.last_edit)
            self.assertIsNone(session._recipes)

    def test_clarification_keeps_last_result_and_does_not_create_a_warp(self):
        engine = ExampleEngine()
        with tempfile.TemporaryDirectory() as directory, \
             patch('src.edit_demo.session.build_annotations', return_value=(REGION, {})):
            session = EditSession(engine, directory, detector_factory=Detector)
            session.set_image(picture()[1])
            edited = session.apply('Nase schmaler')
            files_before = set(Path(directory).rglob('*'))
            engine.action = 'clarify.multiple_changes'
            outcome = session.apply('Nase schmaler und Augen größer')
            self.assertEqual(outcome['status'], 'clarify')
            self.assertEqual(session.last_edit, edited)
            self.assertEqual(set(Path(directory).rglob('*')), files_before)

    def test_invalid_response_and_unavailable_region_never_detect_or_warp(self):
        engine = ExampleEngine()
        with tempfile.TemporaryDirectory() as directory:
            session = EditSession(engine, directory)
            session.set_image(picture()[1])
            with patch.object(session, '_detect', side_effect=AssertionError('Must not detect')):
                engine.action = 'ears.size.decrease'
                self.assertEqual(session.apply('Ohren kleiner')['status'], 'unavailable')
                with patch.object(engine, 'interpret', return_value=(decode_semantic(
                        '{"action":"nose.width.decrease","intensity":"small","selection":"all"}'),
                        {'raw':'{}'})):
                    with self.assertRaises(ValueError):
                        session.apply('Nase schmaler')
                self.assertEqual(session.progress['phase'], 'error')
            self.assertIsNone(session.last_edit)
            self.assertFalse((Path(directory)/'results').exists())

    def test_missing_image_is_rejected_before_inference(self):
        engine = ExampleEngine()
        with tempfile.TemporaryDirectory() as folder:
            session = EditSession(engine, folder)
            with self.assertRaisesRegex(ValueError, 'Bild hochladen'):
                session.apply('Nase schmaler')
        self.assertEqual(engine.calls, [])

    def test_processing_error_archive_preserves_traceback_without_images(self):
        from src.edit_demo.diagnostics import diagnostic_archive
        engine = ExampleEngine()
        with tempfile.TemporaryDirectory() as folder:
            session = EditSession(engine, folder)
            session.set_image(picture()[1])
            with patch.object(engine,'interpret',side_effect=RuntimeError('controlled inference failure')):
                with self.assertRaisesRegex(RuntimeError,'controlled inference failure'):
                    session.apply('Nase schmaler')
            self.assertEqual(session.progress['phase'],'error')
            with ZipFile(diagnostic_archive(session)) as archive:
                self.assertEqual(set(archive.namelist()), {'events.jsonl','status.json'})
                status=json.loads(archive.read('status.json'))
                self.assertEqual(status['last_error']['source'],'processing')
                self.assertIn('controlled inference failure',status['last_error']['traceback'])
                events=[json.loads(line) for line in archive.read('events.jsonl').decode('utf-8').splitlines()]
                self.assertTrue(any(e['event']=='error' for e in events))
                self.assertTrue(any(e['event']=='request' and e['text']=='Nase schmaler' for e in events))

    @unittest.skipUnless(importlib.util.find_spec('IPython'), 'Native display requires a notebook environment')
    def test_direct_run_shows_native_result_and_phases_without_widgets(self):
        from src.edit_demo.diagnostics import run_direct
        with tempfile.TemporaryDirectory() as folder, \
             patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            session=EditSession(ExampleEngine(),folder,detector_factory=Detector)
            session.set_image(picture()[1])
            with patch('IPython.display.display') as display, redirect_stdout(io.StringIO()) as output:
                result=run_direct(session,'Nase schmaler')
            self.assertEqual(result['status'],'edited')
            self.assertIn('Textverständnis / LLM',output.getvalue())
            self.assertIn('Warping und Bilddateien speichern',output.getvalue())
            self.assertEqual(display.call_count,1)
            self.assertIsNone(session.phase_callback)

    @unittest.skipUnless(importlib.util.find_spec('IPython'), 'Native display requires a notebook environment')
    def test_direct_run_failure_is_printed_and_exported(self):
        from src.edit_demo.diagnostics import run_direct
        engine=ExampleEngine()
        with tempfile.TemporaryDirectory() as folder:
            session=EditSession(engine,folder)
            session.set_image(picture()[1])
            with patch.object(engine,'interpret',side_effect=ValueError('controlled direct failure')), \
                 redirect_stdout(io.StringIO()) as output:
                result=run_direct(session,'Nase schmaler')
            self.assertIsNone(result)
            self.assertIn('FEHLER IM DIREKTTEST',output.getvalue())
            self.assertIn('controlled direct failure',output.getvalue())
            self.assertTrue(list((Path(folder)/'diagnostics').glob('edit_demo_diagnostics_*.zip')))
            self.assertEqual(session.last_error['source'],'direct_cell')
            self.assertIsNone(session.phase_callback)

    def test_bundle_is_source_only_and_uses_a_separate_side_convention(self):
        import hashlib
        from src.llm_edit.colab_runtime import contract_for
        from src.llm_edit.prepare_colab import build_payload
        frozen, _ = build_payload()
        payload = demo_payload()
        contract_for(payload)
        self.assertNotEqual(frozen['prompt_version'], payload['prompt_version'])
        self.assertEqual(set(payload['schema']['properties']),set(frozen['schema']['properties'])|{'question','clarification'})
        self.assertEqual(set(payload['schema']['properties']['action']['enum']),
                         set(frozen['schema']['properties']['action']['enum'])|{'help.capabilities'})
        self.assertIn('Links/rechts meint immer die Bildansicht', payload['system_prompt'])
        self.assertNotEqual(frozen['system_prompt'], payload['system_prompt'])
        bundle, manifest = build_bundle()
        with ZipFile(BytesIO(bundle)) as archive:
            self.assertTrue(all(name.endswith(('.py','.json')) for name in archive.namelist()))
            for name, digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
        for index, cell in enumerate(build_notebook()['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'demo-cell-{index}', 'exec')


@unittest.skipUnless(importlib.util.find_spec('ipywidgets'), 'Notebook widgets are an optional Colab dependency')
class NotebookUITests(unittest.IsolatedAsyncioTestCase):
    async def test_direct_notebook_cell_populates_widget_and_downloads_existing_result(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        from src.edit_demo.diagnostics import snapshot
        cells = [''.join(c['source']) for c in build_notebook()['cells'] if c['cell_type']=='code']
        direct = next(c for c in cells if 'direct_outcome = run_direct' in c)
        download = next(c for c in cells if 'result_zip = session.result_archive()' in c)
        downloads = []
        with tempfile.TemporaryDirectory() as folder, \
             patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})), \
             patch('IPython.display.display') as display, redirect_stdout(io.StringIO()):
            session = EditSession(ExampleEngine(), folder, detector_factory=Detector)
            session.set_image(picture()[1])
            editor = NotebookEditor(session, widget_upload=False)
            namespace = dict(session=session, editor=editor)
            exec(compile(direct, 'direct-cell', 'exec'), namespace)
            self.assertFalse(editor.busy)
            self.assertFalse(editor.download_button.disabled)
            self.assertEqual(editor.result_view.layout.display, '')
            self.assertGreater(len(editor.result_view.value), 100)
            self.assertTrue(snapshot(session,editor)['result_file']['pixels_differ'])
            self.assertEqual(display.call_args.args[0].data[:8], b'\x89PNG\r\n\x1a\n')
            native = SimpleNamespace(download=lambda path: downloads.append(Path(path)))
            with patch.dict('sys.modules', {'google.colab':SimpleNamespace(files=native)}):
                exec(compile(download,'result-download-cell','exec'),namespace)
            self.assertEqual(len(session.engine.calls), 1)  # No new inference on download.
            with ZipFile(downloads[0]) as archive:
                self.assertIn('result.png', archive.namelist())
            editor.close()

    async def test_missing_result_file_is_reported_in_diagnostics(self):
        from src.edit_demo.diagnostics import result_file_status
        with tempfile.TemporaryDirectory() as folder:
            session = EditSession(ExampleEngine(), folder)
            session.last_edit = {'result':str(Path(folder)/'missing.png')}
            report = result_file_status(session)
            self.assertFalse(report['exists'])
            self.assertFalse(report['readable'])
            self.assertIn('error', report)

    async def test_finished_processing_but_failed_render_is_distinguished(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        from src.edit_demo.diagnostics import snapshot
        with tempfile.TemporaryDirectory() as folder, \
             patch('src.edit_demo.session.build_annotations',return_value=(REGION,{})):
            session=EditSession(ExampleEngine(),folder,detector_factory=Detector)
            session.set_image(picture()[1])
            with redirect_stdout(io.StringIO()):
                editor=NotebookEditor(session)
                editor.text.value='Nase schmaler'
                with patch('src.edit_demo.notebook_ui.preview_bytes',side_effect=ValueError('controlled preview failure')):
                    editor._clicked(None)
                    await asyncio.wait_for(editor.task,timeout=10)
            status=snapshot(session,editor)
            self.assertTrue(status['ui']['task']['done'])
            self.assertTrue(status['landmark_features'])
            self.assertIsNotNone(status['last_edit'])
            self.assertEqual(status['last_error']['source'],'result_display')
            self.assertIn('controlled preview failure',status['last_error']['traceback'])
            self.assertFalse(editor.busy)
            editor.close()

    async def test_notebook_diagnostic_cell_downloads_report_even_without_result(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        source=next(''.join(c['source']) for c in build_notebook()['cells']
                    if c['cell_type']=='code' and 'diagnostic_zip = diagnostic_archive' in ''.join(c['source']))
        downloads=[]
        native=SimpleNamespace(download=lambda path:downloads.append(Path(path)))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            session=EditSession(ExampleEngine(),folder)
            session.set_image(picture()[1])
            editor=NotebookEditor(session)
            with patch.dict('sys.modules',{'google.colab':SimpleNamespace(files=native)}):
                exec(compile(source,'diagnostic-export-cell','exec'),dict(session=session,editor=editor,json=json))
            self.assertEqual(len(downloads),1)
            with ZipFile(downloads[0]) as archive:
                status=json.loads(archive.read('status.json'))
                self.assertIsNone(status['last_edit'])
                self.assertIsNone(status['last_error'])
            editor.close()

    async def test_preloaded_image_enables_button_and_has_a_valid_preview(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        session = SimpleNamespace(original=picture()[0], last_edit=None)
        editor = NotebookEditor(session, widget_upload=False)
        self.assertFalse(editor.apply_button.disabled)
        self.assertIn('Bild geladen', editor.message.value)
        with Image.open(BytesIO(editor.original_view.value)) as preview:
            self.assertEqual(preview.format, 'PNG')
            self.assertLessEqual(max(preview.size), 480)
            self.assertAlmostEqual(preview.width/preview.height, session.original.width/session.original.height)
        self.assertEqual(editor.original_view.layout.display, '')
        self.assertEqual(editor.result_view.layout.display, 'none')
        editor.close()
        editor.close()  # Retrying after a cancelled native upload must be possible.

    async def test_widget_upload_event_and_invalid_payload_are_visible(self):
        from datetime import datetime, timezone
        from src.edit_demo.notebook_ui import NotebookEditor
        with tempfile.TemporaryDirectory() as folder:
            session = EditSession(ExampleEngine(), folder)
            editor = NotebookEditor(session)
            editor._uploaded({'new': ({'name':'missing-content.png'},)})
            self.assertIn('Bild konnte nicht geladen werden', editor.message.value)
            self.assertTrue(editor.apply_button.disabled)
            data = picture()[1]
            with redirect_stdout(io.StringIO()):
                editor.upload.value = (dict(name='face.png',type='image/png',size=len(data),
                    content=memoryview(data),last_modified=datetime.now(timezone.utc)),)
            self.assertIsNotNone(session.original)
            self.assertFalse(editor.apply_button.disabled)
            editor.close()

    async def test_native_colab_cell_loads_image_before_display_without_model_reload(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        source = next(''.join(c['source']) for c in build_notebook()['cells']
                      if c['cell_type']=='code' and 'uploaded = files.upload()' in ''.join(c['source']))
        engine = ExampleEngine()
        native = SimpleNamespace(upload=lambda: {'face.png':picture()[1]})
        with tempfile.TemporaryDirectory() as folder:
            namespace = dict(engine=engine,demo_root=Path(folder),payload={'prompt_version':'test'},BUNDLE_SHA256='test')
            with patch.dict('sys.modules', {'google.colab':SimpleNamespace(files=native)}), \
                 patch.object(NotebookEditor,'display',lambda self:self), redirect_stdout(io.StringIO()):
                exec(compile(source,'native-upload-cell','exec'),namespace)
            editor = namespace['editor']
            self.assertFalse(editor.widget_upload)
            self.assertFalse(editor.apply_button.disabled)
            self.assertIs(editor.session.engine, engine)
            self.assertEqual(engine.calls, [])
            editor.close()

    async def test_busy_guard_keeps_ui_responsive_and_prevents_duplicate_requests(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        release = threading.Event()
        calls = []

        def apply(text):
            calls.append(text)
            release.wait(timeout=5)
            return dict(status='clarify', decision={'status':'clarify'},
                        message='Bitte eine einzelne Änderung nennen.', timings={})

        session = SimpleNamespace(original=picture()[0], last_edit=None, apply=apply,
                                  progress=dict(phase='llm'))
        editor = NotebookEditor(session)
        editor.text.value = 'Nase schmaler und Augen größer'
        editor._clicked(None)
        first_task = editor.task
        editor._clicked(None)
        self.assertIs(first_task, editor.task)
        self.assertTrue(editor.upload.disabled)
        with self.assertRaisesRegex(ValueError, 'laufende Änderung'):
            editor.close()
        try:
            await asyncio.sleep(.05)
            self.assertEqual(len(calls), 1)
            self.assertIn('Textwunsch wird verstanden', editor.message.value)
            self.assertIn('Sekunden', editor.message.value)
        finally:
            release.set()
        with redirect_stdout(io.StringIO()):
            await asyncio.wait_for(first_task, timeout=5)
        self.assertFalse(editor.busy)
        self.assertFalse(editor.apply_button.disabled)
        self.assertTrue(editor.download_button.disabled)
        self.assertIn('kein Bild geändert', editor.message.value)
        editor.close()
        editor.apply_button.click()
        self.assertEqual(len(calls), 1)


@unittest.skipUnless(importlib.util.find_spec('ipywidgets'), 'Notebook widgets are an optional Colab dependency')
class NotebookSyncCallbackTests(unittest.TestCase):
    def test_button_callback_without_running_asyncio_loop_finishes_and_unlocks(self):
        from src.edit_demo.notebook_ui import NotebookEditor
        calls = []

        def apply(text):
            calls.append(text)
            return dict(status='clarify',message='Bitte präzisieren.',decision={},timings={})

        with redirect_stdout(io.StringIO()):
            editor = NotebookEditor(SimpleNamespace(original=picture()[0],last_edit=None,apply=apply))
            editor.text.value = 'Oberlippe schmaler'
            editor.apply_button.click()
        self.assertEqual(calls,['Oberlippe schmaler'])
        self.assertFalse(editor.busy)
        self.assertIn('Bitte präzisieren',editor.message.value)
        self.assertFalse(editor.apply_button.disabled)
        editor.close()


if __name__ == '__main__':
    unittest.main()
