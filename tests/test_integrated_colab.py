"""Standalone packaging and lazy direct models, without pretending to run CUDA."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from src.integrated_prototype.colab_runtime import LazyActions, CachedLandmarks, create_session
from src.integrated_prototype.prepare_colab import build_notebook, build_service_notebook, bundle


class ColabIntegrationTests(unittest.TestCase):
    def test_setup_rejects_python_313_before_installation(self):
        setup = ''.join(build_notebook()['cells'][1]['source']).split('import torch\n')[0]
        with patch.object(sys, 'version_info', (3, 13, 0)), patch('subprocess.run') as install:
            with self.assertRaisesRegex(RuntimeError, '2026.07'):
                exec(compile(setup, 'installation-cell', 'exec'), {})
            install.assert_not_called()

    def test_setup_includes_actual_pip_error_in_exception(self):
        setup = ''.join(build_notebook()['cells'][1]['source']).split('import torch\n')[0]
        failure = subprocess.CompletedProcess(args=[], returncode=1, stdout='resolver output',
                                               stderr='ERROR: controlled dependency conflict')
        with patch.object(sys, 'version_info', (3, 12, 0)), patch('subprocess.run', return_value=failure):
            with self.assertRaisesRegex(RuntimeError, 'ERROR: controlled dependency conflict'):
                exec(compile(setup, 'installation-cell', 'exec'), {})

    def test_lazy_qwen_loads_once_and_preserves_contract(self):
        lazy = LazyActions()
        engine = Mock()
        engine.interpret.return_value = ('decision', 'details')
        with patch('src.face_actions.prepare_colab.build_payload', return_value={'snapshot': True}) as payload, \
             patch('src.face_actions.runtime.load_engine', return_value=engine) as load:
            self.assertIsNone(lazy.engine)
            self.assertEqual(lazy.interpret('Nase schmaler'), ('decision', 'details'))
            lazy.interpret('Welche Änderung zuerst?')
            payload.assert_called_once()
            load.assert_called_once_with({'snapshot': True})
            self.assertEqual(engine.interpret.call_count, 2)

    def test_landmark_model_reused_for_multiple_images(self):
        detect = CachedLandmarks()
        with patch('src.landmarks.model.download_model') as download, \
             patch('src.landmarks.detector.FaceLandmarkDetector') as factory:
            detect('first image'); detect('second image')
            download.assert_called_once()
            factory.assert_called_once()
            self.assertEqual(factory.return_value.detect.call_count, 2)

    def test_direct_session_has_no_loaded_models_or_network_connection(self):
        session = create_session('.cache/test-not-used')
        self.assertIsNone(session.engine.engine)
        self.assertIsNone(session.tools.inpainter.pipeline)
        self.assertIs(session.tools.detect, session.tools.masks.landmark_detector)
        self.assertIsNone(session.tools.detect.detector)

    def test_bundle_determinism_manifest_and_notebook_syntax(self):
        import hashlib
        data = bundle()
        self.assertEqual(data, bundle())
        with ZipFile(BytesIO(data)) as archive:
            names = archive.namelist()
            self.assertTrue(all('.venv' not in name and '__pycache__' not in name for name in names))
            for name, checksum in json.loads(archive.read('manifest.json')).items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), checksum)
            self.assertIn('src/face_actions/action.schema.json', names)
            self.assertIn('src/integrated_prototype/colab_runtime.py', names)
        notebook = build_notebook()
        artifact = Path('notebooks/integrated_colab_ui.ipynb')
        self.assertEqual(json.loads(artifact.read_text(encoding='utf-8')), notebook)
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'colab-cell-{index}', 'exec')

    def test_browser_services_notebook_avoids_local_segmentation_install(self):
        notebook = build_service_notebook()
        self.assertEqual(json.loads(Path('notebooks/integrated_prototype.ipynb').read_text(encoding='utf-8')), notebook)
        setup = ''.join(notebook['cells'][1]['source'])
        for package in ('pyfacer', 'mediapipe', 'ultralytics', 'ipywidgets'):
            self.assertNotIn(package, setup)
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'service-cell-{index}', 'exec')

    def test_embedded_snapshot_launches_in_fresh_process_without_models(self):
        notebook = build_notebook()
        extraction = ''.join(notebook['cells'][2]['source'])
        ui = ''.join(notebook['cells'][3]['source'])
        with tempfile.TemporaryDirectory() as folder:
            extraction = extraction.replace("Path('/content/integrated_prototype')", 'Path(' + repr(folder) + ')')
            # Only the Colab widget-manager and installation cell is skipped.
            # Execute exactly the embedded code and UI in a fresh interpreter.
            program = extraction + '\nfrom unittest.mock import patch\n'
            program += "with patch('IPython.display.display') as display:\n"
            program += ''.join('    ' + line + '\n' for line in ui.splitlines())
            program += '    assert display.call_count == 1\n'
            program += 'assert session.engine.engine is None\nassert session.tools.inpainter.pipeline is None\n'
            script = Path(folder) / 'snapshot_smoke.py'
            script.write_text(program, encoding='utf-8')
            result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
