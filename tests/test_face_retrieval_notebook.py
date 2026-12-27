"""Validate the delivered snapshot, section structure and dataset-free startup."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from src.face_retrieval.prepare_colab import build_notebook, bundle


class NotebookTests(unittest.TestCase):
    def test_reproducible_snapshot_and_thirteen_sections(self):
        import hashlib
        self.assertEqual(bundle(), bundle())
        with ZipFile(BytesIO(bundle())) as archive:
            for name, checksum in json.loads(archive.read('manifest.json')).items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), checksum)
            self.assertNotIn('src/integrated_prototype/session.py', archive.namelist())
        notebook = build_notebook()
        self.assertEqual(notebook, json.loads(Path('notebooks/face_retrieval_experiments.ipynb').read_text(encoding='utf-8')))
        headings = [''.join(cell['source']).split('\n')[0] for cell in notebook['cells'] if cell['cell_type']=='markdown']
        self.assertEqual(len(headings), 13)
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type']=='code': compile(''.join(cell['source']), f'cell-{index}', 'exec')

    def test_embedded_service_imports_without_models_or_dataset(self):
        notebook = build_notebook()
        extraction = ''.join(notebook['cells'][3]['source'])
        with tempfile.TemporaryDirectory() as folder:
            extraction = extraction.replace("Path('/content/retrieval_source')", 'Path(' + repr(folder) + ')')
            program = 'from pathlib import Path\nimport sys\n' + extraction
            program += '\nfrom src.face_retrieval.service import Worker\n'
            program += 'worker = Worker(Path(' + repr(folder) + ') / "runtime")\n'
            program += 'assert worker.engine.encoder is None\nassert worker.engine.dataset is None\nworker.close()\n'
            file = Path(folder) / 'smoke.py'; file.write_text(program, encoding='utf-8')
            result = subprocess.run([sys.executable, str(file)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__': unittest.main()
