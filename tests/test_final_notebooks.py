from io import BytesIO
import json
from pathlib import Path
import unittest
from zipfile import ZipFile
from src.data_pipeline.prepare_colab import build_notebook
from evaluation.scripts.build_notebooks import build,snapshot
from src.integrated_prototype.final_colab import build_notebook as final_workflow


class FinalNotebookTests(unittest.TestCase):
    def test_notebooks_match_generators_and_compile(self):
        artifacts=[(Path('notebooks/ffhq_incremental_colab.ipynb'),build_notebook()),
                   (Path('notebooks/final_workflow_colab.ipynb'),final_workflow()),
                   (Path('evaluation/notebooks/qwen_comparison_colab.ipynb'),build('qwen')),
                   (Path('evaluation/notebooks/methods_comparison_colab.ipynb'),build('methods')),
                   (Path('evaluation/notebooks/retrieval_comparison_colab.ipynb'),build('retrieval')),
                   (Path('evaluation/notebooks/retrieval_legacy_comparison_colab.ipynb'),build('retrieval_legacy'))]
        for path,notebook in artifacts:
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')),notebook)
            for i,cell in enumerate(notebook['cells']):
                if cell['cell_type']=='code':compile(''.join(cell['source']),str(path)+f':{i}','exec')
    def test_source_bundle_never_contains_private_images_or_weights(self):
        with ZipFile(BytesIO(snapshot())) as archive:
            self.assertTrue(all(Path(n).suffix not in ('.png','.jpg','.pt','.pth','.task','.gguf','.safetensors') for n in archive.namelist()))
            self.assertIn('evaluation/datasets/language_cases.json',archive.namelist())
            self.assertIn('src/data_pipeline/search_service.py',archive.namelist())
