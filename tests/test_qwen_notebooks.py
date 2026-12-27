"""Check executable model selection and matching snapshots without GPU inference."""
from contextlib import redirect_stdout
from io import BytesIO,StringIO
import json
from pathlib import Path
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from zipfile import ZipFile

from evaluation.scripts.build_notebooks import QWEN_SINGLE_NOTEBOOKS,build
from evaluation.scripts.qwen_workflow import SUITES

ROOT=Path(__file__).resolve().parents[1]


class SingleQwenNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks={profile:build('qwen',model_profile=profile) for profile in QWEN_SINGLE_NOTEBOOKS}

    def test_inference_cell_runs_only_its_model_with_persistent_results_and_full_cases(self):
        for profile,notebook in self.notebooks.items():
            with self.subTest(model=profile):
                code=[''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code']
                config=next(text for text in code if text.startswith('RUN_MODELS=True'))
                infer=next(text for text in code if 'evaluation=run_qwen_test(' in text)
                namespace={'PROJECT':ROOT,'SHA256':'controlled-source-hash'}
                exec(config,namespace)
                colab=ModuleType('google.colab');colab.drive=SimpleNamespace(mount=Mock())
                google=ModuleType('google');google.colab=colab
                with patch.dict('sys.modules',{'google':google,'google.colab':colab}), \
                     patch('src.integrated_prototype.colab_setup.configure_caches',return_value={'HF_HUB_CACHE':'controlled-cache'}) as cache, \
                     patch('evaluation.scripts.qwen_workflow.run_qwen_test',return_value={'controlled':True}) as run, \
                     redirect_stdout(StringIO()):
                    exec(infer,namespace)
                colab.drive.mount.assert_called_once_with('/content/drive')
                cache.assert_called_once_with('/content/model-cache')
                run.assert_called_once_with(ROOT,namespace['PROJECT_FOLDER']+'/cache/evaluation/qwen',[profile],
                    run_full=True,allow_download=True,source_sha256='controlled-source-hash')
                self.assertEqual(namespace['evaluation'],{'controlled':True})
                self.assertIn("files.download(str(evaluation['archive']))",code[-1])
                self.assertEqual(sum('files.download(' in text for text in code),1)

    def test_artifacts_compile_and_share_the_same_frozen_code_and_all_116_cases(self):
        fingerprints=[]
        for profile,notebook in self.notebooks.items():
            path=ROOT/'evaluation/notebooks'/QWEN_SINGLE_NOTEBOOKS[profile]
            with self.subTest(model=profile):
                self.assertEqual(json.loads(path.read_text(encoding='utf-8')),notebook)
                self.assertEqual(notebook['metadata']['colab']['name'],path.name)
                for i,cell in enumerate(notebook['cells']):
                    if cell['cell_type']=='code':compile(''.join(cell['source']),str(path)+':'+str(i),'exec')
                source=next(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code' and 'SOURCE=base64.b64decode(' in ''.join(cell['source']))
                # Only evaluate the snapshot literals; never run install/inference cells.
                import ast,base64,hashlib
                assignments={node.targets[0].id:node.value for node in ast.parse(source).body
                    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)}
                sha=ast.literal_eval(assignments['SHA256'])
                data=base64.b64decode(ast.literal_eval(assignments['SOURCE'].args[0]))
                self.assertEqual(hashlib.sha256(data).hexdigest(),sha);fingerprints.append(sha)
                with ZipFile(BytesIO(data)) as archive:
                    manifest=json.loads(archive.read('manifest.json'))
                    self.assertTrue(all(hashlib.sha256(archive.read(name)).hexdigest()==digest for name,digest in manifest.items()))
                    cases=[case for _,filename in SUITES for case in json.loads(archive.read('evaluation/datasets/'+filename))]
                    self.assertEqual(len(cases),116)
        self.assertEqual(len(set(fingerprints)),1)

    def test_invalid_selection_fails_before_building_or_running_any_model(self):
        for kind,profile in [('qwen','unknown'),('methods','qwen3-4b'),('retrieval','qwen3-14b')]:
            with self.subTest(kind=kind,profile=profile):
                with self.assertRaises(ValueError):build(kind,model_profile=profile)


if __name__=='__main__':unittest.main()
