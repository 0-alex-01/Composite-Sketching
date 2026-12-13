from io import BytesIO
import json
from pathlib import Path
import unittest
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from src.data_pipeline.prepare_colab import build_notebook
from evaluation.scripts.build_notebooks import build,snapshot
from src.integrated_prototype.final_colab import build_notebook as final_workflow


class FinalNotebookTests(unittest.TestCase):
    def test_filter_notebook_reads_shared_originals_and_skips_embedding_models_by_default(self):
        import ast
        from unittest.mock import patch
        notebook=build_notebook()
        settings=''.join(notebook['cells'][1]['source'])
        self.assertIn('BUILD_EMBEDDINGS=False',settings)
        self.assertIn('IMPORT_LIMIT=None',settings)
        self.assertIn("FILTER_WORKERS='auto'",settings)
        self.assertIn('FILTER_BATCH_SIZE=32',settings)
        self.assertIn('/ffhq-dataset/images1024x1024',settings)
        code=[''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code']
        install=next(cell for cell in code if 'SMOKE_TEST=' in cell)
        smoke=next(ast.literal_eval(node.value) for node in ast.parse(install).body
                   if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='SMOKE_TEST' for target in node.targets))
        self.assertNotIn('cuda.is_available',smoke);self.assertIn('mediapipe',smoke)
        filtering=next(cell for cell in code if 'manifest=prepare(' in cell)
        self.assertIn('DATA_ROOT=SOURCE_DATA_ROOT',filtering)
        self.assertIn('limit=IMPORT_LIMIT',filtering)
        self.assertIn('workers=FILTER_WORKERS',filtering)
        self.assertIn('checkpoint_every=FILTER_CHECKPOINT_EVERY',filtering)
        self.assertNotIn('stage_images(',filtering)
        embedding=next(cell for cell in code if cell.startswith('encoder=None'))
        with patch('src.data_pipeline.embeddings.HFEncoder') as load,patch('builtins.print'):
            exec(compile(embedding,'optional-embeddings','exec'),dict(BUILD_EMBEDDINGS=False))
            load.assert_not_called()

    def test_full_dataset_and_incremental_embeddings_from_extracted_notebook_sources(self):
        # Execute the shipped snapshot, not imports from the working tree. This
        # catches missing runtime assets such as the landmark environment lock.
        from tests.test_mediapipe_landmarks import synthetic_mesh
        with TemporaryDirectory() as folder:
            root=Path(folder)
            with ZipFile(BytesIO(snapshot())) as archive:archive.extractall(root)
            points=synthetic_mesh();points[[234,454,10,152]]=[[40,150],[260,150],[150,40],[150,265]]
            script='''
import json
from pathlib import Path
import numpy as np
from PIL import Image
from src.integrated_prototype.colab_data import stage_images
from src.data_pipeline.prepare import prepare
from src.data_pipeline.embeddings import build_index
root=Path.cwd();source=root/'private';source.mkdir();local=root/'local'
for i in range(13):Image.new('RGB',(300,300),(20+i*10,50,100)).save(source/f'{i:05}.png')
config=dict(min_sharpness=0,max_mouth_open=10,min_eye_open=0,max_yaw=180,max_pitch=180,max_roll=180,min_side=10)
points=POINTS
calls=[]
def detector(path):
    calls.append(str(path))
    return dict(pixel_xy=points,facial_transformation_matrix=np.eye(4).tolist(),model={'test':True})
class Encoder:
    metadata={'model':'test-double-not-a-real-model'}
    def encode_images(self,images):return np.array([np.asarray(image).mean(axis=(0,1))+1 for image in images])
stage_images(source,local,reserve_bytes=0,progress=lambda _:None)
first=prepare(local,root/'prepared',config=config,detector=detector,progress=lambda _:None)
index=build_index(root/'prepared',root/'index',Encoder(),progress=lambda _:None)
assert len(first['images'])==13 and not first['partial']
assert index['statistics']['count']==13 and index['statistics']['encoded']==13
Image.new('RGB',(300,300),(10,90,90)).save(source/'new.png')
Image.new('RGB',(300,300),(10,80,80)).save(source/'00000.png')
stage_images(source,local,reserve_bytes=0,progress=lambda _:None)
second=prepare(local,root/'prepared',config=config,detector=detector,progress=lambda _:None)
index=build_index(root/'prepared',root/'index',Encoder(),progress=lambda _:None)
assert second['statistics']['filtered']==2 and second['statistics']['cache_hits']==12
assert index['statistics']['count']==14 and index['statistics']['encoded']==2 and index['statistics']['cache_hits']==12
print('13 -> 14 images; only 2 changed/new images filtered and encoded')
'''.replace('POINTS',repr(points.tolist()))
            process=subprocess.run([sys.executable,'-c',script],cwd=root,capture_output=True,text=True,timeout=90)
            self.assertEqual(process.returncode,0,process.stdout+process.stderr)

    def test_default_configuration_uses_complete_dataset(self):
        notebook=final_workflow()
        settings=''.join(notebook['cells'][1]['source'])
        self.assertIn('IMPORT_LIMIT=None',settings)
        self.assertIn('STAGE_IMAGES=True',settings)
        self.assertIn('EMBEDDING_BATCH_SIZE=4',settings)
        self.assertNotIn('IMPORT_LIMIT=8',''.join(''.join(cell['source']) for cell in notebook['cells']))

    def test_drive_auth_failure_does_not_change_dataset_or_start_model_work(self):
        import sys
        from types import ModuleType,SimpleNamespace
        from unittest.mock import Mock,patch
        from src.integrated_prototype.final_colab import storage_cell
        setup=storage_cell()
        colab=ModuleType('google.colab')
        colab.drive=SimpleNamespace(mount=Mock(side_effect=RuntimeError('credential propagation was unsuccessful')))
        google=ModuleType('google');google.colab=colab
        configure=Mock()
        with patch.dict(sys.modules,{'google':google,'google.colab':colab}),patch.object(sys,'version_info',(3,12,0)),patch('subprocess.run') as install:
            with self.assertRaisesRegex(RuntimeError,'USE_DRIVE=False'):
                exec(compile(setup,'colab-setup','exec'),{'USE_DRIVE':True,'MODEL_CACHE_ROOT':'unused',
                     '_bootstrap':{'configure_caches':configure}})
            install.assert_not_called()
            configure.assert_not_called()

    def test_drive_model_cache_is_configured_after_mount(self):
        from types import ModuleType,SimpleNamespace
        from unittest.mock import Mock,patch
        from src.integrated_prototype.final_colab import storage_cell
        events=[]
        colab=ModuleType('google.colab')
        colab.drive=SimpleNamespace(mount=lambda path:events.append('mount'))
        google=ModuleType('google');google.colab=colab
        with TemporaryDirectory() as folder,patch.dict(sys.modules,{'google':google,'google.colab':colab}),patch.dict('os.environ'),patch('builtins.print'):
            settings=dict(USE_DRIVE=True,Path=Path,
                os=__import__('os'),PROJECT_FOLDER=folder,DATA_SUBFOLDER='daten',
                MODEL_CACHE_ROOT='/content/drive/MyDrive/model-cache',
                IMAGE_FOLDER=str(Path(folder)/'outside-project-images'),
                _bootstrap={'configure_caches':lambda path:events.append('cache')})
            exec(compile(storage_cell(),'storage','exec'),settings)
            self.assertEqual(settings['SOURCE_DATA_ROOT'],Path(settings['IMAGE_FOLDER']))
        self.assertEqual(events,['mount','cache'])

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
            self.assertIn('src/landmarks/uv.lock',archive.namelist())
