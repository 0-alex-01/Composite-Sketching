import contextlib
import copy
import io
import json
import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.dragdiffusion import experiment as exp
from src.dragdiffusion.backend import training_identity, UPSTREAM_REVISION
from src.dragdiffusion.backend import run_official
from src.dragdiffusion.prepare_colab_bundle import bundle
from src.dragdiffusion.run_experiment import execute, main


class DragDiffusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (128, 192, 3), dtype=np.uint8))
        self.image.save(self.root/'original.png')
        mask = Image.new('L', self.image.size)
        mask.paste(255, (20, 20, 140, 110))
        mask.save(self.root/'mask.png')
        self.edit = exp.prepare(self.root/'original.png', 'portrait of a person',
                                selection=[[60, 60], [70, 50]], mask_path=self.root/'mask.png',
                                output=self.root/'inputs', max_side=128)

    def test_scaled_points_and_portable_bundle(self):
        recipe, image, mask = exp.load_recipe(self.edit)
        self.assertEqual(image.size, (128, 80))
        np.testing.assert_allclose(recipe['points'][0], [40, 37.5])
        path = bundle(self.edit, self.root/'transfer.zip')
        with ZipFile(path) as archive:
            self.assertIn('input/input.png', archive.namelist())
            self.assertIn('src/dragdiffusion/backend.py', archive.namelist())
            self.assertFalse(any('cache/' in name or 'runs/' in name for name in archive.namelist()))
            archive.extractall(self.root/'remote')
        exp.load_recipe(self.root/'remote/input/edit.json')
        with self.assertRaises(ValueError):
            bundle(self.edit, path)

    def test_invalid_inputs_and_cancel_do_not_leave_runs(self):
        with patch.object(exp, 'select', side_effect=ValueError('cancelled')):
            with self.assertRaises(ValueError):
                exp.prepare(self.root/'original.png', 'portrait', output=self.root/'cancelled')
        self.assertFalse((self.root/'cancelled').exists())
        recipe, image, mask = exp.load_recipe(self.edit)
        for update in [{'points': [[40, 30]]}, {'points': [[float('nan'), 30], [40, 30]]},
                       {'points': [[0, 0], [40, 30]]}, {'prompt': ''}, {'image_sha256': 'wrong'}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                exp.validate(dict(recipe, **update), image, mask)
        with self.assertRaises(ValueError):
            exp.validate(recipe, image, Image.new('L', image.size))
        with self.assertRaises(ValueError):
            exp.validate(dict(recipe, config=dict(recipe['config'], inversion_strength=1.0)), image, mask)

    def test_validate_only_does_not_call_backend(self):
        with patch('src.dragdiffusion.backend.run_official') as backend, contextlib.redirect_stdout(io.StringIO()):
            main(['--edit', str(self.edit), '--validate-only'])
        backend.assert_not_called()

    def test_saved_four_files_and_comparison_pixels(self):
        def backend(recipe, image, mask, **kwargs):
            result = image.copy()
            result.putpixel((30, 30), (20, 40, 60))
            return result, {'upstream_commit': UPSTREAM_REVISION}
        folder = execute(self.edit, output=self.root/'out', backend=backend)
        self.assertEqual({p.name for p in folder.iterdir()}, {'result.png', 'comparison.png', 'edit.json', 'run.json'})
        original = exp.load_recipe(self.edit)[1]
        result = exp.load_image(folder/'result.png')
        with Image.open(folder/'comparison.png') as panel:
            self.assertEqual(panel.size, (original.width*3, original.height+28))
            np.testing.assert_array_equal(np.asarray(panel.crop((0, 28, original.width, panel.height))), original)
            np.testing.assert_array_equal(np.asarray(panel.crop((original.width, 28, original.width*2, panel.height))), result)
            difference = np.clip(np.abs(np.asarray(original).astype(np.int16)-np.asarray(result).astype(np.int16))*4, 0, 255)
            np.testing.assert_array_equal(np.asarray(panel.crop((original.width*2, 28, original.width*3, panel.height))), difference)
        metadata = exp.read_json(folder/'run.json')
        self.assertEqual(metadata['mode'], 'edit')
        self.assertIn('branch', metadata['source'])
        self.assertEqual(metadata['changed_pixels'], 1)
        with self.assertRaises(ValueError):
            execute(self.edit, output=folder, backend=backend)

    def test_reconstruction_mode_and_backend_failure(self):
        observed = []
        def backend(recipe, image, mask, **kwargs):
            observed.append(kwargs['reconstruct'])
            return image.copy(), {}
        folder = execute(self.edit, output=self.root/'control', reconstruct=True, backend=backend)
        self.assertEqual(observed, [True])
        self.assertEqual(exp.read_json(folder/'run.json')['changed_pixels'], 0)
        with self.assertRaises(RuntimeError):
            execute(self.edit, output=self.root/'failure', backend=lambda *a, **k: (_ for _ in ()).throw(RuntimeError('GPU')))
        self.assertFalse((self.root/'failure').exists())

    def test_branch_paths_and_training_cache_identity(self):
        slugs = []
        for branch in ['main', 'Drag', 'feature/a', 'feature-a', '../../escape']:
            with patch.object(exp, 'git_value', return_value=branch):
                slug = exp.branch_folder()
                self.assertNotIn('/', slug)
                self.assertNotIn('\\', slug)
                slugs.append(slug)
        self.assertEqual(len(set(slugs)), len(slugs))
        recipe = exp.read_json(self.edit)
        changed = copy.deepcopy(recipe)
        changed['points'][1] = [50, 40]
        changed['config']['n_pix_step'] = 40
        self.assertEqual(training_identity(recipe), training_identity(changed))
        changed['prompt'] = 'a different description'
        self.assertNotEqual(training_identity(recipe), training_identity(changed))

    def test_official_adapter_cache_and_reconstruction_contract(self):
        recipe, image, mask = exp.load_recipe(self.edit)
        upstream = self.root/'upstream'
        calls = []
        training_calls = []
        ui = types.ModuleType('utils.ui_utils')
        ui.__file__ = str(upstream/'utils/ui_utils.py')
        def train(*args, **kwargs):
            training_calls.append(args)
            self.assertTrue(callable(kwargs['progress'].tqdm))
            folder = Path(args[4]); folder.mkdir(parents=True)
            (folder/'pytorch_lora_weights.safetensors').write_bytes(b'test weights')
        def drag(*args, **kwargs):
            calls.append((args, kwargs))
            (Path(kwargs['save_dir'])/'upstream_plot.png').write_bytes(b'discarded')
            return args[0].copy()
        ui.train_lora_interface = train
        ui.run_drag = drag
        utils = types.ModuleType('utils')
        utils.__path__ = [str(upstream/'utils')]
        utils.__file__ = str(upstream/'utils/__init__.py')
        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda: 'simulated GPU')
        with patch('src.dragdiffusion.backend.check_upstream', return_value=upstream), \
             patch.dict('sys.modules', {'torch': torch, 'utils': utils, 'utils.ui_utils': ui}), \
             patch('importlib.metadata.version', return_value='test'):
            first, metadata = run_official(recipe, image, mask, cache=self.root/'cache')
            second, control = run_official(recipe, image, mask, cache=self.root/'cache', reconstruct=True)
        self.assertEqual(len(training_calls), 1)
        self.assertFalse(metadata['lora_reused'])
        self.assertTrue(control['lora_reused'])
        self.assertEqual(calls[0][0][4], recipe['points'])
        self.assertEqual(calls[0][0][8], recipe['config']['n_pix_step'])
        self.assertEqual(calls[1][0][8], 0)
        self.assertEqual(calls[1][0][4][0], calls[1][0][4][1])
        self.assertFalse(Path(calls[0][1]['save_dir']).exists())
        np.testing.assert_array_equal(first, image)
        np.testing.assert_array_equal(second, image)

    def test_interactive_selection_and_cancel(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with patch.object(plt, 'ginput', side_effect=[[(20, 20), (120, 20), (120, 100), (20, 100)],
                                                     [(60, 60)], [(70, 50)]]):
            points, mask = exp.select(self.image, 1)
        self.assertEqual(points, [[60, 60], [70, 50]])
        self.assertEqual(mask.getpixel((60, 60)), 255)
        with patch.object(plt, 'ginput', return_value=[]), self.assertRaises(ValueError):
            exp.select(self.image, 1)
        self.assertFalse(plt.get_fignums())

    def test_notebook_streams_stdout_stderr_and_reports_failure(self):
        from src.dragdiffusion.notebook_runner import run_command
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            run_command([sys.executable, '-u', '-c',
                         'import sys; print("stage one"); print("stage two", file=sys.stderr)'],
                        cwd=self.root, label='test')
            with self.assertRaisesRegex(RuntimeError, 'exit 3'):
                run_command([sys.executable, '-c', 'raise SystemExit(3)'], cwd=self.root, label='test')
        self.assertIn('stage one', output.getvalue())
        self.assertIn('stage two', output.getvalue())

    def test_notebook_runner_works_without_runner_file_in_uploaded_bundle(self):
        import ast
        notebook = exp.read_json(exp.ROOT/'src/dragdiffusion/dragdiffusion_colab.ipynb')
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if cell['cell_type'] == 'code' and 'def run_module(' in ''.join(cell['source']))
        # Execute the helper definitions alone: no setup or model downloads.
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        namespace = {}
        exec(compile(tree, '<notebook runner>', 'exec'), namespace)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            namespace['run_command']([sys.executable, '-c', 'print("old bundle works")'],
                                     cwd=self.root, label='test')
        self.assertIn('old bundle works', output.getvalue())

    def test_standalone_training_smoke_is_discarded_and_full_cache_is_reusable(self):
        from src.dragdiffusion.train_lora import train_recipe
        calls = []
        def trainer(*args):
            calls.append(args[5])
            self.assertTrue(callable(args[9].tqdm))
            folder = Path(args[4]); folder.mkdir()
            (folder/'pytorch_lora_weights.safetensors').write_bytes(b'fake weights')
        cache = self.root/'training-cache'
        with contextlib.redirect_stdout(io.StringIO()):
            smoke = train_recipe(self.edit, smoke_test=True, cache=cache, trainer=trainer, diagnostics_seconds=0)
            self.assertFalse(cache.exists())
            trained = train_recipe(self.edit, cache=cache, trainer=trainer, diagnostics_seconds=0)
            reused = train_recipe(self.edit, cache=cache, trainer=trainer, diagnostics_seconds=0)
        self.assertEqual(calls, [2, exp.DEFAULT_CONFIG['lora_steps']])
        self.assertTrue(smoke['smoke_test'])
        self.assertFalse(trained['smoke_test'])
        self.assertEqual(trained, reused)
        self.assertEqual(trained['key'], training_identity(exp.read_json(self.edit)))


if __name__ == '__main__':
    unittest.main()
