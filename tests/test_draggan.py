import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.dragdiffusion.experiment import read_json
from src.draggan.prepare import prepare, load_recipe, validate
from src.draggan.prepare_colab_bundle import bundle
from src.draggan import backend
from src.draggan.run_experiment import execute
from src.draggan.progress import run_command, report, PREFIX


class DragGANTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = Image.fromarray(np.random.default_rng(2).integers(0, 256, (128, 128, 3), dtype=np.uint8))
        self.image.save(self.root/'original.png')
        mask = Image.new('L', self.image.size); mask.paste(255, (20, 20, 110, 110)); mask.save(self.root/'mask.png')
        self.edit = prepare(self.root/'original.png', output=self.root/'input', resolution=64,
                            selection=[[60, 60], [70, 50]], mask_path=self.root/'mask.png',
                            config={'inversion_steps': 4, 'checkpoint_every': 1, 'drag_steps': 3})

    def test_portable_input_and_bundle(self):
        recipe, image, mask = load_recipe(self.edit)
        self.assertEqual(recipe['points'], [[30, 30], [35, 25]])
        self.assertEqual(image.size, (64, 64))
        output = bundle(self.edit, self.root/'bundle.zip')
        with ZipFile(output) as archive:
            self.assertIn('src/draggan/progress.py', archive.namelist())
            self.assertNotIn('src/dragdiffusion/backend.py', archive.namelist())
            archive.extractall(self.root/'remote')
        load_recipe(self.root/'remote/input/edit.json')
        with self.assertRaises(ValueError):
            bundle(self.edit, output)

    def test_validation_and_cancel_leave_no_attempt(self):
        recipe, image, mask = load_recipe(self.edit)
        for changes in [{'points': [[0, 0], [30, 30]]}, {'points': [[30, 30]]},
                        {'image_sha256': 'wrong'}, {'config': dict(recipe['config'], drag_steps=0)}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(dict(recipe, **changes), image, mask)
        with patch('src.draggan.prepare.select', side_effect=ValueError('cancelled')), self.assertRaises(ValueError):
            prepare(self.root/'original.png', output=self.root/'cancelled')
        self.assertFalse((self.root/'cancelled').exists())

    def test_compact_result_and_watermark_metrics(self):
        recipe, original, mask = load_recipe(self.edit)
        fake = types.SimpleNamespace(drag=lambda *a, **k: (original.copy(), {'complete': True}))
        output = execute('drag', self.edit, model=self.root/'model', state=self.root/'state',
                         output=self.root/'result', backend=fake)
        self.assertEqual({p.name for p in output.iterdir()}, {'result.png', 'comparison.png', 'edit.json', 'run.json'})
        with Image.open(output/'result.png') as marked:
            self.assertFalse(np.array_equal(original, marked))
        metadata = read_json(output/'run.json')
        self.assertEqual(metadata['mean_absolute_difference'], 0)
        with Image.open(output/'comparison.png') as panel:
            self.assertEqual(panel.size, (original.width*3, original.height+28))
            # Difference is measured before watermarking, so a neutral result stays black.
            self.assertFalse(np.asarray(panel.crop((original.width*2, 28, original.width*3, panel.height))).any())
        with self.assertRaises(ValueError):
            execute('drag', self.edit, model='unused', state='unused', output=output, backend=fake)

    def test_pause_does_not_create_finished_result(self):
        recipe, original, mask = load_recipe(self.edit)
        fake = types.SimpleNamespace(invert=lambda *a, **k: (original, {'complete': False}))
        execute('invert', self.edit, model='unused', vgg='unused', state=self.root/'state',
                output=self.root/'out', stop_after=1, backend=fake)
        self.assertFalse((self.root/'out').exists())

    def test_inversion_identity_changes_only_for_reconstruction_inputs(self):
        recipe, _, _ = load_recipe(self.edit)
        changed = copy.deepcopy(recipe); changed['points'][1] = [40, 40]; changed['config']['drag_steps'] += 1
        self.assertEqual(backend.inversion_identity(recipe, 'model', 'vgg'), backend.inversion_identity(changed, 'model', 'vgg'))
        changed['config']['inversion_lr'] *= 2
        self.assertNotEqual(backend.inversion_identity(recipe, 'model', 'vgg'), backend.inversion_identity(changed, 'model', 'vgg'))

    def test_progress_stream_and_failure(self):
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(io.StringIO()):
            report('test', 1, 3, loss=0.5)
            event = PREFIX + json.dumps({'stage': 'test', 'step': 1, 'total': 3})
            run_command([sys.executable, '-c', f'print({event!r}); print("visible output")'], self.root, 'test')
            with self.assertRaisesRegex(RuntimeError, 'Exit 2'):
                run_command([sys.executable, '-c', 'raise SystemExit(2)'], self.root, 'test')
        self.assertIn('visible output', captured.getvalue())

    def test_actual_optimizer_checkpoint_resume_matches_uninterrupted_cpu_run(self):
        # Test real autograd and Adam persistence with a tiny differentiable generator,
        # not a pretrained model. No downloads or GPU are required.
        import torch
        class Generator(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.num_ws = 4
                self.mapping = torch.nn.Module(); self.mapping.register_buffer('w_avg', torch.zeros(8))
            def synthesis(self, w, **kwargs):
                return torch.tanh(w.mean()).reshape(1, 1, 1, 1).expand(1, 3, 64, 64)
        class Detector(torch.nn.Module):
            def forward(self, pixels, **kwargs):
                return pixels.mean(dim=(2, 3))/255
        generator = Generator()
        @contextlib.contextmanager
        def runtime(*args):
            yield torch, types.SimpleNamespace(_device=torch.device('cpu'))
        recipe, image, mask = load_recipe(self.edit)
        (self.root/'vgg.pt').write_bytes(b'not a real weight file')
        with patch.object(backend, 'runtime', runtime), \
             patch.object(backend, 'load_generator', return_value=(generator, 'model-hash')), \
             patch.object(torch.jit, 'load', return_value=Detector()), contextlib.redirect_stdout(io.StringIO()):
            partial, metadata = backend.invert(recipe, image, self.root/'split', 'unused', self.root/'vgg.pt', stop_after=2)
            self.assertFalse(metadata['complete'])
            self.assertEqual(metadata['steps_completed'], 2)
            resumed, metadata = backend.invert(recipe, image, self.root/'split', 'unused', self.root/'vgg.pt', resume=True)
            full, _ = backend.invert(recipe, image, self.root/'full', 'unused', self.root/'vgg.pt')
            wrong = copy.deepcopy(recipe); wrong['config']['inversion_lr'] = 0.2
            with self.assertRaisesRegex(ValueError, 'Checkpoint gehört'):
                backend.invert(wrong, image, self.root/'split', 'unused', self.root/'vgg.pt', resume=True)
        self.assertTrue(metadata['complete'])
        np.testing.assert_array_equal(resumed, full)
        a = torch.load(self.root/'split/checkpoint.pt', weights_only=True)
        b = torch.load(self.root/'full/checkpoint.pt', weights_only=True)
        torch.testing.assert_close(a['w'], b['w'], rtol=0, atol=0)
        self.assertEqual(a['step'], 4)

    def test_renderer_coordinate_order_protection_mask_and_early_stop(self):
        import torch
        recipe, image, mask = load_recipe(self.edit)
        state = self.root/'state'; state.mkdir()
        identity = backend.inversion_identity(recipe, 'model', 'vgg')
        from src.dragdiffusion.experiment import write_json, fingerprint
        write_json(state/'inversion.json', {'complete': True, 'image_sha256': fingerprint(image),
                   'model_sha256': 'model', 'vgg_sha256': 'vgg', 'identity': identity,
                   'steps_completed': 4, 'upstream_commit': backend.REVISION})
        torch.save({'identity': identity, 'step': 4, 'w': torch.zeros(1, 4, 8)}, state/'checkpoint.pt')
        class Renderer:
            _device = torch.device('cpu')
            G = torch.nn.Identity()
            def init_network(self, result, **kwargs):
                self.init = kwargs
            def _render_drag_impl(self, result, **kwargs):
                if kwargs.get('is_drag'):
                    self.observed = kwargs
                    kwargs['points'][:] = [list(p) for p in kwargs['targets']]
                    result.stop = True
                result.image = image.copy()
        renderer = Renderer()
        @contextlib.contextmanager
        def runtime(*args):
            yield torch, renderer
        with patch.object(backend, 'runtime', runtime), \
             patch.object(backend, 'load_generator', return_value=(renderer.G, 'model')), \
             patch.dict('sys.modules', {'dnnlib': types.SimpleNamespace(EasyDict=types.SimpleNamespace)}), \
             contextlib.redirect_stdout(io.StringIO()):
            result, metadata = backend.drag(recipe, image, mask, state, 'stylegan2.pkl')
        self.assertEqual(renderer.observed['targets'], [[25, 35]])
        np.testing.assert_array_equal(renderer.observed['mask'].numpy(), np.asarray(mask) == 0)
        self.assertEqual(metadata['tracker_max_distance_px'], 0)
        self.assertTrue(metadata['stopped_by_tracker'])
        self.assertEqual(metadata['drag_steps_completed'], 1)


if __name__ == '__main__':
    unittest.main()
