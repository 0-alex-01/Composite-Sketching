"""Feature CLIs and actual GUI callbacks, exercised without desktop windows."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import numpy as np
from PIL import Image

from src.warping.common.editor import run, fingerprint
from src.warping.common.preview import tune
from src.warping.common.deformation import warp_regions
from test_feature_warping import sample_regions


class FeatureEditorTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.default_rng(8).integers(0, 256, (160, 240, 3), dtype=np.uint8))

    def tearDown(self):
        plt.close('all')

    def test_all_feature_preview_callbacks_and_clean_original(self):
        slider_type, button_type = widgets.Slider, widgets.Button
        for spec, regions in sample_regions():
            with self.subTest(feature=spec.key):
                sliders, buttons = [], []
                def slider(*args, **kwargs):
                    value = slider_type(*args, **kwargs); sliders.append(value); return value
                def button(*args, **kwargs):
                    value = button_type(*args, **kwargs); buttons.append(value); return value
                def interact():
                    np.testing.assert_array_equal(plt.gcf().axes[0].images[0].get_array(), np.asarray(self.image))
                    self.assertIn('Geometrie', plt.gcf().axes[1].get_title())
                    for value in (1.05, 1.1, 1.2):
                        sliders[0].set_val(value)
                    self.assertEqual(renderer.call_count, 1)
                    buttons[0]._observers.process('clicked', None)
                with patch.object(widgets, 'Slider', side_effect=slider), \
                     patch.object(widgets, 'Button', side_effect=button), \
                     patch.object(plt, 'show', side_effect=interact), \
                     patch('src.warping.common.preview.warp_regions', wraps=warp_regions) as renderer:
                    annotations, result = tune(self.image, regions, {n: spec.parameter_type() for n in regions}, spec)
                self.assertEqual(renderer.call_count, 2)
                key = spec.parameter_type.CONTROLS[0].name
                self.assertTrue(all(getattr(p, key) == 1.2 for p in result.values()))

    def test_cli_save_and_replay_for_each_feature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image_path = root/'input.png'; self.image.save(image_path)
            for spec, regions in sample_regions():
                with self.subTest(feature=spec.key):
                    recipe = {'schema_version': 1, 'feature': spec.key, 'image_size': list(self.image.size),
                              'image_sha256': fingerprint(self.image), 'regions': regions,
                              'edits': {n: spec.parameter_type().to_dict() for n in regions}}
                    recipe_path = root/f'{spec.key}.json'; recipe_path.write_text(json.dumps(recipe), encoding='utf-8')
                    output = root/spec.key
                    command = ['editor', '--image', str(image_path), '--edit', str(recipe_path), '--width', '1.15', '--output', str(output)]
                    with patch.object(sys, 'argv', command), contextlib.redirect_stdout(io.StringIO()):
                        run(spec)
                    saved = next(output.rglob('edit.json'))
                    first = np.array(Image.open(saved.parent/'result.png'))
                    command = ['editor', '--image', str(image_path), '--edit', str(saved), '--output', str(root/(spec.key+'_replay'))]
                    with patch.object(sys, 'argv', command), contextlib.redirect_stdout(io.StringIO()):
                        run(spec)
                    replay = next((root/(spec.key+'_replay')).rglob('result.png'))
                    np.testing.assert_array_equal(first, np.asarray(Image.open(replay)))
                    self.assertEqual({p.name for p in saved.parent.iterdir()},
                                     {'original.png', 'result.png', 'comparison.png', 'edit.json', 'run.json'})
                    self.assertIn('source', json.loads((saved.parent/'run.json').read_text()))
                    self.assertFalse(np.array_equal(first, np.asarray(self.image)))

    def test_cli_rejects_wrong_original_before_writing(self):
        spec, regions = sample_regions()[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image_path = root/'image.png'; self.image.save(image_path)
            recipe = {'schema_version': 1, 'feature': spec.key, 'image_size': list(self.image.size),
                      'image_sha256': 'wrong', 'regions': regions, 'edits': {}}
            path = root/'recipe.json'; path.write_text(json.dumps(recipe), encoding='utf-8')
            command = ['editor', '--image', str(image_path), '--edit', str(path), '--output', str(root/'output')]
            with patch.object(sys, 'argv', command), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run(spec)
            self.assertFalse((root/'output').exists())


if __name__ == '__main__':
    unittest.main()
