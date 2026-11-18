"""Exercise real widget callbacks without opening a desktop window."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import numpy as np
from PIL import Image

from src.warping.eyes.parameters import EyeParameters
from src.warping.eyes.preview import tune
from src.warping.eyes.deformation import warp_eyes


class EyePreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (100, 180, 3), dtype=np.uint8))
        self.eyes = {'image-right': {'contour': [[60, 50], [70, 44], [80, 42], [90, 44],
                                                [100, 50], [90, 56], [80, 58], [70, 56]],
                                     'iris_center': [80, 50], 'iris_radius': 6.}}
        self.sliders, self.buttons, self.radios = [], [], []

    def run_ui(self, interact, **kwargs):
        slider_type, button_type, radio_type = widgets.Slider, widgets.Button, widgets.RadioButtons
        def capture(factory, collection):
            def create(*args, **kwargs):
                value = factory(*args, **kwargs); collection.append(value); return value
            return create
        with patch.object(widgets, 'Slider', side_effect=capture(slider_type, self.sliders)), \
             patch.object(widgets, 'Button', side_effect=capture(button_type, self.buttons)), \
             patch.object(widgets, 'RadioButtons', side_effect=capture(radio_type, self.radios)), \
             patch.object(plt, 'show', side_effect=interact):
            return tune(self.image, self.eyes, {'image-right': EyeParameters()}, **kwargs)

    def tearDown(self):
        plt.close('all')

    def test_clean_original_and_batched_slider_changes(self):
        def interact():
            figure = plt.gcf()
            self.assertEqual(len(figure.axes[0].images), 1)
            np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), np.asarray(self.image))
            self.assertIn('Geometrie', figure.axes[1].get_title())
            for value in (1.05, 1.1, 1.2, 1.3):
                self.sliders[1].set_val(value)
            self.assertEqual(renderer.call_count, 1)
            self.buttons[0]._observers.process('clicked', None)
        with patch('src.warping.eyes.preview.warp_eyes', wraps=warp_eyes) as renderer:
            result = self.run_ui(interact)
            self.assertEqual(renderer.call_count, 2)
        self.assertEqual(result['image-right'].width, 1.3)
        self.assertEqual(result['image-right'].iris_mode, 'free')

    def test_iris_slider_selects_follow_and_fixed_mode_disables_it(self):
        def interact():
            self.radios[1].set_active(2)
            self.assertFalse(self.sliders[12].active)
            self.radios[1].set_active(0)
            self.assertTrue(self.sliders[12].active)
            self.sliders[12].set_val(1.1)
            self.assertEqual(self.radios[1].value_selected, 'Mitführen (Iris)')
            self.buttons[0]._observers.process('clicked', None)
        result = self.run_ui(interact)
        self.assertEqual(result['image-right'].iris_mode, 'follow')
        self.assertEqual(result['image-right'].iris_scale, 1.1)

    def test_explicit_protection_and_cancellation(self):
        def accept():
            self.buttons[0]._observers.process('clicked', None)
        result = self.run_ui(accept, initial_iris_mode='fixed')
        self.assertEqual(result['image-right'].iris_mode, 'fixed')
        with self.assertRaises(ValueError):
            self.run_ui(lambda: plt.close('all'))


if __name__ == '__main__':
    unittest.main()
