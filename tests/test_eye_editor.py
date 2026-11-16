import unittest
from dataclasses import replace

import numpy as np
from PIL import Image

from src.warping.eyes.deformation import warp_eyes
from src.warping.common.geometry import polygon_distance
from src.warping.eyes.parameters import EyeParameters, PRESETS
from src.warping.eyes.shapes import target_shape
from src.warping.eyes.landmarks import validate_eye


def example_eye(center=170, side=1):
    contour = np.array([[-20, 0], [-10, -5], [0, -8], [10, -5],
                        [20, 0], [10, 5], [0, 8], [-10, 5]], dtype=float)
    contour[:, 0] = center+side*contour[:, 0]; contour[:, 1] += 60
    return {'contour': contour.tolist(), 'iris_center': [center, 60], 'iris_radius': 6.}


class EyeEditorTests(unittest.TestCase):
    def setUp(self):
        self.eyes = {'image-left': example_eye(70, -1), 'image-right': example_eye()}
        self.pixels = np.random.default_rng(5).integers(0, 256, (120, 240, 3), dtype=np.uint8)
        self.image = Image.fromarray(self.pixels)

    def test_neutral_exact_and_no_active_pixels(self):
        result, mask, metrics = warp_eyes(self.image, self.eyes, {n: EyeParameters() for n in self.eyes})
        np.testing.assert_array_equal(result, self.pixels)
        self.assertFalse(np.asarray(mask).any())
        self.assertEqual(metrics['motion_scale'], 1)

    def test_positive_tilt_is_anatomically_mirrored(self):
        for eye in self.eyes.values():
            target, _, _ = target_shape(eye, EyeParameters(tilt_deg=8))
            self.assertLess(target[4, 1], target[0, 1])
        right, _, _ = target_shape(self.eyes['image-right'], EyeParameters(tilt_deg=8))
        left, _, _ = target_shape(self.eyes['image-left'], EyeParameters(tilt_deg=8))
        np.testing.assert_allclose(left[:, 1], right[:, 1])
        np.testing.assert_allclose(240-left[:, 0], right[:, 0])

    def test_shape_controls_act_on_correct_lid(self):
        eye = self.eyes['image-right']; source = np.asarray(eye['contour'])
        target, _, _ = target_shape(eye, EyeParameters(upper_lid=1.2))
        self.assertTrue((target[1:4, 1] < source[1:4, 1]).all())
        np.testing.assert_array_equal(target[5:8], source[5:8])
        target, _, _ = target_shape(eye, EyeParameters(lower_curve=.02))
        self.assertTrue((target[5:8, 1] < source[5:8, 1]).all())

    def test_translation_and_iris_follow(self):
        eye = self.eyes['image-right']
        target, iris, scale = target_shape(eye, EyeParameters(shift_x=3, shift_y=-2))
        np.testing.assert_allclose(target, np.asarray(eye['contour'])+[3, -2])
        np.testing.assert_allclose(iris, [173, 58])
        result, _, metrics = warp_eyes(self.image, self.eyes, {'image-right': EyeParameters(shift_x=2)})
        effective = metrics['effective_geometry']['image-right']['iris_center']
        self.assertGreater(effective[0], 170)
        self.assertGreater(metrics['iris_core']['image-right']['protected_core_pixels'], 0)

    def test_unselected_eye_and_fixed_iris_are_preserved(self):
        result, mask, metrics = warp_eyes(self.image, self.eyes,
                                        {'image-right': EyeParameters(tilt_deg=5, iris_mode='fixed')})
        result = np.asarray(result)
        yy, xx = np.mgrid[:120, :240]
        untouched = polygon_distance(xx, yy, np.asarray(self.eyes['image-left']['contour'])) >= 0
        np.testing.assert_array_equal(result[untouched], self.pixels[untouched])
        np.testing.assert_array_equal(result[np.asarray(mask)==0], self.pixels[np.asarray(mask)==0])
        self.assertTrue(metrics['iris_core']['image-right']['identical_at_same_coordinates'])
        self.assertGreater(metrics['changed_pixels'], 0)
        self.assertGreaterEqual(metrics['min_inverse_stretch'], .5)

    def test_both_eyes_fit_in_one_map(self):
        result, _, metrics = warp_eyes(self.image, self.eyes,
                                      {n: EyeParameters(tilt_deg=6, width=1.05) for n in self.eyes})
        self.assertEqual(set(metrics['effective_geometry']), set(self.eyes))
        for name, effective in metrics['effective_geometry'].items():
            target = np.asarray(effective['target_contour'])
            self.assertLess(target[4, 1], target[0, 1])

    def test_presets_are_valid_and_opening_changes_height(self):
        for preset in PRESETS.values():
            EyeParameters(**preset)
        target, _, _ = target_shape(self.eyes['image-right'], EyeParameters(opening=1.2))
        self.assertAlmostEqual(np.ptp(target[:, 1]), 19.2)

    def test_invalid_parameters_and_annotations_rejected(self):
        for parameters in ({'width': 0}, {'tilt_deg': float('nan')},
                           {'iris_mode': 'fixed', 'gaze_x': 2}):
            with self.assertRaises(ValueError):
                EyeParameters(**parameters)
        eye = dict(self.eyes['image-right'], iris_radius=-2)
        with self.assertRaises(ValueError):
            validate_eye(eye, self.image.size)

    def test_strict_rejects_crossed_target(self):
        target = np.array(self.eyes['image-right']['contour'])
        target[2, 1] = 80
        with self.assertRaises(ValueError):
            warp_eyes(self.image, self.eyes, {'image-right': EyeParameters()},
                      target_contours={'image-right': target.tolist()}, auto_limit=False)

    def test_repeated_calls_from_original_are_deterministic(self):
        edits = {'image-right': EyeParameters(width=1.05)}
        first, _, _ = warp_eyes(self.image, self.eyes, edits)
        second, _, _ = warp_eyes(self.image, self.eyes, edits)
        np.testing.assert_array_equal(first, second)

    def test_form_controls_reach_visible_geometry(self):
        # Regression: width/opening used to be attenuated by the envelope and
        # limiter until almost no contour motion remained.
        for key, value, metric in [('width', 1.3, 'measured_width_ratio'),
                                   ('opening', 1.4, 'measured_opening_ratio')]:
            with self.subTest(control=key):
                result, _, metrics = warp_eyes(self.image, self.eyes,
                    {'image-right': EyeParameters(**{key: value}, iris_mode='free')})
                actual = metrics['effective_geometry']['image-right'][metric]
                self.assertGreaterEqual(actual, 1.2)
                self.assertGreater(metrics['changed_pixels'], 100)


if __name__ == '__main__':
    unittest.main()
