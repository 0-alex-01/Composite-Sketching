import unittest

import numpy as np
from PIL import Image

from src.warping.eyes.geometry import warp_eye
from src.warping.common.numerics import resample, smootherstep


class WarpingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.pixels = rng.integers(0, 256, (100, 140, 3), dtype=np.uint8)
        self.image = Image.fromarray(self.pixels)
        self.points = dict(outer_corner=[40, 50], inner_corner=[85, 50],
                           iris_center=[65, 50], iris_radius=7, support_radius=24)

    def test_zero_motion_is_exact(self):
        result, mask, metrics = warp_eye(self.image, self.points, shift_y=0)
        np.testing.assert_array_equal(np.asarray(result), self.pixels)
        self.assertFalse(np.asarray(mask).any())

    def test_corner_reaches_destination_and_iris_is_protected(self):
        result, mask, metrics = warp_eye(self.image, self.points, shift_y=-3)
        result = np.asarray(result)
        np.testing.assert_array_equal(result[47, 40], self.pixels[50, 40])
        np.testing.assert_array_equal(result[50, 85], self.pixels[50, 85])
        y, x = np.ogrid[:100, :140]
        iris = (x-65)**2+(y-50)**2 <= 7**2
        np.testing.assert_array_equal(result[iris], self.pixels[iris])
        np.testing.assert_array_equal(result[np.asarray(mask)==0], self.pixels[np.asarray(mask)==0])
        self.assertGreater(metrics['changed_pixels'], 0)
        self.assertGreater(metrics['min_inverse_jacobian_determinant'], .25)

    def test_excessive_motion_and_bad_points_rejected(self):
        with self.assertRaises(ValueError):
            warp_eye(self.image, self.points, shift_y=-20)
        with self.assertRaises(ValueError):
            warp_eye(self.image, dict(self.points, outer_corner=[-1, 20]))
        with self.assertRaises(ValueError):
            warp_eye(self.image, dict(self.points, iris_radius=30))

    def test_diagonal_motion_and_protection(self):
        result, mask, metrics = warp_eye(self.image, self.points, shift_x=-2, shift_y=2)
        self.assertEqual(metrics['effective_shift'], [-2, 2])
        np.testing.assert_array_equal(np.asarray(result)[52, 38], self.pixels[50, 40])
        self.assertTrue(metrics['iris_pixels_identical'])
        self.assertTrue(metrics['outside_support_identical'])

    def test_strong_motion_is_limited_by_stretch(self):
        _, _, metrics = warp_eye(self.image, self.points, shift_y=-10)
        self.assertLess(metrics['motion_scale'], 1)
        self.assertGreaterEqual(metrics['min_inverse_stretch'], .55)
        self.assertLessEqual(metrics['max_inverse_stretch'], 1.8)
        self.assertTrue(metrics['iris_pixels_identical'])

    def test_cubic_sampler_preserves_integer_pixels_and_linear_ramp(self):
        x, y = np.meshgrid(np.arange(4, 10), np.arange(4, 10))
        np.testing.assert_array_equal(resample(self.pixels, x, y), self.pixels[4:10, 4:10])
        ramp = np.broadcast_to(np.arange(140, dtype=np.uint8)[None, :, None], (100, 140, 3))
        np.testing.assert_array_equal(resample(ramp, x+.25, y+.25), ramp[4:10, 4:10])

    def test_c2_transition_has_flat_endpoints(self):
        epsilon = 1e-4
        self.assertLess(float(smootherstep(epsilon)), 1e-10)
        self.assertLess(float(1-smootherstep(1-epsilon)), 1e-10)

    def test_legacy_is_still_available(self):
        _, _, metrics = warp_eye(self.image, self.points, shift_y=-3, method='legacy')
        self.assertEqual(metrics['method'], 'legacy_bilinear')


if __name__ == '__main__':
    unittest.main()
