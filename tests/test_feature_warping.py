import unittest
import numpy as np
from PIL import Image

from src.warping.common.deformation import warp_regions
from src.warping.common.geometry import polygon_distance
from src.warping.common.model import validate_region
from src.warping.nose.model import SPEC as NOSE
from src.warping.lips.model import SPEC as LIPS
from src.warping.ears.model import SPEC as EARS


def sample_regions():
    nose = {'points': [[100, 30], [90, 50], [110, 50], [92, 85], [100, 90], [108, 85],
                       [78, 100], [122, 100], [90, 103], [110, 103], [100, 113]]}
    lips = {'points': [[60, 100], [75, 94], [90, 86], [100, 90], [110, 86], [125, 94],
                       [140, 100], [125, 110], [100, 116], [75, 110], [100, 98], [100, 103]]}
    left = {'points': [[42, 42], [28, 50], [23, 75], [27, 98], [38, 113], [48, 105], [47, 80], [50, 50]]}
    right = {'points': [[240-x, y] for x, y in left['points']]}
    return [(NOSE, {'nose': nose}), (LIPS, {'lips': lips}), (EARS, {'image-left': left, 'image-right': right})]


class FeatureWarpingTests(unittest.TestCase):
    def setUp(self):
        self.pixels = np.random.default_rng(42).integers(0, 256, (160, 240, 3), dtype=np.uint8)
        self.image = Image.fromarray(self.pixels)

    def test_neutral_is_exact_for_all_features(self):
        for spec, regions in sample_regions():
            with self.subTest(feature=spec.key):
                result, mask, metrics = warp_regions(self.image, regions, {n: spec.parameter_type() for n in regions}, spec)
                np.testing.assert_array_equal(result, self.pixels)
                self.assertFalse(np.asarray(mask).any())
                self.assertEqual(metrics['changed_pixels'], 0)

    def test_sparse_search_still_checks_full_field_and_preserves_protected_pixels(self):
        spec,regions=sample_regions()[0]
        polygon=np.array([[45.,60.],[65.,60.],[65.,85.],[45.,85.]])
        regions['nose']['protected_polygons']=[polygon.tolist()]
        phases=[]
        result,mask,metrics=warp_regions(self.image,regions,{'nose':spec.parameter_type(width=1.15)},
            spec,fit_grid_step=4,progress=phases.append)
        y,x=np.mgrid[:160,:240];protected=polygon_distance(x,y,polygon)>=0
        np.testing.assert_array_equal(np.asarray(result)[protected],self.pixels[protected])
        np.testing.assert_array_equal(np.asarray(result)[np.asarray(mask)==0],self.pixels[np.asarray(mask)==0])
        self.assertTrue(metrics['full_resolution_verified'])
        self.assertGreater(metrics['changed_pixels'],0)
        self.assertGreaterEqual(metrics['min_inverse_jacobian_determinant'],.35)
        self.assertGreaterEqual(metrics['min_inverse_stretch'],.5)
        self.assertLessEqual(metrics['max_inverse_stretch'],2.)
        self.assertTrue(any('volle Auflösung' in phase for phase in phases))

    def test_every_control_changes_the_target(self):
        for spec, regions in sample_regions():
            name, region = next(iter(regions.items()))
            source = np.asarray(region['points'])
            for control in spec.parameter_type.CONTROLS:
                with self.subTest(feature=spec.key, control=control.name):
                    default = getattr(spec.parameter_type(), control.name)
                    value = 1.15 if default == 1 else (2 if control.unit == 'px' else (5 if control.name == 'tilt_deg' else .04))
                    p = spec.parameter_type(**{control.name: value})
                    target = spec.transform(region, p, name)
                    self.assertGreater(np.linalg.norm(target-source), .1)

    def test_presets_render_and_preserve_outside_pixels(self):
        for spec, regions in sample_regions():
            for name, values in spec.presets.items():
                with self.subTest(feature=spec.key, preset=name):
                    edits = {n: spec.parameter_type(**values) for n in regions}
                    result, mask, metrics = warp_regions(self.image, regions, edits, spec)
                    np.testing.assert_array_equal(np.asarray(result)[np.asarray(mask)==0], self.pixels[np.asarray(mask)==0])
                    self.assertGreaterEqual(metrics['min_inverse_stretch'], .5)
                    if name != 'neutral':
                        self.assertGreater(metrics['changed_pixels'], 50)

    def test_ear_protrusion_is_mirrored_and_unselected_ear_fixed(self):
        spec, regions = sample_regions()[2]
        for name, region in regions.items():
            p = spec.parameter_type(protrusion=.15)
            target = spec.transform(region, p, name)
            shift = target[2, 0]-region['points'][2][0]
            self.assertLess(shift, 0) if name == 'image-left' else self.assertGreater(shift, 0)
        result, _, _ = warp_regions(self.image, regions, {'image-left': spec.parameter_type(width=1.2)}, spec)
        y, x = np.mgrid[:160, :240]
        fixed = polygon_distance(x, y, np.asarray(regions['image-right']['points'])) >= 0
        np.testing.assert_array_equal(np.asarray(result)[fixed], self.pixels[fixed])

    def test_closed_mouth_does_not_silently_ignore_opening(self):
        spec, regions = sample_regions()[1]
        region = dict(regions['lips'], points=[p[:] for p in regions['lips']['points']])
        region['points'][11] = region['points'][10][:]
        with self.assertRaisesRegex(ValueError, 'Mundspalt'):
            warp_regions(self.image, {'lips': region}, {'lips': spec.parameter_type(opening=1.2)}, spec)

    def test_invalid_annotations_and_parameters_rejected(self):
        for spec, regions in sample_regions():
            name, region = next(iter(regions.items()))
            with self.subTest(feature=spec.key):
                with self.assertRaises(ValueError):
                    spec.parameter_type(width=float('nan'))
                with self.assertRaises(ValueError):
                    validate_region({'points': [[0, 0]]}, spec, self.image.size)
                target = np.asarray(region['points'], dtype=float)+1000
                with self.assertRaises(ValueError):
                    warp_regions(self.image, regions, {name: spec.parameter_type()}, spec,
                                 target_points={name: target.tolist()}, auto_limit=False)


if __name__ == '__main__':
    unittest.main()
