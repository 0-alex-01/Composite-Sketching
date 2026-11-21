"""Regression tests for competing region constraints and combined controls."""
import unittest

import numpy as np
from PIL import Image

from src.warping.common.limiting import fit_strengths, stationary_ring, support_radii
from src.warping.common.deformation import warp_regions
from src.warping.eyes.deformation import warp_eyes
from src.warping.eyes.parameters import EyeParameters
from src.warping.eyebrows.model import SPEC as BROWS
from test_eye_editor import example_eye
from test_segment_warping import segment_samples


class CombinedWarpingTests(unittest.TestCase):
    def test_limiter_recovers_skipped_strength_and_restores_easy_region(self):
        def build(scales):
            # Deliberately produce the old coarse 100% -> 20% jump.
            allowed = scales['image-right'] <= .34
            return (allowed, -.9 if not allowed else .8, .6, 1.5, dict(scales))
        result, scales, _ = fit_strengths(build, ['image-left','image-right'], auto_limit=True,
                                          distortion_indices=(1,2,3))
        self.assertEqual(scales['image-left'],1)
        self.assertGreater(scales['image-right'],.30)
        self.assertLessEqual(scales['image-right'],.34)
        self.assertTrue(result[0])
        self.assertEqual(result[4],scales)

    def test_strict_mode_never_attenuates(self):
        with self.assertRaises(ValueError):
            fit_strengths(lambda scales: None, ['eye'], auto_limit=False, distortion_indices=(1,2,3))
        with self.assertRaisesRegex(ValueError,'10%'):
            fit_strengths(lambda s: (s['eye'] <= .05, .8, .6, 1.5), ['eye'],
                          auto_limit=True, distortion_indices=(1,2,3))

    def test_overlapping_supports_have_no_internal_stationary_ring(self):
        supports = [(np.array([100.,100.]),np.array([80.,60.])),
                    (np.array([190.,100.]),np.array([80.,60.]))]
        ring = stationary_ring(supports,(300,220))
        self.assertGreater(len(ring),0)
        self.assertLess(len(ring),40)
        for center,radii in supports:
            self.assertTrue((np.linalg.norm((ring-center)/radii,axis=1) >= .9).all())

    def test_moving_handles_stay_in_flat_support_interior(self):
        source = np.array([[80.,90.],[120.,110.]])
        target = source+[15.,-20.]
        center = np.array([100.,100.])
        radii = support_radii(source,target,center,np.array([40.,25.]))
        self.assertTrue((np.linalg.norm((target-center)/radii,axis=1) <= .55+1e-12).all())

    def test_brow_thickness_keeps_centerline_and_arch_unchanged(self):
        _,regions = next((spec,regions) for spec,regions in segment_samples() if spec.key=='eyebrows')
        region = regions['image-left']; source=np.asarray(region['points'])
        target = BROWS.transform(region,BROWS.parameter_type(height=1.2),'image-left')
        inner=(source[0]+source[7])/2; outer=(source[3]+source[4])/2
        axis=(outer-inner)/np.linalg.norm(outer-inner)
        normal=np.array([axis[1],-axis[0]])
        for a,b in [(0,7),(1,6),(2,5),(3,4)]:
            np.testing.assert_allclose((target[a]+target[b])/2,(source[a]+source[b])/2)
            self.assertAlmostEqual((target[a]-target[b])@normal,1.2*((source[a]-source[b])@normal))

    def test_brow_lift_and_thickness_combine_without_cancelling(self):
        _,regions = next((spec,regions) for spec,regions in segment_samples() if spec.key=='eyebrows')
        region = regions['image-left']; source=np.asarray(region['points'])
        p = BROWS.parameter_type(height=1.15,arch=.03)
        target = BROWS.transform(region,p,'image-left')
        for a,b in [(1,6),(2,5)]:
            self.assertLess((target[a,1]+target[b,1])/2,(source[a,1]+source[b,1])/2)
            self.assertGreater(np.linalg.norm(target[a]-target[b]),np.linalg.norm(source[a]-source[b]))

    def test_easy_eye_is_not_limited_by_difficult_other_eye(self):
        eyes={'image-left':example_eye(70,-1),'image-right':example_eye(170)}
        image=Image.fromarray(np.random.default_rng(3).integers(0,256,(120,240,3),dtype=np.uint8))
        edits={'image-left':EyeParameters(opening=1.3,iris_mode='free'),
               'image-right':EyeParameters(opening=.4,upper_lid=.4,lower_lid=.4,iris_mode='free')}
        result,mask,m=warp_eyes(image,eyes,edits)
        self.assertGreaterEqual(m['region_motion_scales']['image-left'],.99)
        self.assertLess(m['region_motion_scales']['image-right'],.9)
        self.assertGreaterEqual(m['min_inverse_jacobian_determinant'],.35)
        self.assertGreaterEqual(m['min_inverse_stretch'],.5)
        self.assertLessEqual(m['max_inverse_stretch'],2)
        self.assertAlmostEqual(m['effective_geometry']['image-left']['measured_opening_ratio'],1.3,places=2)
        np.testing.assert_array_equal(np.asarray(result)[np.asarray(mask)==0],np.asarray(image)[np.asarray(mask)==0])

    def test_overlapping_brows_combined_keep_a_visible_effect(self):
        _,regions=next((spec,regions) for spec,regions in segment_samples() if spec.key=='eyebrows')
        for region in regions.values():
            region['support_scale']=1.5
        image=Image.fromarray(np.random.default_rng(3).integers(0,256,(280,300,3),dtype=np.uint8))
        edits={name:BROWS.parameter_type(width=1.15,height=1.15,arch=.025) for name in regions}
        _,_,m=warp_regions(image,regions,edits,BROWS)
        for name,actual in m['effective_geometry'].items():
            self.assertGreaterEqual(actual['motion_scale'],.6)
            self.assertGreater(actual['mean_landmark_motion_px'],2)
            self.assertIn('requested_target_points',actual)


if __name__=='__main__':
    unittest.main()
