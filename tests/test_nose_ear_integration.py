"""Regression checks for calibrated shortening, fixed lips and reviewed ears."""
from io import BytesIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import numpy as np
from PIL import Image, ImageDraw
from src.landmarks.mapping import nose_region, NOSE_INDICES
from src.llm_edit.catalog import CATALOG
from src.integrated_prototype.session import ExistingTools, IntegratedSession
from src.integrated_prototype.browser import BrowserWorkbench
from src.warping.common.deformation import warp_regions
from src.warping.common.geometry import polygon_distance
from src.warping.nose.model import SPEC
from tests.test_integrated_prototype import decision
from tests.test_feature_warping import sample_regions

class NoseEarTests(unittest.TestCase):
    def test_shortening_levels_and_pixel_exact_lip_protection(self):
        op = CATALOG['nose', 'height']
        self.assertEqual([round(op.value('decrease', level), 2) for level in
                          ('small', 'medium', 'strong')], [.96, .92, .88])
        points = np.full((478, 2), 100.)
        points[NOSE_INDICES] = sample_regions()[0][1]['nose']['points']
        points[98] = points[97]; points[327] = points[326]
        lip_ids = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
        angles = np.linspace(0, 2*np.pi, len(lip_ids), endpoint=False)
        points[lip_ids] = np.column_stack((100+25*np.cos(angles), 130+8*np.sin(angles)))
        region = nose_region(points)
        image = Image.fromarray(np.random.default_rng(42).integers(0,256,(160,240,3), dtype=np.uint8))
        y,x = np.mgrid[:160,:240]
        protected = polygon_distance(x,y,np.asarray(region['protected_polygons'][0])) >= 0
        for level in ('small','medium','strong'):
            with self.subTest(level=level):
                result, mask, metrics = warp_regions(image, {'nose':region},
                    {'nose':SPEC.parameter_type(height=op.value('decrease',level))}, SPEC)
                np.testing.assert_array_equal(np.asarray(result)[protected],np.asarray(image)[protected])
                self.assertGreater(metrics['changed_pixels'],0)

    def tools(self):
        labels = Image.new('L',(240,160))
        draw = ImageDraw.Draw(labels)
        draw.ellipse((18,35,48,115), fill=1)
        draw.ellipse((192,35,222,115), fill=2)
        segmenter = Mock()
        segmenter.parser.label_names = ('background','lr','rr')
        segmenter.segment.return_value = np.asarray(labels)
        masks = Mock(); masks.get_segmenter.return_value = segmenter
        from tests.test_mediapipe_landmarks import synthetic_mesh
        points = synthetic_mesh() * [0.8, 0.55]
        return ExistingTools(masks=masks, detect=lambda image: {'pixel_xy':points.tolist()})

    def test_ears_review_real_execution_and_missing_side(self):
        with TemporaryDirectory() as tmp:
            session = IntegratedSession(tmp, tools=self.tools())
            image = Image.fromarray(np.random.default_rng(5).integers(0,256,(160,240,3),dtype=np.uint8))
            content = BytesIO(); image.save(content, format='PNG'); session.load(content.getvalue())
            ui = BrowserWorkbench(session=session)
            try:
                ui.run('prepare', {'decision':decision(region='ears',operation='size',selection='image-left')})
                self.assertIsNone(ui.error)
                self.assertTrue(ui.state()['needs_review'])
                self.assertTrue(ui.state()['geometry_review'])
                self.assertEqual(session.cursor,0)
                with self.assertRaises(ValueError): session.apply()
                ui.run('apply', {'pending_id':ui.state()['pending_id'], 'reviewed':True})
                self.assertIsNone(ui.error)
                self.assertEqual(session.cursor,1)
                # Opposite ear interior is protected by the paired-region envelope.
                np.testing.assert_array_equal(np.asarray(session.current)[45:105,200:215], np.asarray(image)[45:105,200:215])
                labels = np.asarray(session.tools.masks.get_segmenter().segment.return_value).copy()
                labels[labels == 2] = 0
                session.tools.masks.get_segmenter().segment.return_value = labels
                with self.assertRaisesRegex(ValueError,'Nur ein Ohr'):
                    session.prepare(decision(region='ears',operation='size'))
                labels = np.zeros((160,240),dtype=np.uint8)
                session.tools.masks.get_segmenter().segment.return_value = labels
                with self.assertRaisesRegex(ValueError,'Ohrkontur'):
                    session.prepare(decision(region='ears',operation='size'))
                self.assertIsNone(session.pending)
                self.assertEqual(session.cursor,1)
            finally: ui.close()
