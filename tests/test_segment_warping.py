"""Manual segment contracts: directional effects, safety, persistence and replay."""
import contextlib
from dataclasses import fields
import importlib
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

from src.warping.common.deformation import warp_regions
from src.warping.common.editor import run, fingerprint
from src.warping.common.model import validate_region
from src.warping.common.preview import tune
from src.warping.background.protection import load_protection, validate_polygons
from test_feature_warping import sample_regions


def segment_samples():
    points = {
        'face': [[150,45],[105,50],[80,95],[75,140],[90,185],[125,220],
                 [150,230],[175,220],[210,185],[225,140],[220,95],[195,50]],
        'neck': [[110,90],[105,135],[85,200],[150,215],[215,200],[195,135],[190,90],[150,100]],
        'cloth': [[65,80],[65,205],[150,235],[235,205],[235,80],[205,95],[150,170],[95,95]],
        'hair': [[65,140],[50,90],[80,40],[150,25],[220,40],[250,90],
                 [235,140],[215,130],[185,100],[150,90],[115,100],[85,130]],
        'eyebrows': [[120,110],[100,95],[75,90],[50,100],[50,108],[75,100],[100,105],[120,118]],
    }
    lip_points = (np.array(sample_regions()[1][1]['lips']['points'])+[50,50]).tolist()
    points.update({key: lip_points for key in ('upper_lip', 'lower_lip', 'mouth')})
    for key, values in points.items():
        spec = importlib.import_module(f'src.warping.{key}.model').SPEC
        region = {'points': values, 'annotation_source': 'manual'}
        regions = {key: region} if not spec.paired else {
            'image-left': region,
            'image-right': {'points': [[300-x,y] for x,y in values], 'annotation_source': 'manual'}}
        yield spec, regions


class SegmentWarpingTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.default_rng(11).integers(0,256,(280,300,3),dtype=np.uint8))

    def tearDown(self):
        plt.close('all')

    def test_neutral_exact_and_every_control_has_safe_visible_effect(self):
        for spec, regions in segment_samples():
            name = next(iter(regions))
            neutral = {n: spec.parameter_type() for n in regions}
            result, mask, _ = warp_regions(self.image, regions, neutral, spec)
            np.testing.assert_array_equal(result, self.image)
            self.assertFalse(np.asarray(mask).any())
            for control in spec.parameter_type.CONTROLS:
                default = getattr(neutral[name], control.name)
                value = 1.05 if default == 1 else (2 if control.unit == 'px' or control.name == 'tilt_deg' else .015)
                with self.subTest(feature=spec.key, control=control.name):
                    p = spec.parameter_type(**{control.name: value})
                    edits = dict(neutral, **{name: p})
                    edited, mask, metrics = warp_regions(self.image, regions, edits, spec)
                    self.assertGreater(metrics['changed_pixels'], 0)
                    self.assertGreaterEqual(metrics['motion_scale'], .1)
                    self.assertGreaterEqual(metrics['min_inverse_jacobian_determinant'], .35)
                    np.testing.assert_array_equal(np.asarray(edited)[np.asarray(mask)==0], np.asarray(self.image)[np.asarray(mask)==0])

    def test_presets_all_render(self):
        for spec, regions in segment_samples():
            for label, values in spec.presets.items():
                with self.subTest(feature=spec.key, preset=label):
                    _, _, metrics = warp_regions(self.image, regions, {n:spec.parameter_type(**values) for n in regions}, spec)
                    if label != 'neutral':
                        self.assertGreater(metrics['changed_pixels'], 0)

    def test_invalid_numeric_controls_and_annotations_rejected(self):
        for spec, regions in segment_samples():
            name = next(iter(regions))
            for field in fields(spec.parameter_type):
                with self.subTest(feature=spec.key, field=field.name):
                    for bad in (float('nan'), float('inf'), True, '1'):
                        with self.assertRaises(ValueError):
                            spec.parameter_type(**{field.name:bad})
            with self.assertRaises(ValueError):
                validate_region({'points': [[1,1]]}, spec, self.image.size)
            broken = dict(regions[name], points=[p[:] for p in regions[name]['points']])
            broken['points'][0], broken['points'][3] = broken['points'][3], broken['points'][0]
            with self.assertRaises(ValueError):
                validate_region(broken, spec, self.image.size)

    def test_directional_geometry_and_isolated_lips(self):
        samples = {spec.key:(spec, regions) for spec,regions in segment_samples()}
        spec, regions = samples['face']; source = np.array(regions['face']['points'])
        target = spec.transform(regions['face'],spec.parameter_type(jaw_width=1.1),'face')
        self.assertLess(target[4,0],source[4,0]); self.assertGreater(target[8,0],source[8,0])
        np.testing.assert_array_equal(target[[0,2,6,10]],source[[0,2,6,10]])
        for key, changed, fixed in [('upper_lip',range(1,6),[0,6,7,8,9,10,11]),
                                    ('lower_lip',range(7,10),[0,1,2,3,4,5,6,10,11])]:
            spec, regions = samples[key]; region = regions[key]; source = np.array(region['points'])
            parameter = 'upper_thickness' if key == 'upper_lip' else 'lower_thickness'
            target = spec.transform(region,spec.parameter_type(**{parameter:1.1}),key)
            np.testing.assert_array_equal(target[fixed],source[fixed])
            delta = target[list(changed),1]-source[list(changed),1]
            self.assertTrue((delta<0).all() if key == 'upper_lip' else (delta>0).all())
        spec, regions = samples['mouth']
        region = dict(regions['mouth'],points=[p[:] for p in regions['mouth']['points']])
        region['points'][11] = region['points'][10][:]
        with self.assertRaisesRegex(ValueError,'Mundspalt'):
            warp_regions(self.image,{'mouth':region},{'mouth':spec.parameter_type(opening=1.1)},spec)

    def test_protected_pixels_and_unselected_brow_are_exact(self):
        samples = {spec.key:(spec,regions) for spec,regions in segment_samples()}
        spec,regions = samples['face']
        polygon = [[125,110],[175,110],[175,160],[125,160]]
        regions['face']['protected_polygons'] = [polygon]
        result,_,_ = warp_regions(self.image,regions,{'face':spec.parameter_type(jaw_width=1.05)},spec)
        np.testing.assert_array_equal(np.asarray(result)[110:161,125:176],np.asarray(self.image)[110:161,125:176])
        spec,regions = samples['eyebrows']
        result,_,_ = warp_regions(self.image,regions,{'image-left':spec.parameter_type(arch=.015)},spec)
        np.testing.assert_array_equal(np.asarray(result)[:,180:],np.asarray(self.image)[:,180:])

    def test_manual_cli_save_paths_and_exact_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image_path = root/'input.png'; self.image.save(image_path)
            for spec,regions in segment_samples():
                with self.subTest(feature=spec.key):
                    control = spec.parameter_type.CONTROLS[0].name
                    command = ['editor','--image',str(image_path),'--select', 'both' if spec.paired else 'all',
                               '--'+control.replace('_','-'),'1.05','--output',str(root/spec.key)]
                    stdout = io.StringIO()
                    with patch.object(sys,'argv',command),patch('src.warping.common.editor.select_regions',return_value=regions) as select,contextlib.redirect_stdout(stdout):
                        run(spec)
                    select.assert_called_once()
                    saved = next((root/spec.key).rglob('edit.json'))
                    for filename in ('original.png','result.png','edit.json','run.json'):
                        self.assertIn(str((saved.parent/filename).resolve()),stdout.getvalue())
                    np.testing.assert_array_equal(Image.open(saved.parent/'original.png'),self.image)
                    recipe = json.loads(saved.read_text(encoding='utf-8'))
                    self.assertTrue(all(r['annotation_source']=='manual' for r in recipe['regions'].values()))
                    command = ['editor','--image',str(image_path),'--edit',str(saved),'--output',str(root/(spec.key+'_replay'))]
                    with patch.object(sys,'argv',command),contextlib.redirect_stdout(io.StringIO()):
                        run(spec)
                    replay = next((root/(spec.key+'_replay')).rglob('result.png'))
                    np.testing.assert_array_equal(Image.open(saved.parent/'result.png'),Image.open(replay))

    def test_new_previews_can_adjust_and_accept(self):
        slider_type, button_type = widgets.Slider, widgets.Button
        for spec,regions in segment_samples():
            sliders,buttons = [],[]
            def slider(*args,**kwargs):
                value = slider_type(*args,**kwargs); sliders.append(value); return value
            def button(*args,**kwargs):
                value = button_type(*args,**kwargs); buttons.append(value); return value
            def interact():
                sliders[0].set_val(1.05)
                buttons[0]._observers.process('clicked',None)
            with self.subTest(feature=spec.key),patch.object(widgets,'Slider',side_effect=slider),patch.object(widgets,'Button',side_effect=button),patch.object(plt,'show',side_effect=interact):
                _,edits = tune(self.image,regions,{n:spec.parameter_type() for n in regions},spec)
                self.assertTrue(all(getattr(p,spec.parameter_type.CONTROLS[0].name)==1.05 for p in edits.values()))
            plt.close('all')

    def test_background_recipe_image_binding(self):
        polygons = [[[10,10],[30,10],[30,30],[10,30]]]
        for invalid in ([[[10,10],[30,30],[30,10],[10,30]]], [[[0,0],[1,1]]], [[[0,0],[400,0],[0,20]]]):
            with self.assertRaises(ValueError):
                validate_polygons(invalid,self.image.size)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'protection.json'
            recipe = dict(schema_version=1,feature='background',image_size=list(self.image.size),
                          image_sha256=fingerprint(self.image),protected_polygons=polygons)
            path.write_text(json.dumps(recipe),encoding='utf-8')
            self.assertEqual(load_protection(path,self.image),polygons)
            with self.assertRaisesRegex(ValueError,'Originalbild'):
                load_protection(path,Image.new('RGB',self.image.size))

    def test_extended_existing_controls_render(self):
        added = {
            'nose': ('left_alar_width','right_alar_width','left_alar_lift','right_alar_lift','tip_shift'),
            'lips': ('upper_center_fullness','lower_center_fullness','left_fullness','right_fullness'),
            'ears': ('upper_height','lobe_shift'),
        }
        for spec,regions in sample_regions():
            name = next(iter(regions))
            for key in added[spec.key]:
                default = getattr(spec.parameter_type(),key)
                with self.subTest(feature=spec.key,parameter=key):
                    _,_,metrics = warp_regions(self.image,regions,{name:spec.parameter_type(**{key:1.05 if default==1 else .015})},spec)
                    self.assertGreater(metrics['changed_pixels'],0)

    def test_eye_size_scales_both_dimensions_and_keeps_iris_control_separate(self):
        from src.warping.eyes.parameters import EyeParameters
        from src.warping.eyes.shapes import target_shape
        from src.warping.eyes.deformation import warp_eyes
        from test_eye_editor import example_eye
        eye = example_eye()
        source = np.array(eye['contour']); center = (source[0]+source[4])/2
        target,iris,radius_scale = target_shape(eye,EyeParameters(size=1.1))
        np.testing.assert_allclose(target,center+(source-center)*1.1)
        np.testing.assert_array_equal(iris,eye['iris_center'])
        self.assertEqual(radius_scale,1)
        _,_,metrics = warp_eyes(self.image,{'image-right':eye},{'image-right':EyeParameters(size=1.1)})
        self.assertGreater(metrics['changed_pixels'],0)
        with self.assertRaises(ValueError):
            EyeParameters(size=1.3)

    def test_background_manual_selection_and_cli_output(self):
        from src.warping.background.editor import main
        from src.warping.background.protection import select_polygons
        polygon = [[10,10],[40,10],[40,40],[10,40]]
        with patch.object(plt,'ginput',return_value=polygon):
            self.assertEqual(select_polygons(self.image,1),[polygon])
        with patch.object(plt,'ginput',return_value=[]),self.assertRaises(ValueError):
            select_polygons(self.image,1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); image_path = root/'input.png'; self.image.save(image_path)
            command = ['background','--image',str(image_path),'--select','1','--output',str(root/'out')]
            stdout = io.StringIO()
            with patch.object(sys,'argv',command),patch('src.warping.background.editor.select_polygons',return_value=[polygon]),contextlib.redirect_stdout(stdout):
                main()
            saved = next((root/'out').rglob('protection.json'))
            self.assertIn(str(saved.resolve()),stdout.getvalue())
            self.assertEqual(load_protection(saved,self.image),[polygon])

    def test_uniform_entry_point_and_help_for_every_editor(self):
        from src.warping.__main__ import main, FEATURES
        for key in FEATURES:
            stdout = io.StringIO()
            with self.subTest(feature=key),patch.object(sys,'argv',['warping',key,'--help']),contextlib.redirect_stdout(stdout):
                with self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code,0)
                self.assertIn('--image',stdout.getvalue())


if __name__ == '__main__':
    unittest.main()
