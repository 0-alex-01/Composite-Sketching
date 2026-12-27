"""Offline adapter, export and GUI-routing tests; no model download required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
import numpy as np
from PIL import Image

from src.landmarks.detector import FaceLandmarkDetector,load_image
from src.landmarks.mapping import (EYES,BROWS,LIP_INDICES,NOSE_INDICES,FEATURES,
                                    build_annotations,sample_chain)
from src.landmarks.export import save_detection
from src.landmarks.cli import main,start_warp
from src.landmarks.review import review
from src.warping.__main__ import dispatch
from src.warping.common.editor import fingerprint


def synthetic_mesh():
    p=np.full((478,2),[150.,150.])
    for (upper,lower,center,rim),inner,outer in zip(EYES,([120.,110.],[180.,110.]),([60.,110.],[240.,110.])):
        for ids,sign in ((upper,-1),(lower,1)):
            t=np.linspace(0,1,len(ids))
            p[ids]=np.array(inner)+(np.array(outer)-inner)*t[:,None]+np.column_stack([np.zeros(len(t)),sign*9*np.sin(np.pi*t)])
        c=(np.array(inner)+outer)/2; p[center]=c
        p[rim]=c+np.array([[6,0],[0,6],[-6,0],[0,-6]])
    for (upper,lower),inner,outer in zip(BROWS,([120.,90.],[180.,90.]),([60.,90.],[240.,90.])):
        t=np.linspace(0,1,len(upper))
        top=np.array(inner)+(np.array(outer)-inner)*t[:,None]+np.column_stack([np.zeros(len(t)),-10*np.sin(np.pi*t)])
        p[upper]=top; p[lower]=top+[0,6]
    p[LIP_INDICES]=[[120,220],[130,214],[142,208],[150,212],[158,208],[170,214],
                    [180,220],[167,229],[150,233],[133,229],[150,218],[150,222]]
    # Intermediate outer-lip vertices used by nose protection.
    for index, a, b in ((185,61,40),(39,40,37),(269,267,270),(409,270,291),
                        (375,291,321),(405,321,17),(314,321,17),(84,17,91),(181,17,91),(146,91,61)):
        fraction = .33 if index in (405,84) else .67 if index in (314,181) else .5
        p[index] = p[a]*(1-fraction)+p[b]*fraction
    p[NOSE_INDICES]=[[150,125],[145,148],[155,148],[145,170],[150,174],[155,170],
                     [130,175],[170,175],[140,180],[160,180],[150,190]]
    p[98]=[138,176]; p[327]=[162,176]; p[1]=[150,174]
    return p


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.image=Image.fromarray(np.random.default_rng(6).integers(0,256,(280,300,3),dtype=np.uint8))
        self.points=synthetic_mesh()
        self.detection=dict(pixel_xy=self.points.tolist(),normalized_xyz=np.column_stack([self.points/[300,280],np.zeros(478)]).tolist(),
                            image_size=list(self.image.size),model=dict(path='test.task',sha256='test'),
                            mediapipe_version='test',face_index=0,detected_faces=1)

    def tearDown(self):
        plt.close('all')

    def test_all_adapters_and_neutral_recipes_are_valid(self):
        annotations,failures=build_annotations(self.points,self.image.size)
        self.assertEqual(set(annotations),set(FEATURES)); self.assertFalse(failures)
        for name,eye in annotations['eyes'].items():
            self.assertEqual(len(eye['contour']),8)
            self.assertAlmostEqual(eye['iris_radius'],6)
            source=np.asarray(eye['contour']); axis=source[4]-source[0]
            t=(source[1:4]-source[0])@axis/(axis@axis)
            np.testing.assert_allclose(t,[.25,.5,.75])
        self.assertTrue(annotations['nose']['nose']['approximation_notes'])

    def test_mirrored_inputs_use_image_sides(self):
        mirrored=self.points.copy(); mirrored[:,0]=300-mirrored[:,0]
        annotations,failures=build_annotations(mirrored,self.image.size)
        self.assertFalse(failures)
        for feature,field in (('eyes','contour'),('eyebrows','points')):
            left=np.asarray(annotations[feature]['image-left'][field])[:,0].mean()
            right=np.asarray(annotations[feature]['image-right'][field])[:,0].mean()
            self.assertLess(left,right)
        lips=annotations['lips']['lips']['points']
        self.assertLess(lips[0][0],lips[6][0])

    def test_closed_eye_is_rejected_without_inventing_opening(self):
        p=self.points.copy(); p[EYES[0][0]+EYES[0][1],1]=110
        annotations,failures=build_annotations(p,self.image.size)
        self.assertNotIn('image-left',annotations['eyes'])
        self.assertIn('image-left',failures['eyes'])
        self.assertIn('image-right',annotations['eyes'])

    def test_invalid_raw_points_and_outside_regions_are_not_clipped(self):
        for invalid in (self.points[:468],np.full((478,2),np.nan)):
            with self.assertRaises(ValueError):build_annotations(invalid,self.image.size)
        p=self.points.copy(); p[468]=[-10,110]
        annotations,failures=build_annotations(p,self.image.size)
        self.assertNotIn('image-left',annotations['eyes'])
        self.assertIn('image-left',failures['eyes'])
        with self.assertRaises(ValueError):
            sample_chain(np.array([[0,0],[3,0],[2,0],[4,0]]),np.array([0,0]),np.array([4,0]),[.25,.5,.75])

    def test_exported_recipes_run_in_all_existing_editors(self):
        annotations,failures=build_annotations(self.points,self.image.size)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'input.png'; self.image.save(source)
            recipes=save_detection(root/'detected',source,self.image,self.detection,annotations,failures)
            for feature,path in recipes.items():
                with self.subTest(feature=feature):
                    recipe=json.loads(path.read_text(encoding='utf-8'))
                    self.assertEqual(recipe['image_sha256'],fingerprint(self.image))
                    flags={'eyes':['--width','1.05','--iris-mode','free'],
                           'eyebrows':['--arch','.02'],'nose':['--width','1.05'],
                           'lips':['--upper-thickness','1.1'],'upper_lip':['--upper-thickness','1.1'],
                           'lower_lip':['--lower-thickness','1.1'],'mouth':['--opening','1.1']}[feature]
                    with contextlib.redirect_stdout(io.StringIO()):
                        dispatch(feature,['--image',str(source),'--edit',str(path),*flags,'--output',str(root/feature)])
                    result=next((root/feature).rglob('result.png'))
                    self.assertFalse(np.array_equal(np.asarray(Image.open(result)),np.asarray(self.image)))
            raw=json.loads((root/'detected'/'landmarks.json').read_text(encoding='utf-8'))
            self.assertEqual(len(raw['pixel_xy']),478)
            self.assertTrue((root/'detected'/'mapped_features.png').is_file())
            report=json.loads((root/'detected'/'report.json').read_text(encoding='utf-8'))
            self.assertIn('neck',report['unsupported']); self.assertIn('ears',report['unsupported'])

    def test_warp_start_preserves_side_and_requires_valid_geometry(self):
        annotations,_=build_annotations(self.points,self.image.size)
        with patch('src.warping.__main__.dispatch') as start:
            start_warp('eyes',Path('input.png'),Path('eyes.json'),annotations['eyes'],'image-right')
            self.assertEqual(start.call_args.args[1][-2:],['--eyes','image-right'])
            with self.assertRaises(ValueError):
                start_warp('eyes',Path('input.png'),Path('eyes.json'),{'image-right':annotations['eyes']['image-right']})

    def test_detector_selects_faces_explicitly_and_closes(self):
        detector=object.__new__(FaceLandmarkDetector)
        detector.mp=SimpleNamespace(Image=lambda **kw:kw,ImageFormat=SimpleNamespace(SRGB=1),__version__='test')
        detector.model={'sha256':'test'}
        xyz=self.detection['normalized_xyz']
        face=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in xyz]
        detector.detector=Mock()
        detector.detector.detect.return_value=SimpleNamespace(face_landmarks=[])
        with self.assertRaisesRegex(ValueError,'Kein Gesicht'):detector.detect(self.image)
        detector.detector.detect.return_value=SimpleNamespace(face_landmarks=[face,face])
        with self.assertRaisesRegex(ValueError,'Gesichter'):detector.detect(self.image)
        result=detector.detect(self.image,face_index=1)
        self.assertEqual(result['face_index'],1)
        np.testing.assert_allclose(result['pixel_xy'],self.points)
        with self.assertRaises(ValueError):detector.detect(self.image,face_index=-1)
        with detector:pass
        detector.detector.close.assert_called_once()

    def test_cli_exports_and_prints_absolute_paths_without_interaction(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'input.png'; self.image.save(source)
            stdout=io.StringIO()
            with patch('src.landmarks.detector.FaceLandmarkDetector') as factory,contextlib.redirect_stdout(stdout):
                factory.return_value.__enter__.return_value.detect.return_value=self.detection
                folder=main(['--image',str(source),'--output',str(root/'output')])
            self.assertIn(str((folder/'landmarks.json').resolve()),stdout.getvalue())
            self.assertIn(str((folder/'eyes'/'edit.json').resolve()),stdout.getvalue())
            self.assertTrue((folder/'original.png').is_file())

    def test_image_dialog_cancel_does_not_load_model(self):
        with patch('src.landmarks.review.choose_image',return_value=''),patch('src.landmarks.detector.FaceLandmarkDetector') as factory:
            self.assertIsNone(main([])); factory.assert_not_called()

    def test_review_can_select_feature_and_start(self):
        annotations,failures=build_annotations(self.points,self.image.size)
        button_type=widgets.Button; radio_type=widgets.RadioButtons; buttons=[]; radios=[]
        def button(*args,**kwargs):
            b=button_type(*args,**kwargs);buttons.append(b);return b
        def radio(*args,**kwargs):
            r=radio_type(*args,**kwargs);radios.append(r);return r
        def interact():
            radios[0].set_active(2) # nose
            buttons[0]._observers.process('clicked',None)
        with patch.object(widgets,'Button',side_effect=button),patch.object(widgets,'RadioButtons',side_effect=radio),patch.object(plt,'show',side_effect=interact):
            selection=review(self.image,self.detection,annotations,failures)
        self.assertEqual(selection[0],'nose')

    def test_exif_orientation_is_applied_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'rotated.jpg'; image=Image.new('RGB',(30,20),'red')
            exif=Image.Exif();exif[274]=6;image.save(path,exif=exif)
            loaded=load_image(path)
            self.assertEqual(loaded.size,(20,30));self.assertEqual(loaded.mode,'RGB')


if __name__=='__main__':
    unittest.main()
