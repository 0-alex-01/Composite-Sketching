"""Beard-class isolation, conservative subsets, failed detection and job contract."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.appearance.beard import (BeardSegmenter, LIP_OUTLINE,
    MODEL_SHA256, refine_mask, validate_options, verified_weights)
from src.appearance.masks import MaskProvider
from src.appearance.service import AppearanceService, mask_payload
from tests.test_appearance import png, wait


def landmarks():
    points = np.full((478, 2), (50., 50.))
    points[10], points[152], points[234], points[454] = (50, 5), (50, 95), (10, 40), (90, 40)
    points[61], points[291], points[13], points[14], points[2] = (30, 60), (70, 60), (50, 59), (50, 61), (50, 45)
    for index, point in zip(LIP_OUTLINE, [(30,60),(33,58),(37,56),(42,55),(47,54),(50,54),
        (53,54),(58,55),(63,56),(67,58),(70,60),(67,63),(63,65),(58,66),(53,67),
        (50,67),(47,67),(42,66),(37,65),(33,63)]):
        points[index] = point
    return points


def array(value):
    result = Mock()
    result.cpu.return_value.numpy.return_value = np.asarray(value)
    return result


def prediction(masks, classes, scores):
    return SimpleNamespace(masks=None if not masks else SimpleNamespace(data=array(masks)),
        boxes=SimpleNamespace(cls=SimpleNamespace(tolist=lambda: classes),
                              conf=SimpleNamespace(tolist=lambda: scores)))


class BeardTests(unittest.TestCase):
    def test_subsets_only_remove_pixels_and_keep_lips_protected(self):
        mask = Image.new('L', (100, 100)); mask.paste(255, (20, 40, 80, 90))
        complete = refine_mask(mask, landmarks(), 'all')
        moustache = refine_mask(mask, landmarks(), 'moustache')
        beard = refine_mask(mask, landmarks(), 'beard-only')
        for result in (complete, moustache, beard):
            self.assertEqual(result.mode, 'L')
            self.assertTrue(np.all(np.asarray(result) <= np.asarray(mask)))
            self.assertEqual(result.getpixel((50, 60)), 0)
        self.assertGreater(moustache.getpixel((50, 48)), 0)
        self.assertEqual(beard.getpixel((50, 48)), 0)
        self.assertEqual(moustache.getpixel((50, 80)), 0)
        self.assertGreater(beard.getpixel((50, 80)), 0)
        # Wangenbart must not be mistaken for a moustache just because it is
        # horizontally beside the upper lip (observed in a real image probe).
        cheeks = Image.new('L', (100, 100)); cheeks.paste(255, (15, 45, 27, 62))
        self.assertIsNone(refine_mask(cheeks, landmarks(), 'moustache').getbbox())

    def test_no_detection_never_invents_a_mask_or_accepts_hair(self):
        segmenter = BeardSegmenter(); segmenter.model = Mock()
        for output in (prediction([], [], []), prediction([np.ones((100,100))], [1], [.99])):
            segmenter.model.predict.return_value = [output]
            with self.assertRaisesRegex(ValueError, 'Kein Bart'):
                segmenter.segment(Image.new('RGB', (100,100)), landmarks())

    def test_real_size_beard_masks_and_scores_survive_model_boundary(self):
        support = np.zeros((100,100)); support[40:90,30:70] = 1
        segmenter = BeardSegmenter(); segmenter.model = Mock()
        segmenter.model.predict.return_value = [prediction([support], [0], [.81])]
        mask, meta = segmenter.segment(Image.new('RGB', (100,100)), landmarks(), confidence=.4)
        self.assertTrue(mask.getbbox())
        self.assertEqual(meta['detection_confidences'], [.81])
        self.assertEqual(meta['weights_sha256'], MODEL_SHA256)
        self.assertEqual(meta['classes'], ['beard'])
        self.assertEqual(segmenter.model.predict.call_args.kwargs['classes'], [0])
        self.assertEqual(segmenter.model.predict.call_args.kwargs['device'], 'cpu')
        segmenter.model.predict.return_value = [prediction([np.ones((30,30))], [0], [.8])]
        with self.assertRaisesRegex(ValueError, 'Größe'):
            segmenter.segment(Image.new('RGB', (100,100)), landmarks())

    def test_bad_options_and_landmarks_fail_before_loading(self):
        for part, score in [('bad',.25), ('all',True), ('all',float('nan')), ('all',.99), ('all','0.25')]:
            with self.assertRaises(ValueError): validate_options(part,score)
        segmenter = BeardSegmenter()
        with patch.object(segmenter, '_load') as load:
            with self.assertRaises(ValueError):segmenter.segment(Image.new('RGB',(100,100)),np.zeros((5,2)))
            load.assert_not_called()

    def test_download_is_atomic_verified_and_does_not_load_corrupted_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'weights.pt'
            with patch('src.appearance.beard.urlopen', return_value=BytesIO(b'incomplete')):
                with self.assertRaisesRegex(ValueError, 'unvollständig'):verified_weights(path)
            self.assertFalse(path.exists()); self.assertEqual(list(Path(folder).iterdir()), [])
            path.write_bytes(b'bad')
            with patch('src.appearance.beard.urlopen') as download:
                with self.assertRaisesRegex(ValueError, 'beschädigt'):verified_weights(path)
                download.assert_not_called()

    def test_provider_reuses_model_and_rejects_ambiguous_faces(self):
        provider = MaskProvider(); provider.beard_segmenter = Mock()
        provider.beard_segmenter.segment.return_value = (Image.new('L',(100,100),255), {'provider':'test'})
        with patch('src.appearance.masks.detect_landmarks',return_value={'pixel_xy':landmarks(),'model':{'sha256':'test'}}):
            for _ in range(2):provider.generate(Image.new('RGB',(100,100)), 'beard', part='moustache')
        self.assertEqual(provider.beard_segmenter.segment.call_count, 2)
        self.assertIsNone(provider.segmenter)  # no FaRL loaded for beard
        with patch('src.appearance.masks.detect_landmarks',side_effect=ValueError('2 Gesichter')):
            with self.assertRaisesRegex(ValueError,'2 Gesichter'):provider.generate(Image.new('RGB',(100,100)),'beard')

    def test_service_threads_beard_options_and_mask_to_color_and_inpaint(self):
        provider = Mock(); source=Image.new('RGB',(100,100),(110,90,80))
        mask=Image.new('L',source.size); mask.paste(255,(20,60,80,90))
        provider.generate.return_value=(mask,dict(provider='test-beard',part='beard-only'))
        with tempfile.TemporaryDirectory() as folder:
            service=AppearanceService(folder,provider=provider);self.addCleanup(service.close)
            ident=service.upload(png(source))['image_id']
            payload=dict(image_id=ident,revision=0,region='beard')
            outcome=wait(service,service.submit(dict(payload,action='mask',beard_part='beard-only',beard_confidence=.35)))
            self.assertEqual(outcome['status'],'done',outcome)
            self.assertEqual(provider.generate.call_args.kwargs,dict(part='beard-only',confidence=.35))
            color=wait(service,service.submit(dict(payload,action='color',mask=mask_payload(mask),parameters={'color':'#855527'})))
            self.assertEqual(color['status'],'done',color)
            self.assertTrue(color['outcome']['metrics']['outside_mask_identical'])
            self.assertEqual(color['outcome']['request']['mask_origin']['part'],'beard-only')
            exported=wait(service,service.submit(dict(payload,action='export_inpaint',mask=mask_payload(mask),
                operation='remove_beard',prompt='A clean-shaven face with natural skin texture.')))
            self.assertEqual(exported['status'],'done',exported)
            self.assertTrue(service.artifact(ident,'request.zip',exported['outcome']['run_id']).is_file())


if __name__=='__main__': unittest.main()
