import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.segmentation.segmentation_utils import (
    FaceSegmenter, get_feature_mask, get_segmentation_mask, save_segmentation_mask,
    match_landmark_face,
)


class Detector(torch.nn.Module):
    def __init__(self, count=1):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.count = count

    def forward(self, image):
        assert image.shape == (1, 3, 2, 3)
        assert image.dtype == torch.uint8
        assert not torch.is_grad_enabled()
        return {'rects': torch.zeros(self.count, 4)}


class Parser:
    label_names = ['background', 'nose', 'hair']

    def __call__(self, image, faces):
        labels = torch.tensor([[[1, 0, 2], [0, 0, 0]],
                               [[0, 2, 1], [0, 0, 0]]])
        logits = torch.nn.functional.one_hot(labels, 3).permute(0, 3, 1, 2).float()
        return {'seg': {'logits': logits}}


class SegmentationTests(unittest.TestCase):
    def test_false_second_face_is_matched_by_landmarks_not_detection_score(self):
        points=np.zeros((478,2));points[[468,473,1,61,291]]=[[30,30],[70,30],[50,45],[40,60],[60,60]]
        reference=torch.tensor(points[[468,473,1,61,291]],dtype=torch.float32)
        faces=dict(points=torch.stack([reference+torch.tensor([0.,-50.]),reference]),
            rects=torch.zeros(2,4),scores=torch.tensor([.999,.92]),image_ids=torch.zeros(2,dtype=torch.long))
        matched=match_landmark_face(faces,points)
        torch.testing.assert_close(matched['points'][0],reference)
        self.assertEqual(len(matched['rects']),1)
        # Two equally plausible candidates must not silently choose a person.
        faces['points']=torch.stack([reference,reference])
        with self.assertRaisesRegex(ValueError,'eindeutig'):match_landmark_face(faces,points)
        faces['points']=torch.stack([reference+100,reference+200])
        with self.assertRaisesRegex(ValueError,'eindeutig'):match_landmark_face(faces,points)

    def setUp(self):
        self.image = np.zeros((2, 3, 3), dtype=np.uint8)
        self.parser = Parser()

    def test_inputs_and_multiple_faces(self):
        expected = torch.tensor([[1, 2, 1], [0, 0, 0]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'image.png'
            Image.fromarray(self.image).save(path)
            for image in [self.image, Image.fromarray(self.image), path, str(path)]:
                with self.subTest(type=type(image)):
                    result = get_segmentation_mask(image, Detector(2), self.parser)
                    self.assertTrue(torch.equal(result, expected))
                    self.assertEqual(result.dtype, torch.int64)
                    self.assertEqual(result.device.type, 'cpu')

    def test_no_faces_skips_parser(self):
        def fail(*args):
            self.fail('Parser must not run without faces')
        result = get_segmentation_mask(self.image, Detector(0), fail)
        self.assertFalse(result.any())

    def test_optional_probability_map_follows_the_selected_foreground(self):
        labels,probabilities=get_segmentation_mask(self.image,Detector(2),self.parser,return_confidence=True)
        self.assertTrue(torch.equal(labels,get_segmentation_mask(self.image,Detector(2),self.parser)))
        self.assertEqual(labels.shape,probabilities.shape)
        self.assertTrue(torch.all(probabilities[labels==0]==0))
        self.assertTrue(torch.all(probabilities[labels!=0]>.5))

    def test_single_face_mode_never_combines_multiple_people(self):
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'genau ein'):
                get_segmentation_mask(self.image, Detector(count), self.parser, require_single=True)
        self.assertTrue(get_segmentation_mask(self.image, Detector(1), self.parser, require_single=True).any())

    def test_german_selection_and_errors(self):
        labels = torch.tensor([[0, 1, 2]])
        for feature in ['Nase', 'nase', 'nose']:
            self.assertEqual(get_feature_mask(labels, self.parser, feature).tolist(), [[0, 1, 0]])
        self.assertEqual(get_feature_mask(labels, self.parser, ['Nase', 'Haare']).tolist(), [[0, 1, 1]])
        for features in [[], ['unbekannt']]:
            with self.assertRaises(ValueError):
                get_feature_mask(labels, self.parser, features)

    def test_invalid_images(self):
        for image in [np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((0, 3, 3), dtype=np.uint8)]:
            with self.assertRaises(ValueError):
                get_segmentation_mask(image, Detector(), self.parser)
        with self.assertRaises(TypeError):
            get_segmentation_mask(None, Detector(), self.parser)
        with self.assertRaises(FileNotFoundError):
            get_segmentation_mask('missing-image.png', Detector(), self.parser)

    def test_service_reuses_models_and_save_roundtrip(self):
        with patch('src.segmentation.segmentation_utils.load_segmentation_models',
                   return_value=(Detector(), self.parser)) as load:
            service = FaceSegmenter(device='cpu')
            labels = service.segment(self.image)
            mask = service.feature_mask(self.image, 'Nase')
            load.assert_called_once_with('cpu')
            self.assertEqual(service.feature_names[1], 'Nase')
            self.assertEqual(mask.dtype, torch.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = save_segmentation_mask(labels, Path(folder) / 'nested' / 'mask.pt')
            self.assertTrue(torch.equal(torch.load(path, weights_only=True), labels))


if __name__ == '__main__':
    unittest.main()
