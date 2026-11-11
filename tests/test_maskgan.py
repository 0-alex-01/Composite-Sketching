"""Contract tests independent of model downloads; real runs are documented separately."""
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.maskgan.labels import convert_facer, validate_labels
from src.maskgan.edit_nose import edit_nose
from src.maskgan.inference import MaskGAN
from src.maskgan.local_edit import local_nose_mask, local_feature_mask, composite_local
from src.maskgan.edit_lip import edit_lip


class LipTests(unittest.TestCase):
    def test_curved_lip_shrinking_stays_within_original_class(self):
        labels = np.ones((60, 60), dtype=np.uint8)
        for x in range(12, 48):
            boundary = 26 + abs(x - 30) // 3
            labels[boundary - 5:boundary, x] = 11
            labels[boundary:boundary + 4, x] = 10
            labels[boundary + 4:boundary + 11, x] = 12
        labels[33, 30] = 10  # Small hole/noisy mouth label inside the lower lip.
        for feature, class_id in [('upper-lip', 11), ('lower-lip', 12)]:
            with self.subTest(feature=feature):
                result = edit_lip(labels, feature, height=0.9)
                self.assertFalse(np.any((result == class_id) & (labels != class_id)))
                np.testing.assert_array_equal(result[labels == 10], labels[labels == 10])
                for x in range(12, 48):
                    before = np.flatnonzero(labels[:, x] == class_id)
                    after = np.flatnonzero(result[:, x] == class_id)
                    self.assertEqual(after[-1] if class_id == 11 else after[0],
                                     before[-1] if class_id == 11 else before[0])

    def setUp(self):
        self.labels = np.ones((100, 100), dtype=np.uint8)
        self.labels[40:46, 35:65] = 11
        self.labels[46:50, 35:65] = 10
        self.labels[50:56, 35:65] = 12

    def test_each_lip_scales_outwards_and_preserves_other_lip_and_mouth(self):
        for feature, class_id, protected in [('upper-lip', 11, 12), ('lower-lip', 12, 11)]:
            for factor in [0.7, 1.4]:
                with self.subTest(feature=feature, factor=factor):
                    target = edit_lip(self.labels, feature, height=factor)
                    np.testing.assert_array_equal(target[self.labels == protected], self.labels[self.labels == protected])
                    np.testing.assert_array_equal(target[self.labels == 10], self.labels[self.labels == 10])
                    ys = np.where(target == class_id)[0]
                    self.assertEqual(ys.max() if class_id == 11 else ys.min(), 45 if class_id == 11 else 50)
                    self.assertNotEqual((target == class_id).sum(), (self.labels == class_id).sum())
                    mask = local_feature_mask(self.labels, target, feature=feature, margin=8, feather=3)
                    values = np.asarray(mask)
                    self.assertTrue(np.all(values[np.isin(self.labels, [protected, 10])] == 0))
                    before = Image.new('RGB', (100, 100), (80, 90, 100))
                    after = np.asarray(composite_local(before, Image.new('RGB', before.size, 'white'), mask))
                    np.testing.assert_array_equal(after[values == 0], np.asarray(before)[values == 0])

    def test_width_noop_missing_lip_collision_and_invalid_factors(self):
        np.testing.assert_array_equal(edit_lip(self.labels, 'upper-lip'), self.labels)
        wider = edit_lip(self.labels, 'upper-lip', width=1.2)
        self.assertGreater((wider == 11).sum(), (self.labels == 11).sum())
        obstacle = self.labels.copy()
        obstacle[38, 40] = 2
        with self.assertRaises(ValueError):
            edit_lip(obstacle, 'upper-lip', height=1.5)
        for feature, height in [('upper-lip', 2), ('both', 1), ('lower-lip', float('nan'))]:
            with self.assertRaises(ValueError):
                edit_lip(self.labels, feature, height=height)
        with self.assertRaises(ValueError):
            edit_lip(np.ones((10, 10), dtype=np.uint8), 'upper-lip')


class LocalEditTests(unittest.TestCase):
    def test_old_and_new_nose_support_protected_features_and_exact_preservation(self):
        original = np.ones((96, 96), dtype=np.uint8)
        original[40:58, 40:56] = 2
        original[34:38, 39:45] = 4  # Eye inside the dilated nose boundary.
        original[61:65, 43:50] = 11  # Lip inside the boundary.
        target = original.copy()
        target[40:58, 36:60] = 2
        alpha = local_nose_mask(original, target, margin=6, feather=3)
        values = np.asarray(alpha)
        self.assertTrue(np.all(values[(original == 2) | (target == 2)] == 255))
        self.assertTrue(np.all(values[np.isin(original, [4, 11])] == 0))
        self.assertTrue(np.all(values[:20] == 0))
        self.assertTrue(np.any((values > 0) & (values < 255)))
        pixels = np.random.default_rng(2).integers(0, 255, (96, 96, 3), dtype=np.uint8)
        result = np.asarray(composite_local(Image.fromarray(pixels), Image.new('RGB', (96, 96), 'white'), alpha))
        np.testing.assert_array_equal(result[values == 0], pixels[values == 0])
        self.assertTrue(np.all(result[values == 255] == 255))

    def test_hard_mask_and_invalid_inputs(self):
        original = np.ones((12, 12), dtype=np.uint8)
        original[4:8, 4:8] = 2
        alpha = local_nose_mask(original, original, margin=0, feather=0)
        np.testing.assert_array_equal(np.asarray(alpha), (original == 2).astype(np.uint8) * 255)
        with self.assertRaises(ValueError):
            local_nose_mask(np.ones((12, 12), dtype=np.uint8), original[:6])
        with self.assertRaises(ValueError):
            local_nose_mask(np.ones((12, 12), dtype=np.uint8), np.ones((12, 12), dtype=np.uint8))
        with self.assertRaises(ValueError):
            local_nose_mask(original, original, margin=-1)


class LabelTests(unittest.TestCase):
    def test_complete_celebm_mapping(self):
        source = np.arange(19).reshape(1, 19)
        expected = [0, 17, 1, 18, 9, 8, 7, 6, 5, 4, 2, 10, 12, 11, 13, 3, 14, 15, 16]
        np.testing.assert_array_equal(convert_facer(source), [expected])

    def test_mapping_uses_names(self):
        np.testing.assert_array_equal(convert_facer(np.array([[0, 1]]), ['nose', 'hair']), [[2, 13]])
        with self.assertRaises(ValueError):
            convert_facer(np.array([[0]]), ['unknown'])

    def test_invalid_masks_rejected(self):
        for labels in [np.zeros((2, 2, 3), dtype=np.uint8), np.array([[255]]),
                       np.array([[-1]]), np.array([[1.5]])]:
            with self.assertRaises(ValueError):
                validate_labels(labels)

    def test_nose_changes_preserve_other_features(self):
        labels = np.ones((20, 20), dtype=np.uint8)
        labels[7:13, 7:13] = 2
        labels[2:4, 2:4] = 4
        for factor in [0.7, 1.3]:
            edited = edit_nose(labels, factor)
            np.testing.assert_array_equal(edited[labels == 4], labels[labels == 4])
            self.assertNotEqual((edited == 2).sum(), (labels == 2).sum())
        np.testing.assert_array_equal(edit_nose(labels, 1), labels)
        with self.assertRaises(ValueError):
            edit_nose(np.zeros((20, 20), dtype=np.uint8), 0.8)


class InferenceTests(unittest.TestCase):
    def test_tensor_contract_order_and_no_grad(self):
        class Recorder(torch.nn.Module):
            def forward(self, target, reference, image):
                self.seen = target, reference, image
                self.grad_enabled = torch.is_grad_enabled()
                return image
        model = MaskGAN.__new__(MaskGAN)
        model.device = torch.device('cpu')
        model.netG = Recorder()
        original = np.ones((512, 512), dtype=np.uint8)
        target = original.copy()
        target[200:220, 200:220] = 2
        image = torch.zeros((1, 3, 512, 512))
        model.inference(target, original, image)
        t, r, i = model.netG.seen
        self.assertEqual(t.shape, (1, 19, 512, 512))
        self.assertEqual(t[0, 2, 205, 205], 1)
        self.assertEqual(r[0, 1, 205, 205], 1)
        self.assertFalse(model.netG.grad_enabled)
        self.assertTrue(torch.all(t.sum(1) == 1))

    def test_checkpoint_mismatch_fails_instead_of_partial_load(self):
        network = torch.nn.Linear(2, 2)
        with patch('src.maskgan.inference.GlobalGenerator', return_value=network), \
             patch('src.maskgan.inference.torch.load', return_value={}):
            with self.assertRaises(RuntimeError):
                MaskGAN('unused.pth')


class ManualWorkflowTests(unittest.TestCase):
    def test_own_image_segmented_once_for_two_seeds_and_optional_nose_edit(self):
        from src.maskgan import run_experiment
        labels = np.ones((512, 512), dtype=np.uint8)
        labels[220:290, 230:280] = 2
        labels[320:328, 220:290] = 11
        labels[328:334, 220:290] = 10
        labels[334:342, 220:290] = 12

        class FakeModel:
            def __init__(self, checkpoint, device):
                self.checkpoint, self.device = checkpoint, torch.device(device)
                self.calls = []

            def inference(self, target, original, image):
                self.calls.append((target.copy(), original.copy()))
                return torch.ones_like(image)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path, checkpoint = root / 'own_photo.png', root / 'dummy.pth'
            Image.new('RGB', (1024, 1024), (80, 110, 150)).save(image_path)
            checkpoint.write_bytes(b'mock weights')
            for factor, local, feature in [(1.0, False, 'nose'), (0.8, False, 'nose'),
                                            (0.8, True, 'nose'), (0.8, False, 'upper-lip'),
                                            (1.2, False, 'lower-lip')]:
                output = root / f'{factor}_{local}_{feature}'
                model = FakeModel(checkpoint, 'cpu')
                argv = ['run_experiment', '--image', str(image_path), '--checkpoint', str(checkpoint),
                        '--output', str(output), '--seeds', '42', '123', '--feature', feature,
                        '--nose-width' if feature == 'nose' else '--lip-height', str(factor)]
                if local:
                    argv.append('--local')
                with patch('sys.argv', argv), patch.object(run_experiment, 'MaskGAN', return_value=model), \
                     patch.object(run_experiment, 'segment_image', return_value=labels) as segment, \
                     patch('builtins.print'):
                    run_experiment.main()
                segment.assert_called_once()
                self.assertEqual(len(model.calls), 2)
                for target, original in model.calls:
                    np.testing.assert_array_equal(original, labels)
                    self.assertEqual(np.array_equal(target, original), factor == 1)
                summaries = list(output.glob('*/own_photo/seed_comparison.json'))
                self.assertEqual(len(summaries), 1)
                summary = json.loads(summaries[0].read_text())
                self.assertTrue(summary['42_vs_123']['identical'])
                case = summaries[0].parent
                for seed in [42, 123]:
                    metadata = json.loads((case / f'seed_{seed}/run.json').read_text())
                    self.assertEqual(metadata['seed'], seed)
                    self.assertEqual(metadata['identical_masks'], factor == 1)
                    self.assertEqual(metadata['local_composite'], local or feature != 'nose')
                    self.assertEqual(metadata['feature'], feature)
                    if local or feature != 'nose':
                        self.assertTrue(metadata['outside_edit_mask_identical'])
                        for filename in ['result_raw.png', 'edit_mask.png', 'local_comparison.png']:
                            self.assertTrue((case / f'seed_{seed}' / filename).is_file())
                        before = np.asarray(Image.open(case / f'seed_{seed}/original_512.png'))
                        after = np.asarray(Image.open(case / f'seed_{seed}/result.png'))
                        protected = np.isin(labels, [10, 12] if feature == 'upper-lip' else [10, 11] if feature == 'lower-lip' else [10, 11, 12])
                        np.testing.assert_array_equal(after[protected], before[protected])


if __name__ == '__main__':
    unittest.main()
