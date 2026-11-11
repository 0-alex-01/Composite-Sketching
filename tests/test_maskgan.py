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

        class FakeModel:
            def __init__(self, checkpoint, device):
                self.checkpoint, self.device = checkpoint, torch.device(device)
                self.calls = []

            def inference(self, target, original, image):
                self.calls.append((target.copy(), original.copy()))
                return image

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path, checkpoint = root / 'own_photo.png', root / 'dummy.pth'
            Image.new('RGB', (1024, 1024), (80, 110, 150)).save(image_path)
            checkpoint.write_bytes(b'mock weights')
            for factor in [1.0, 0.8]:
                output = root / str(factor)
                model = FakeModel(checkpoint, 'cpu')
                argv = ['run_experiment', '--image', str(image_path), '--checkpoint', str(checkpoint),
                        '--output', str(output), '--seeds', '42', '123', '--nose-width', str(factor)]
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


if __name__ == '__main__':
    unittest.main()
