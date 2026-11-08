import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.segmentation.nose_edit_mask import expand_nose_mask, main
from src.inpainting.inpainting_utils import load_inpainting_mask


class NoseEditMaskTests(unittest.TestCase):
    def test_preserves_nose_and_alignment_at_image_boundary(self):
        original = torch.zeros((9, 12), dtype=torch.uint8)
        original[0:3, 4:7] = 1
        result = expand_nose_mask(original, horizontal=2, vertical=1)
        expected = torch.zeros_like(original)
        expected[0:4, 2:9] = 1
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.all(result >= original))
        self.assertTrue(torch.equal(expand_nose_mask(original * 255, 0, 0), original))

    def test_invalid_or_empty_masks_and_margins(self):
        for mask in (torch.zeros((5, 5)), torch.tensor([[0, 2]]),
                     torch.ones(3), torch.empty((0, 3)), None):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                expand_nose_mask(mask)
        for margin in (-1, 1.5, True):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                expand_nose_mask(torch.ones((3, 3)), horizontal=margin)

    def test_cli_output_is_usable_for_inpainting_and_matches_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output, preview = root / 'nose.pt', root / 'edit.pt', root / 'edit.png'
            original = torch.zeros((20, 24), dtype=torch.uint8)
            original[8:12, 10:14] = 1
            torch.save(original, source)
            main(['--mask', str(source), '--output', str(output),
                  '--preview', str(preview)])
            loaded = load_inpainting_mask(output, image_size=(24, 20))
            with Image.open(preview) as image:
                self.assertEqual(loaded.tobytes(), image.tobytes())
            self.assertTrue(torch.equal(torch.load(source, weights_only=True), original))


if __name__ == '__main__':
    unittest.main()
