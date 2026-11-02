import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.compare_images import compare_images, main


class CompareImagesTests(unittest.TestCase):
    def test_identical_and_known_difference(self):
        a = Image.new('RGB', (2, 2))
        b = a.copy()
        self.assertTrue(compare_images(a, b)['identical'])
        b.putpixel((0, 0), (12, 0, 0))
        result = compare_images(a, b)
        self.assertEqual(result['changed_pixels_percent'], 25)
        self.assertEqual(result['mean_absolute_difference'], 1)
        self.assertEqual(compare_images(a, b, threshold=12)['changed_pixels_percent'], 0)
        self.assertFalse(compare_images(a, b, threshold=12)['identical'])
        mask = Image.new('L', (2, 2), 255)
        mask.putpixel((0, 0), 0)
        self.assertTrue(compare_images(a, b, mask=mask)['identical'])

    def test_invalid_inputs_and_alpha(self):
        a = Image.new('RGBA', (2, 2))
        b = Image.new('RGBA', (2, 2), (0, 0, 0, 255))
        self.assertFalse(compare_images(a, b)['identical'])
        for kwargs in ({'threshold': -1}, {'mask': Image.new('L', (1, 1))},
                       {'mask': Image.new('L', (2, 2))}):
            with self.assertRaises(ValueError):
                compare_images(a, b, **kwargs)
        with self.assertRaises(ValueError):
            compare_images(a, Image.new('RGB', (1, 1)))

    def test_cli_json_and_difference_image(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            a, b, diff = (folder / name for name in ('a.png', 'b.png', 'diff.png'))
            Image.new('RGB', (2, 2)).save(a)
            Image.new('RGB', (2, 2), 'white').save(b)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main([str(a), str(b), '--diff', str(diff), '--json'])
            self.assertEqual(json.loads(output.getvalue())['changed_pixels_percent'], 100)
            self.assertTrue(diff.is_file())
