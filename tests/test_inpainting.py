import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.inpainting.inpainting_utils import FluxInpainter, load_inpainting_mask, plot_comparison
from src.inpainting.test_inpainting import main


class InpaintingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / 'mask.pt'
        self.labels = torch.tensor([[0, 2, 1], [0, 0, 0]])
        torch.save(self.labels, self.path)

    def test_mask_selection_and_binary_roundtrip(self):
        mask = load_inpainting_mask(self.path, class_ids=[2], image_size=(3, 2))
        self.assertEqual(np.asarray(mask).tolist(), [[0, 255, 0], [0, 0, 0]])
        torch.save((self.labels == 2).to(torch.uint8), self.path)
        self.assertEqual(load_inpainting_mask(self.path).tobytes(), mask.tobytes())

    def test_invalid_masks(self):
        for kwargs in [{}, {'class_ids': []}, {'class_ids': [99]},
                       {'class_ids': [2], 'image_size': (2, 3)}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_inpainting_mask(self.path, **kwargs)
        for invalid in [torch.zeros(2, 3, 1), torch.zeros(2, 3), {'mask': self.labels}]:
            torch.save(invalid, self.path)
            with self.assertRaises(ValueError):
                load_inpainting_mask(self.path)

    def test_pipeline_reuse_padding_and_preservation(self):
        pipeline = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (16, 16), 'white')]))
        with patch('src.inpainting.inpainting_utils.load_inpainting_pipeline', return_value=pipeline) as load:
            service = FluxInpainter('cpu')
            for _ in range(2):
                result = service.inpaint(Image.new('RGB', (3, 2)), self.path, 'a nose', class_ids=[2])
            load.assert_called_once_with('cpu', local_files_only=False)
        self.assertEqual(result.size, (3, 2))
        self.assertEqual(np.asarray(result)[..., 0].tolist(), [[0, 255, 0], [0, 0, 0]])
        args = pipeline.call_args.kwargs
        self.assertEqual(args['mask_image'].getpixel((1, 0)), 255)
        self.assertEqual(args['mask_image'].getpixel((15, 15)), 0)
        self.assertEqual(args['generator'].initial_seed(), 42)

    def test_preloaded_quantized_pipeline_skips_default_loader(self):
        pipeline = Mock()
        with patch('src.inpainting.inpainting_utils.load_inpainting_pipeline') as load:
            service = FluxInpainter(pipeline=pipeline)
        load.assert_not_called()
        self.assertIs(service.pipeline, pipeline)

    def test_single_image_example_and_plot(self):
        image = self.folder / 'image.png'
        Image.new('RGB', (3, 2)).save(image)
        output = self.folder / 'results'
        with patch('src.inpainting.test_inpainting.FluxInpainter') as service:
            service.return_value.inpaint.return_value = Image.new('RGB', (3, 2), 'white')
            main(['--image', str(image), '--mask', str(self.path), '--class-ids', '2',
                  '--prompt', 'a nose', '--output', str(output)])
        self.assertTrue((output / 'image_after.png').is_file())
        self.assertTrue((output / 'image_comparison.png').is_file())
        figure = plot_comparison(image, image)
        self.assertEqual([ax.get_title() for ax in figure.axes], ['Vorher', 'Nachher'])
        plt.close(figure)


if __name__ == '__main__':
    unittest.main()
