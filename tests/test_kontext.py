import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch
from PIL import Image

from src.kontext.kontext_utils import FluxKontextEditor
from src.kontext.prepare_colab_bundle import main as bundle_main

ROOT = Path(__file__).resolve().parents[1]


class KontextTests(unittest.TestCase):
    def test_reused_pipeline_fresh_seed_fixed_size_and_no_compositing(self):
        image = Image.new('RGB', (32, 16), 'black')
        pipeline = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', image.size, 'red')]))
        with patch('src.kontext.kontext_utils.load_kontext_pipeline') as load:
            editor = FluxKontextEditor(pipeline=pipeline)
            for prompt in ('narrow nose', 'broad nose'):
                result = editor.edit(image, prompt, seed=31415)
        load.assert_not_called()
        calls = [call.kwargs for call in pipeline.call_args_list]
        self.assertIsNot(calls[0]['generator'], calls[1]['generator'])
        for args in calls:
            self.assertEqual(args['generator'].initial_seed(), 31415)
            self.assertEqual(args['generator'].device.type, 'cpu')
            self.assertNotIn('mask_image', args)
            self.assertFalse(args['_auto_resize'])
            self.assertEqual((args['width'], args['height'], args['max_area']), (32, 16, 512))
            self.assertEqual(args['guidance_scale'], 2.5)
        self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(result.getpixel((31, 15)), (255, 0, 0))
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))

    def test_text_embeddings_work_without_text_encoders(self):
        pipeline = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (16, 16))]))
        editor = FluxKontextEditor(pipeline=pipeline)
        t5, clip = torch.zeros(1, 2, 4), torch.zeros(1, 4)
        editor.edit(Image.new('RGB', (16, 16)), prompt_embeds=t5, pooled_prompt_embeds=clip)
        args = pipeline.call_args.kwargs
        self.assertNotIn('prompt', args)
        self.assertIs(args['prompt_embeds'], t5)
        self.assertIs(args['pooled_prompt_embeds'], clip)

    def test_invalid_input_stops_before_pipeline_call(self):
        pipeline = Mock()
        editor = FluxKontextEditor(pipeline=pipeline)
        for kwargs in ({'prompt': ''}, {'prompt': 'nose', 'num_inference_steps': 0},
                       {'prompt': 'nose', 'guidance_scale': float('nan')},
                       {'prompt': 'nose', 'max_sequence_length': 513},
                       {'prompt_embeds': torch.zeros(1)},
                       {'prompt': 'nose', 'prompt_embeds': torch.zeros(1),
                        'pooled_prompt_embeds': torch.zeros(1)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                editor.edit(Image.new('RGB', (16, 16)), **kwargs)
        with self.assertRaises(ValueError):
            editor.edit(Image.new('RGB', (17, 16)), 'nose')
        pipeline.assert_not_called()

    def test_unexpected_output_size_is_rejected(self):
        pipeline = Mock(return_value=SimpleNamespace(images=[Image.new('RGB', (32, 32))]))
        with self.assertRaisesRegex(ValueError, 'Bildgröße'):
            FluxKontextEditor(pipeline=pipeline).edit(Image.new('RGB', (16, 16)), 'nose')

    def test_bundle_contains_current_code_and_image_without_model_or_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / 'face.png'
            Image.new('RGB', (16, 16)).save(image)
            output = Path(folder) / 'bundle.zip'
            bundle_main(['--image', str(image), '--output', str(output)])
            with ZipFile(output) as archive:
                self.assertEqual(set(archive.namelist()), {
                    'input.png', 'src/kontext/kontext_utils.py',
                    'src/kontext/diagnostic_config.json', 'src/inpainting/inpainting_utils.py',
                })
                self.assertEqual(archive.read('input.png'), image.read_bytes())
                for name in archive.namelist():
                    if name.startswith('src/'):
                        self.assertEqual(archive.read(name), (ROOT / name).read_bytes())

    def test_diagnostic_control_and_parameters_match_original_fill_experiment(self):
        notebook = json.loads((ROOT / 'notebooks/flux_nose_diagnostics.ipynb').read_text(encoding='utf-8'))
        assignments = {}
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code' or 'CONTROL_PROMPT =' not in ''.join(cell['source']):
                continue
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    try:
                        assignments[node.targets[0].id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        config = json.loads((ROOT / 'src/kontext/diagnostic_config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['prompts']['clown'], assignments['CONTROL_PROMPT'])
        self.assertEqual(config['prompt_variant'], 'edit_instructions_v2')
        self.assertEqual(config['seeds'], list(assignments['SEEDS']))
        self.assertEqual(config['steps'], assignments['STEPS'])
        self.assertEqual(config['max_sequence_length'], assignments['MAX_SEQUENCE_LENGTH'])

    def test_diagnostic_notebook_code_syntax(self):
        notebook = json.loads((ROOT / 'notebooks/flux_kontext/flux_kontext_diagnostics.ipynb').read_text(encoding='utf-8'))
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                source = ''.join(line for line in cell['source'] if not line.lstrip().startswith('%'))
                with self.subTest(cell=i):
                    compile(source, f'kontext_cell_{i}', 'exec')
                # This is an experimental notebook with preserved research
                # outputs. Syntax does not require deleting those results.
                self.assertTrue(cell['execution_count'] is None or isinstance(cell['execution_count'],int))
                self.assertIsInstance(cell['outputs'],list)


if __name__ == '__main__':
    unittest.main()
