"""Model-export to real warping contracts; no model weights are loaded."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.llm_edit.__main__ import main
from src.llm_edit.apply_instruction import apply_instruction
from src.llm_edit.instruction_file import read_instruction
from src.llm_edit.prepare_colab import build_notebook
from src.llm_edit.semantic import decode_semantic
from src.warping.common.editor import fingerprint


def export(action='nose.width.decrease', intensity='small'):
    raw = json.dumps(dict(action=action, intensity=intensity, selection='all'))
    return dict(schema_version=1, type='warping_request', text='Nase etwas schmaler',
        model=dict(model='Qwen/Qwen3-14B', model_revision='test-revision'),
        decision=decode_semantic(raw), raw=raw, created_utc='2026-11-23T12:00:00+00:00')


class InstructionBridgeTests(unittest.TestCase):
    def test_cli_applies_export_using_real_warp_and_keeps_model_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            array = np.random.default_rng(9).integers(0, 256, (160, 240, 3), dtype=np.uint8)
            image = Image.fromarray(array)
            image.save(root/'input.png')
            request = root/'instruction.json'
            request.write_text(json.dumps(export()), encoding='utf-8')
            recipe = root/'edit.json'
            recipe.write_text(json.dumps(dict(schema_version=1, feature='nose',
                image_sha256=fingerprint(image), image_size=list(image.size),
                regions={'nose': {'points': [[100,30],[90,50],[110,50],[92,85],[100,90],[108,85],
                                            [78,100],[122,100],[90,103],[110,103],[100,113]]}})), encoding='utf-8')
            argv = ['llm_edit', '--instruction', str(request), '--image', str(root/'input.png'),
                    '--edit', str(recipe), '--output', str(root/'output')]
            with patch('sys.argv', argv), redirect_stdout(io.StringIO()) as console, \
                 patch('src.llm_edit.local_model.load_model', side_effect=AssertionError('Must not load an LLM')):
                main()
            self.assertIn('Ich habe die Nasenbreite leicht reduziert.', console.getvalue())
            result = next((root/'output').rglob('result.png'))
            with Image.open(result) as opened:
                self.assertTrue(np.any(np.asarray(opened) != array))
            record = json.loads((result.parent/'instruction.json').read_text(encoding='utf-8'))
            self.assertEqual(record['model']['model'], 'Qwen/Qwen3-14B')
            self.assertEqual(record['decision'], export()['decision'])
            self.assertAlmostEqual(record['resolved_parameters']['nose']['width'], .92)

    def test_mismatched_raw_and_manual_numeric_parameters_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'instruction.json'
            data = export()
            data['decision']['instruction']['intensity'] = 'strong'
            path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'widersprechen'):
                read_instruction(path)
            data = export()
            data['decision']['instruction']['width'] = .5
            path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(ValueError):
                read_instruction(path)

    def test_clarification_import_needs_neither_image_nor_landmarks(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'instruction.json'
            path.write_text(json.dumps(export('clarify.multiple_changes')), encoding='utf-8')
            with patch('src.llm_edit.runner.Image.open', side_effect=AssertionError('Must not open an image')), \
                 patch('src.llm_edit.apply_instruction.subprocess.run', side_effect=AssertionError('Must not detect')):
                outcome = apply_instruction(read_instruction(path))
            self.assertEqual(outcome['message'], 'Bitte nenne zunächst eine einzelne Änderung.')
            self.assertNotIn('result', outcome)

    def test_unsupported_automatic_landmarks_do_not_silently_change_feature(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary)/'image.png'
            Image.new('RGB', (100,100)).save(image)
            request = Path(temporary)/'request.json'
            request.write_text(json.dumps(export('ears.size.decrease')), encoding='utf-8')
            with patch('src.llm_edit.apply_instruction.subprocess.run') as detect:
                with self.assertRaisesRegex(ValueError, '--edit'):
                    apply_instruction(read_instruction(request), image)
                detect.assert_not_called()

    def test_raw_semantic_and_final_decision_files_are_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'instruction.json'
            for content in (export()['raw'], json.dumps(export()['decision'])):
                path.write_text(content, encoding='utf-8-sig')
                self.assertEqual(read_instruction(path).decision, export()['decision'])

    def test_notebook_export_cell_produces_a_locally_readable_request(self):
        notebook = build_notebook()
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if cell['cell_type'] == 'code' and 'warping_request' in ''.join(cell['source']))
        from types import SimpleNamespace
        engine = SimpleNamespace(metadata=export()['model'],
            interpret=lambda text: (export()['decision'], {'raw': export()['raw']}),
            contract=SimpleNamespace(validate_decision=lambda d: d, decode_semantic=decode_semantic))
        with tempfile.TemporaryDirectory() as temporary:
            def temporary_path(name):
                return Path(temporary)/name
            # Stub Colab's download without a network request.
            colab = SimpleNamespace(files=SimpleNamespace(download=lambda path: None))
            with patch.dict('sys.modules', {'google.colab': colab}), redirect_stdout(io.StringIO()):
                exec(compile(source, 'export-cell', 'exec'), dict(engine=engine, json=json, Path=temporary_path))
            path = next(Path(temporary).glob('warping_instruction_*.json'))
            imported = read_instruction(path)
            self.assertEqual(imported.decision, export()['decision'])
            self.assertEqual(imported.model['model'], 'Qwen/Qwen3-14B')


if __name__ == '__main__':
    unittest.main()
