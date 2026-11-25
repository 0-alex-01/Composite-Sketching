"""Integration contracts: fail closed, bounded controls, image-bound execution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.llm_edit.catalog import CATALOG, LEVELS, parameters
from src.llm_edit.interpreter import parse_output, interpret, validate_decision
from src.llm_edit.runner import execute
from src.warping.common.editor import fingerprint


def decision(region='nose', operation='width', intensity='small', direction='decrease', selection='all'):
    return {'status': 'edit', 'reason': None, 'instruction': {
        'region': region, 'operation': operation, 'direction': direction,
        'intensity': intensity, 'reference': 'current', 'selection': selection}}


class LLMEditTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.fromarray(np.random.default_rng(4).integers(0, 256, (160, 240, 3), dtype=np.uint8))
        self.region = {'points': [[100,30],[90,50],[110,50],[92,85],[100,90],[108,85],
                                  [78,100],[122,100],[90,103],[110,103],[100,113]]}

    def recipe(self, root):
        image_path, recipe_path = root/'input.png', root/'edit.json'
        self.image.save(image_path)
        recipe_path.write_text(json.dumps({'schema_version': 1, 'feature': 'nose',
            'image_sha256': fingerprint(self.image), 'image_size': list(self.image.size),
            'regions': {'nose': self.region}, 'edits': {'nose': {'width': .7}}}), encoding='utf-8')
        return image_path, recipe_path

    def test_invalid_decisions_and_refusals_never_pass_validation(self):
        cases = []
        for key, value in [('region', 'background'), ('operation', 'shell'), ('intensity', 'extreme'),
                           ('direction', 'up'), ('reference', 'original'), ('selection', 'image-left')]:
            d = decision(); d['instruction'][key] = value; cases.append(d)
        d = decision('nose', 'iris_scale'); cases.append(d)
        d = decision(); d['instruction']['width'] = .85; cases.append(d)
        d = decision(); d['reason'] = 'ambiguous'; cases.append(d)
        cases.extend([{'status': 'clarify', 'reason': 'ambiguous', 'instruction': decision()['instruction']},
                      {'status': 'noop', 'reason': 'multiple_changes', 'instruction': None}])
        for d in cases:
            with self.subTest(d=d), self.assertRaises(ValueError):
                validate_decision(d)
        for content in ('', '{}', 'not JSON', '```json {} ```'):
            with self.assertRaises(ValueError):
                parse_output(content)

    def test_catalog_has_three_distinct_bounded_strengths_in_both_directions(self):
        for op in CATALOG.values():
            for direction in ('increase', 'decrease'):
                values = [op.value(direction, level) for level in LEVELS]
                with self.subTest(region=op.region, operation=op.name, direction=direction):
                    self.assertEqual(len(set(values)), 3)
                    self.assertTrue(all(op.low <= v <= op.high for v in values))
                    self.assertTrue(all(abs(a-op.neutral) < abs(b-op.neutral) for a,b in zip(values, values[1:])))
                    # Construct real engine parameters, including unit conversion.
                    annotation = {'points': self.region['points'], 'contour': [[30,50],[40,45],[50,42],[60,45],
                                  [70,50],[60,55],[50,58],[40,55]], 'iris_radius': 6}
                    for level in LEVELS:
                        parameters(decision(op.region, op.name, level, direction)['instruction'], annotation)

    def test_real_warp_and_artifacts_for_all_nose_width_strengths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); image_path, recipe_path = self.recipe(root)
            previous_width = 1.
            for level in LEVELS:
                outcome = execute(decision(intensity=level), image_path, [recipe_path], output=root/'out')
                self.assertEqual(outcome['status'], 'edited')
                with Image.open(outcome['result']) as edited:
                    self.assertTrue(np.any(np.asarray(edited) != np.asarray(self.image)))
                record = json.loads((Path(outcome['folder'])/'instruction.json').read_text(encoding='utf-8'))
                width = record['resolved_parameters']['nose']['width']
                self.assertLess(width, previous_width); previous_width = width
                self.assertNotEqual(width, .7)  # Old recipe parameter must not leak into this request.
                if level == 'small':
                    self.assertTrue(outcome['message'].startswith('Ich habe die Nasenbreite leicht reduziert.'))

    def test_clarifications_and_noop_do_not_read_or_write_images(self):
        for status, reason in [('clarify', 'multiple_changes'), ('clarify', 'ambiguous'), ('noop', 'no_change')]:
            with patch('src.llm_edit.runner.Image.open', side_effect=AssertionError('must not open')):
                outcome = execute({'status': status, 'instruction': None, 'reason': reason}, 'missing.png', [])
            self.assertEqual(outcome['status'], status)
            self.assertNotIn('result', outcome)

    def test_mismatched_image_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); image_path, recipe_path = self.recipe(root)
            Image.new('RGB', self.image.size).save(image_path)
            with self.assertRaisesRegex(ValueError, 'Eingabebild'):
                execute(decision(), image_path, [recipe_path], output=root/'out')
            self.assertFalse((root/'out').exists())

    def test_local_inference_uses_grammar_and_rejects_truncation(self):
        with patch('src.llm_edit.interpreter.load_model') as load:
            engine = load.return_value
            engine.create_chat_completion.return_value = {
                'choices': [{'finish_reason': 'stop', 'message': {'content': '{"change":"width/decrease"}'}}]}
            self.assertEqual(interpret('Nase etwas schmaler'), decision())
            arguments = engine.create_chat_completion.call_args.kwargs
            self.assertEqual(arguments['temperature'], 0.)
            self.assertIn('schema', arguments['response_format'])
            engine.create_chat_completion.return_value['choices'][0]['finish_reason'] = 'length'
            with self.assertRaisesRegex(ValueError, 'unvollst'):
                interpret('Nase etwas schmaler')

    def test_empty_input_rejected_before_loading_model(self):
        with patch('src.llm_edit.interpreter.load_model') as load:
            for text in ('', ' ', 'x'*4001):
                with self.assertRaises(ValueError):
                    interpret(text)
            load.assert_not_called()

    def test_non_executable_requests_are_stopped_before_model_loading(self):
        cases = [
            ('Nase schmaler und Augen größer', 'multiple_changes'),
            ('Nase schmaler und kürzer', 'multiple_changes'),
            ('Nasenrücken und Nasenflügel schmaler', 'multiple_changes'),
            ('Mach es schöner', 'ambiguous'), ('Nase kleiner', 'ambiguous'),
            ('Lippen dicker', 'ambiguous'), ('Augen runder', 'ambiguous'),
            ('Cat eyes', 'metaphor'), ('Knopfnase', 'metaphor'),
            ('Augen rot machen', 'unsupported'), ('Linkes Auge größer', 'ambiguous_side'),
            ('Der Mund sehr groß', 'ambiguous'),
            ('Nase größer', 'ambiguous'),
            ('Nase um 50 Prozent schmaler', 'ambiguous'),
            ('Nicht die Nase schmaler machen', 'no_change'),
        ]
        with patch('src.llm_edit.interpreter.load_model') as load:
            for text,reason in cases:
                with self.subTest(text=text):
                    self.assertEqual(interpret(text)['reason'], reason)
            load.assert_not_called()

    def test_region_intensity_and_side_are_independent_of_model_output(self):
        from src.llm_edit.rules import prepare_request
        request = prepare_request('Bildlinkes Auge deutlich größer')
        self.assertEqual((request.region,request.intensity,request.selection), ('eyes','strong','image-left'))
        self.assertEqual(prepare_request('Nase breiter').intensity, 'small')
        self.assertEqual(prepare_request('Nicht die Nase, nur die Augen größer').region, 'eyes')
        self.assertEqual(prepare_request('Die Augen sehr viel größer').intensity, 'strong')
        self.assertEqual(prepare_request('Nase mittel schmaler').intensity, 'medium')

    def test_explicit_direction_is_enforced_and_intensity_is_removed_from_model_input(self):
        from src.llm_edit.rules import prepare_request, model_text, explicit_direction
        self.assertEqual(model_text(prepare_request('Nase deutlich schmaler')), 'Nase schmaler')
        self.assertEqual(explicit_direction('Nase schmaler', 'width'), 'decrease')
        self.assertEqual(explicit_direction('Nasenspitze anheben', 'tip_lift'), 'increase')
        self.assertEqual(explicit_direction('Augen höher verschieben', 'shift_y'), 'decrease')


if __name__ == '__main__':
    unittest.main()
