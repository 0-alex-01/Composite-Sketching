"""Real CPU edits and history; language and generative inference are substituted."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.integrated_prototype.session import IntegratedSession, ExistingTools
from src.warping.common.editor import fingerprint


def decision(tool='warp', **changes):
    action = dict(tool=tool, region='nose', operation='width', direction='decrease',
                  intensity='small', selection='all', reference='current')
    if tool == 'color':
        action = dict(tool=tool, region='hair', operation='recolor', color='brown',
                      intensity='medium', selection='all', reference='current')
    if tool == 'inpaint':
        action = dict(tool=tool, region='beard', operation='add', style='moustache', color='current',
                      intensity='medium', selection='all', reference='current')
    action.update(changes)
    return dict(schema_version=1, status='edit', action=action, reason=None, question=None)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tools = ExistingTools()
        self.session = IntegratedSession(self.root, tools=self.tools)
        self.image = Image.fromarray(np.random.default_rng(42).integers(20, 220, (160, 240, 3), dtype=np.uint8))
        stream = BytesIO(); self.image.save(stream, format='PNG')
        self.session.load(stream.getvalue())
        self.mask = Image.new('L', self.image.size)
        self.mask.paste(255, (5, 5, 40, 25))

    def warp(self):
        path = self.root / 'nose.json'
        image = self.session.current
        path.write_text(json.dumps(dict(schema_version=1, feature='nose', image_size=list(image.size),
            image_sha256=fingerprint(image), regions={'nose': {'points': [
                [100,30],[90,50],[110,50],[92,85],[100,90],[108,85],
                [78,100],[122,100],[90,103],[110,103],[100,113]]}})), encoding='utf-8')
        self.session.prepare(decision(), recipes=[path])
        self.session.apply()

    def test_real_warp_color_sequence_undo_redo_reset_export(self):
        self.warp()
        warped = self.session.current.tobytes()
        self.assertNotEqual(warped, self.image.tobytes())
        self.session.prepare(decision('color'), mask=self.mask)
        self.session.apply(reviewed=True)
        colored = self.session.current
        outside = np.asarray(self.mask) == 0
        self.assertTrue(np.array_equal(np.asarray(colored)[outside],
                                      np.asarray(Image.frombytes('RGB', self.image.size, warped))[outside]))
        self.assertNotEqual(colored.tobytes(), warped)
        self.session.control('undo'); self.assertEqual(self.session.current.tobytes(), warped)
        self.session.control('redo'); self.assertEqual(self.session.current.tobytes(), colored.tobytes())
        exported = self.session.export(self.root / 'export.png')
        with Image.open(exported) as image:
            self.assertEqual(image.tobytes(), colored.tobytes())
        self.assertEqual(len(json.loads(exported.with_suffix('.json').read_text(encoding='utf-8'))['transformations']), 2)
        self.session.control('reset'); self.assertEqual(self.session.current.tobytes(), self.image.tobytes())

    def test_review_required_and_new_edit_discards_redo(self):
        self.session.prepare(decision('color'), mask=self.mask)
        with self.assertRaises(ValueError): self.session.apply()
        self.session.apply(reviewed=True)
        self.session.control('undo')
        self.session.prepare(decision('color', color='black'), mask=self.mask)
        self.session.apply(reviewed=True)
        with self.assertRaises(ValueError): self.session.control('redo')

    def test_failure_does_not_commit_and_history_invalidates_pending(self):
        self.session.prepare(decision('inpaint'), mask=self.mask)
        self.tools.inpainter = Mock()
        self.tools.inpainter.run.side_effect = RuntimeError('GPU unavailable')
        with self.assertRaises(RuntimeError): self.session.apply(reviewed=True)
        self.assertEqual(self.session.cursor, 0)
        self.assertEqual(self.session.current.tobytes(), self.image.tobytes())
        self.session.control('reset')
        with self.assertRaises(ValueError): self.session.apply(reviewed=True)

    def test_multiple_change_clarification_is_not_execution(self):
        answer = dict(schema_version=1, status='clarify', action=None,
                      reason='multiple_changes', question='Welche Änderung zuerst?')
        # Use the actual validator's reason spelling from the existing cases.
        cases = json.loads(Path('src/face_actions/cases.json').read_text(encoding='utf-8'))
        case = next(case for case in cases if case['expected'] == ['clarify', 'multiple_changes'])
        self.session.engine = Mock()
        self.session.engine.interpret.return_value = answer, dict(raw='controlled response')
        self.session.interpret(case['text'])
        self.assertIsNone(self.session.pending)
        self.assertEqual(self.session.cursor, 0)

    def test_real_sdxl_adapter_with_substituted_pipeline_after_color(self):
        from src.appearance.inpainting import SdxlInpainter
        from tests.test_appearance_inpainting import pipeline
        self.session.prepare(decision('color'), mask=self.mask)
        self.session.apply(reviewed=True)
        baseline = self.session.current
        model = pipeline()
        self.tools.inpainter = SdxlInpainter(pipeline=model, device='cpu')
        self.session.prepare(decision('inpaint'), mask=self.mask)
        self.session.apply(reviewed=True)
        self.assertEqual(model.call_count, 1)
        outside = np.asarray(self.mask) == 0
        self.assertTrue(np.array_equal(np.asarray(self.session.current)[outside], np.asarray(baseline)[outside]))
        self.assertEqual(len(self.session.transformations), 2)

    def test_three_methods_preserve_previous_pixels_outside_latest_mask(self):
        from src.appearance.inpainting import SdxlInpainter
        from tests.test_appearance_inpainting import pipeline
        self.warp()
        self.session.prepare(decision('color'), mask=self.mask)
        self.session.apply(reviewed=True)
        baseline = self.session.current
        later_mask = Image.new('L', self.image.size)
        later_mask.paste(255, (180, 120, 210, 145))
        self.tools.inpainter = SdxlInpainter(pipeline=pipeline(), device='cpu')
        self.session.prepare_inpainting(region='hair', operation='hairstyle',
            prompt='Short brown hair', mask=later_mask)
        self.session.apply(reviewed=True)
        outside = np.asarray(later_mask) == 0
        self.assertTrue(np.array_equal(np.asarray(self.session.current)[outside], np.asarray(baseline)[outside]))
        self.assertEqual(len(self.session.transformations), 3)

    def test_manual_inpainting_rejects_mismatched_region_before_model(self):
        with self.assertRaises(ValueError):
            self.session.prepare_inpainting(region='hair', operation='add_beard',
                prompt='A beard', mask=self.mask)
        self.assertIsNone(self.session.pending)


if __name__ == '__main__':
    unittest.main()
