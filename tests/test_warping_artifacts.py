import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.warping.common.artifacts import REPOSITORY, run_path
from src.warping.eyes.editor import main, fingerprint
from test_eye_editor import example_eye


class ArtifactTests(unittest.TestCase):
    def test_branch_names_cannot_escape_or_collide(self):
        paths = []
        for branch in ['feature/a', 'feature-a', '../../outside']:
            with patch('src.warping.common.artifacts.git_value', return_value=branch):
                path = run_path(None, 'eyes', Path('input.png'))
                self.assertTrue(path.is_relative_to(REPOSITORY/'data/warping/runs'))
                paths.append(path.relative_to(REPOSITORY/'data/warping/runs').parts[0])
        self.assertEqual(len(set(paths)), 3)

    def test_eye_sweep_compact_and_diagnostic_replay(self):
        image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (120, 240, 3), dtype=np.uint8))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image.save(root/'input.png')
            recipe = {'schema_version': 1, 'image_size': list(image.size),
                      'image_sha256': fingerprint(image),
                      'eyes': {'image-right': example_eye()}, 'edits': {}}
            (root/'recipe.json').write_text(json.dumps(recipe))
            command = ['editor', '--image', str(root/'input.png'), '--edit', str(root/'recipe.json'),
                       '--sweep-tilt', '0', '3', '--output', str(root/'out')]
            with patch.object(sys, 'argv', command), contextlib.redirect_stdout(io.StringIO()):
                main()
            saved = sorted((root/'out').rglob('edit.json'))
            self.assertEqual({p.parent.name for p in saved}, {'tilt_+0_deg', 'tilt_+3_deg'})
            for path in saved:
                self.assertEqual({p.name for p in path.parent.iterdir()},
                                 {'original.png', 'result.png', 'comparison.png', 'edit.json', 'run.json'})
            command = ['editor', '--image', str(root/'input.png'), '--edit', str(saved[1]),
                       '--diagnostics', '--output', str(root/'replay')]
            with patch.object(sys, 'argv', command), contextlib.redirect_stdout(io.StringIO()):
                main()
            result = next((root/'replay').rglob('result.png'))
            np.testing.assert_array_equal(np.asarray(Image.open(result)),
                                          np.asarray(Image.open(saved[1].parent/'result.png')))
            self.assertTrue((result.parent/'edit_mask.png').exists())
            self.assertTrue((result.parent/'eye_comparison.png').exists())
