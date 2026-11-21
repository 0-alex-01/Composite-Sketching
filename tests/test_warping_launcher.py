"""Visual launcher routing without opening desktop windows."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.warping.__main__ import FEATURES, dispatch, main
from src.warping.launcher import FEATURE_CHOICES, PAIRED, editor_options


class LauncherTests(unittest.TestCase):
    def test_every_area_starts_neutral_manual_preview(self):
        self.assertEqual(set(FEATURE_CHOICES.values()), set(FEATURES))
        for key in FEATURES:
            with self.subTest(feature=key):
                options = editor_options(Path('folder with spaces/input.png'), key)
                self.assertEqual(options[:2], ['--image', str(Path('folder with spaces/input.png'))])
                if key == 'background':
                    self.assertEqual(options[2:], ['--select', '1'])
                else:
                    expected = ['--select', 'both', '--preview'] if key in PAIRED else ['--select', '--preview']
                    self.assertEqual(options[2:], expected)

    def test_paired_area_side_and_polygon_count(self):
        for key in PAIRED:
            self.assertEqual(editor_options('input.png', key, 'image-right')[-3:],
                             ['--select', 'image-right', '--preview'])
        self.assertEqual(editor_options('input.png', 'background', polygon_count=3)[-2:], ['--select', '3'])
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                editor_options('input.png', 'background', polygon_count=bad)
        with self.assertRaises(ValueError):
            editor_options('input.png', 'eyes', side='left')

    def test_no_arguments_and_gui_flag_open_chooser(self):
        selection = ('nose', ['--image', 'input.png', '--select', '--preview'])
        for arguments in (['warping'], ['warping', '--gui']):
            with patch.object(sys, 'argv', arguments), \
                 patch('src.warping.launcher.choose_edit', return_value=selection) as choose, \
                 patch('src.warping.__main__.dispatch') as start:
                main()
                choose.assert_called_once_with()
                start.assert_called_once_with(*selection)

    def test_cancel_does_not_start_editor(self):
        with patch.object(sys, 'argv', ['warping']), \
             patch('src.warping.launcher.choose_edit', return_value=None), \
             patch('src.warping.__main__.dispatch') as start:
            main()
            start.assert_not_called()

    def test_direct_cli_still_works_without_chooser(self):
        arguments = ['warping', 'nose', '--image', 'input.png', '--select', '--width', '.9']
        with patch.object(sys, 'argv', arguments), \
             patch('src.warping.launcher.choose_edit') as choose, \
             patch('src.warping.__main__.dispatch') as start:
            main()
            choose.assert_not_called()
            start.assert_called_once_with('nose', arguments[2:])

    def test_dispatch_restores_arguments_after_editor_cancel(self):
        def editor():
            self.assertEqual(sys.argv[1:], ['--image', 'folder with spaces/input.png', '--select', '--preview'])
            raise SystemExit(2)
        arguments = ['warping']
        with patch.object(sys, 'argv', arguments), \
             patch.object(importlib, 'import_module', return_value=SimpleNamespace(main=editor)) as load:
            with self.assertRaises(SystemExit):
                dispatch('nose', editor_options('folder with spaces/input.png', 'nose'))
            self.assertIs(sys.argv, arguments)
            load.assert_called_once_with('src.warping.nose.editor')


if __name__ == '__main__':
    unittest.main()
