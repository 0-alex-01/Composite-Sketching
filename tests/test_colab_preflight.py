import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.integrated_prototype.colab_preflight import inspect


class ColabPreflightTests(unittest.TestCase):
    def test_missing_cache_is_reported_without_creating_or_downloading_models(self):
        with TemporaryDirectory() as folder:
            cache = Path(folder) / 'not-downloaded' / 'hub'
            report = Path(folder) / 'report.json'
            torch = SimpleNamespace(__version__='test',
                                    cuda=SimpleNamespace(is_available=lambda: False),
                                    hub=SimpleNamespace(get_dir=lambda: str(Path(folder) / 'torch')))
            with patch('huggingface_hub.constants.HF_HUB_CACHE', str(cache)), \
                    patch.dict('sys.modules', {'torch': torch}), patch('builtins.print'):
                result = inspect(report)
            self.assertEqual(result['models'], [])
            self.assertEqual(result['incomplete'], [])
            self.assertTrue(result['cache_warnings'])
            self.assertFalse(cache.exists())
            self.assertEqual(json.loads(report.read_text(encoding='utf-8')), result)
