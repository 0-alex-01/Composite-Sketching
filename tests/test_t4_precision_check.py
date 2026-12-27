"""Guard against treating emulated BF16 as native; no real GPU is substituted."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.notebooks.check_t4_precision import dtype_support,run
from evaluation.notebooks.prepare_t4_precision_notebook import build,ROOT


class T4PrecisionTests(unittest.TestCase):
    def test_emulated_bf16_is_reported_as_a_distinct_condition(self):
        torch=SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=lambda including_emulation=True:including_emulation))
        report=dtype_support(torch)
        self.assertTrue(report['bf16_default_query']);self.assertFalse(report['bf16_native'])
        self.assertTrue(report['emulated_bf16_can_be_selected']);self.assertEqual(report['current_adapter_selection'],'bfloat16')

    def test_native_bf16_is_not_mislabeled_as_emulated(self):
        torch=SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=lambda **kw:True))
        self.assertFalse(dtype_support(torch)['emulated_bf16_can_be_selected'])

    def test_cpu_only_environment_does_not_invent_gpu_measurements(self):
        with patch('torch.cuda.is_available',return_value=False):report=run()
        self.assertEqual(report['status'],'not_run_no_cuda');self.assertEqual(report['measurements'],[])

    def test_notebook_is_self_contained_compiles_and_does_not_fetch_weights(self):
        notebook=build()
        self.assertEqual(json.loads((ROOT/'t4_precision_check_colab.ipynb').read_text(encoding='utf-8')),notebook)
        code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
        compile(code,'t4-precision-notebook','exec')
        self.assertNotIn('from_pretrained',code);self.assertNotIn('hf_hub_download',code)
        self.assertNotIn('pip install',code);self.assertNotIn('HF_TOKEN',code)


if __name__=='__main__':unittest.main()
