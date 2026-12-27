"""CPU equivalence, real grammar parsing and fatal-error reporting; no model downloads."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from evaluation.scripts.compare_language_reports import compare
from evaluation.scripts.language_diagnostics import score_case
from evaluation.scripts.language_evaluation import run
from evaluation.scripts.qwen_workflow import SUITES,run_qwen_test
from evaluation.scripts.qwen_poster import counts
from src.face_actions.contract import schema,validate
from src.face_actions.prepare_colab import build_payload
from src.llm_edit.colab_runtime import expanded_kv_sdpa,configure_attention
from tests.test_language_evaluation import ControlledEngine,ROOT,decision


class AttentionTests(unittest.TestCase):
    def test_expanded_grouped_attention_matches_reference_with_and_without_mask(self):
        import torch
        torch.manual_seed(7)
        q=torch.randn(1,4,9,16);k=torch.randn(1,2,9,16);v=torch.randn(1,2,9,16)
        for mask in (None,torch.ones(1,1,9,9,dtype=torch.bool).tril()):
            actual,_=expanded_kv_sdpa(SimpleNamespace(is_causal=True),q,k,v,attention_mask=mask,scaling=.25)
            expected=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,dim=1),
                v.repeat_interleave(2,dim=1),attn_mask=mask,is_causal=mask is None,scale=.25)
            torch.testing.assert_close(actual,expected.transpose(1,2).contiguous(),atol=1e-6,rtol=1e-5)

    def test_custom_registration_preserves_causal_mask_in_a_small_real_qwen_model(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        name=configure_attention()
        config=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=32)
        model=Qwen3ForCausalLM(config).eval();ids=torch.tensor([[1,4,7,9]])
        model.set_attn_implementation('eager')
        with torch.inference_mode():expected=model(ids,use_cache=False).logits
        model.set_attn_implementation(name)
        with torch.inference_mode():
            actual=model(ids,use_cache=False).logits
            altered=model(torch.tensor([[1,4,7,12]]),use_cache=False).logits
            prefix=model(ids[:,:3],use_cache=True)
            cached=model(ids[:,3:],past_key_values=prefix.past_key_values,use_cache=True).logits
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(actual[:,:3],altered[:,:3],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(actual[:,3:],cached,atol=1e-6,rtol=1e-5)


@unittest.skipUnless(importlib.util.find_spec('lmformatenforcer'),'Colab grammar dependency not installed')
class CoherentGrammarTests(unittest.TestCase):
    def accepts(self,value):
        from lmformatenforcer import JsonSchemaParser
        parser=JsonSchemaParser(schema())
        for character in json.dumps(value):
            if character not in parser.get_allowed_characters():return False
            parser=parser.add_character(character)
        return parser.can_end()

    def test_all_116_expected_decisions_are_accepted_by_the_actual_grammar(self):
        for _,filename in SUITES:
            cases=json.loads((ROOT/'evaluation/datasets'/filename).read_text(encoding='utf-8'))
            for case in cases:
                with self.subTest(case=case['id']):self.assertTrue(self.accepts(decision(case['expected'])))

    def test_observed_inconsistent_envelopes_are_blocked_in_every_field_order(self):
        cases=json.loads((ROOT/'evaluation/datasets/language_cases_v13.json').read_text(encoding='utf-8'))
        correct=decision(cases[0]['expected']);self.assertTrue(self.accepts(correct))
        invalid=[dict(correct,reason='no_change'),dict(correct,action=None),dict(correct,question='Warum?'),
            dict(schema_version=1,status='noop',action=None,reason='no_change',question='Warum?')]
        for value in invalid:
            with self.subTest(value=value):
                self.assertFalse(self.accepts(value))
                self.assertFalse(self.accepts(dict(reversed(list(value.items())))))
                with self.assertRaises(ValueError):validate(value)


class FatalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.output=Path(self.temporary.name);self.payload=build_payload()
        self.cases=json.loads((ROOT/'evaluation/datasets/language_cases_v13.json').read_text(encoding='utf-8'))

    def engine(self):
        def fail(_):raise RuntimeError('CUDA out of memory. controlled test double')
        engine=ControlledEngine(self.payload,fail)
        engine.last_inference=dict(input_tokens=3965,phase='generation',attention_implementation='test')
        engine.last_memory=dict(before={'free_bytes':3000},after={'free_bytes':1000})
        return engine

    def test_oom_preserves_diagnostics_and_stops_before_repeated_failed_requests(self):
        path=self.output/'cases.json';path.write_text(json.dumps(self.cases[:3]),encoding='utf-8')
        engine=self.engine()
        with redirect_stdout(StringIO()):report=run('qwen3-14b',path,self.output,engine=engine,make_plots=False)
        self.assertEqual(len(engine.calls),1);self.assertEqual(report['status'],'aborted_cuda_oom')
        self.assertEqual((report['total'],report['attempted'],report['evaluated']),(3,1,0))
        row=report['results'][0]
        self.assertEqual(row['failure_kind'],'cuda_oom');self.assertEqual(row['details']['input_tokens'],3965)
        self.assertIn('Traceback',row['traceback']);self.assertEqual(row['gpu_memory'],engine.last_memory)
        rows=compare([self.output/'qwen3-14b.json'],self.output/'comparison',make_plots=False)
        self.assertIsNone(rows[0]['exact_rate']);self.assertEqual(rows[0]['evaluated'],0)

    def test_fatal_control_failure_blocks_full_test_and_has_no_poster_quality_score(self):
        engine=self.engine()
        with redirect_stdout(StringIO()):
            result=run_qwen_test(ROOT,self.output,['qwen3-14b'],run_full=True,factory=lambda _:engine,make_plots=False)
        self.assertEqual(len(engine.calls),1);self.assertEqual(result['models'][0]['status'],'aborted_cuda_oom')
        self.assertFalse((result['output']/'language').exists())
        rows=json.loads((result['poster']/'poster-results.json').read_text(encoding='utf-8'))['rows']
        self.assertIsNone(rows[0]['exact_rate']);self.assertEqual(rows[0]['evaluated'],0)

    def test_legacy_oom_records_are_missing_measurements_and_never_a_zero_quality_score(self):
        record=dict(failure_kind='inference_error',error='CUDA out of memory.',schema_valid=False,passed=False)
        row=counts('qwen3-14b',[dict(record) for _ in range(116)],116)
        self.assertEqual((row['attempted'],row['runtime_failures'],row['evaluated'],row['invalid'],row['missing']),
                         (116,116,0,0,116))
        self.assertIsNone(row['exact_rate']);self.assertFalse(row['complete'])

    def test_correct_action_with_an_invalid_envelope_remains_an_error(self):
        invalid=dict(decision(self.cases[0]['expected']),reason='no_change')
        engine=ControlledEngine(self.payload,lambda _:(invalid,dict(raw=json.dumps(invalid))))
        record=score_case(engine,self.cases[0]);row=counts('qwen3-4b',[record],1)
        self.assertEqual((row['evaluated'],row['exact'],row['invalid'],row['exact_rate']),(1,0,1,0))
        self.assertEqual(json.loads(record['details']['raw'])['action'],self.cases[0]['expected'])


if __name__=='__main__':unittest.main()
