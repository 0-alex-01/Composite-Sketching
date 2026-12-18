"""Exercise the actual Qwen load path with synthetic CUDA/HF modules, no downloads."""
from contextlib import contextmanager,redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from zipfile import ZipFile

from evaluation.scripts.qwen_workflow import run_qwen_test
from src.face_actions.prepare_colab import build_payload
from src.llm_edit.colab_runtime import CacheSpaceError,ColabInterpreter,inspect_cache_storage

ROOT=Path(__file__).resolve().parents[1]
GIB=1024**3


@contextmanager
def synthetic_load(cache,free_gib,lookup=None):
    cuda=SimpleNamespace(is_available=lambda:True,mem_get_info=lambda:(15*GIB,16*GIB),
        get_device_name=lambda _:'controlled CUDA test double',manual_seed_all=Mock(),synchronize=Mock())
    torch=ModuleType('torch');torch.cuda=cuda;torch.manual_seed=Mock();torch.float16='controlled-fp16'
    torch.__version__='controlled';torch.version=SimpleNamespace(cuda='controlled')
    hub=ModuleType('huggingface_hub');hub.try_to_load_from_cache=Mock(side_effect=lookup or (lambda *a,**k:None))
    constants=ModuleType('huggingface_hub.constants');constants.HF_HUB_CACHE=str(cache);hub.constants=constants
    transformer=ModuleType('transformers')
    tokenizer=SimpleNamespace(chat_template='controlled chat template')
    transformer.AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer))
    model=SimpleNamespace(eval=Mock())
    transformer.AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model))
    transformer.BitsAndBytesConfig=Mock()
    parser=ModuleType('lmformatenforcer.integrations.transformers')
    parser.build_token_enforcer_tokenizer_data=Mock(return_value='controlled vocabulary')
    modules={'torch':torch,'huggingface_hub':hub,'huggingface_hub.constants':constants,'transformers':transformer,
        'lmformatenforcer':ModuleType('lmformatenforcer'),'lmformatenforcer.integrations':ModuleType('lmformatenforcer.integrations'),
        'lmformatenforcer.integrations.transformers':parser}
    usage=SimpleNamespace(total=100*GIB,used=(100-free_gib)*GIB,free=int(free_gib*GIB))
    with patch.dict('sys.modules',modules),patch('src.llm_edit.colab_runtime.shutil.disk_usage',return_value=usage), \
         patch('src.llm_edit.colab_runtime.configure_attention',return_value='controlled-attention'), \
         patch('src.llm_edit.colab_runtime.importlib.metadata.version',return_value='controlled'),redirect_stdout(StringIO()):
        yield transformer,hub


class QwenCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name);self.cache=self.root/'local/huggingface/hub'
        self.payload=dict(build_payload(),model_profile='qwen2.5-1.5b',allow_model_download=True)

    def test_actual_loader_measures_and_uses_same_explicit_local_cache(self):
        with synthetic_load(self.cache,50) as (transformer,hub):
            engine=ColabInterpreter(self.payload).load()
        for loader in (transformer.AutoTokenizer,transformer.AutoModelForCausalLM):
            self.assertEqual(loader.from_pretrained.call_args.kwargs['cache_dir'],self.cache.resolve())
        self.assertTrue(all(call.kwargs['cache_dir']==self.cache.resolve() for call in hub.try_to_load_from_cache.call_args_list))
        self.assertEqual(engine.metadata['cache_storage']['free_bytes'],50*GIB)
        self.assertEqual(engine.metadata['cache_storage']['cache_dir'],str(self.cache.resolve()))

    def test_low_disk_error_includes_path_free_required_and_does_not_download(self):
        with synthetic_load(self.cache,1.25) as (transformer,_):
            with self.assertRaises(CacheSpaceError) as caught:ColabInterpreter(self.payload).load()
        error=caught.exception
        self.assertIn('1.25 GiB',str(error));self.assertIn('6.0 GiB',str(error))
        self.assertIn(str(self.cache.resolve()),str(error));self.assertIn('nicht GPU-RAM',str(error))
        self.assertEqual(error.cache_storage['free_bytes'],int(1.25*GIB))
        self.assertEqual(error.failure_kind,'cache_space')
        transformer.AutoTokenizer.from_pretrained.assert_not_called()
        transformer.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_complete_existing_weights_load_even_when_cache_has_no_spare_space(self):
        def lookup(model,name,**kwargs):return str(self.root/name) if name=='model.safetensors' else None
        with synthetic_load(self.cache,0,lookup):engine=ColabInterpreter(self.payload).load()
        self.assertTrue(engine.metadata['cache_storage']['weights_cached'])
        self.assertEqual(engine.metadata['cache_storage']['free_bytes'],0)

    def test_incomplete_sharded_cache_does_not_bypass_required_space(self):
        index=self.root/'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map':{'a':'part-1.safetensors','b':'part-2.safetensors'}}),encoding='utf-8')
        def lookup(model,name,**kwargs):
            return str(index) if name==index.name else str(self.root/name) if name=='part-1.safetensors' else None
        with synthetic_load(self.cache,1,lookup) as (transformer,_):
            with self.assertRaises(CacheSpaceError):ColabInterpreter(self.payload).load()
        transformer.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_local_only_without_weights_never_starts_a_download(self):
        with synthetic_load(self.cache,50) as (transformer,_):
            with self.assertRaisesRegex(RuntimeError,'ALLOW_MODEL_DOWNLOAD'):
                ColabInterpreter(dict(self.payload,allow_model_download=False)).load()
        transformer.AutoTokenizer.from_pretrained.assert_not_called()
        transformer.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_space_error_telemetry_survives_workflow_and_zip(self):
        def fail(_):
            with patch('src.llm_edit.colab_runtime.shutil.disk_usage',return_value=SimpleNamespace(total=10*GIB,used=9*GIB,free=GIB)):
                inspect_cache_storage(self.cache,'controlled-model',6,cached=False)
        with redirect_stdout(StringIO()):
            result=run_qwen_test(ROOT,self.root/'results',['qwen2.5-1.5b'],factory=fail,make_plots=False)
        with ZipFile(result['archive']) as archive:
            info=json.loads(archive.read('run-info.json'));state=info['models'][0]
        self.assertEqual(state['cache_storage']['cache_dir'],str(self.cache.resolve()))
        self.assertEqual(state['cache_storage']['free_bytes'],GIB)
        self.assertEqual(state['cache_storage']['minimum_free_bytes'],6*GIB)
        self.assertEqual(state['failure_kind'],'cache_space')

    def test_drive_specific_error_explains_local_cache_alternative(self):
        error=CacheSpaceError(dict(model='controlled',cache_dir='/content/drive/MyDrive/model-cache',free_bytes=0,minimum_free_bytes=35*GIB))
        self.assertIn("MODEL_CACHE_ROOT='/content/model-cache'",str(error))
        self.assertIn('Python-Sitzung neu starten',str(error))


if __name__=='__main__':unittest.main()
