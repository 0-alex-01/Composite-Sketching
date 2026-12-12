from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from src.integrated_prototype.model_pool import ModelPool,ManagedActions,ManagedInpainter,preload_models


class PreloadTests(unittest.TestCase):
    def test_resident_sdxl_moves_pipeline_to_gpu_without_cpu_offload(self):
        from src.appearance.inpainting import SdxlInpainter
        pipeline=Mock()
        diffusers=SimpleNamespace(AutoPipelineForInpainting=SimpleNamespace(from_pretrained=Mock(return_value=pipeline)))
        torch=SimpleNamespace(float16='fp16',cuda=SimpleNamespace(is_available=lambda:True))
        with patch.dict('sys.modules',{'torch':torch,'diffusers':diffusers}):
            engine=SdxlInpainter(cpu_offload=False,local_files_only=True)
            engine.load();engine.load()
        pipeline.to.assert_called_once_with('cuda')
        pipeline.enable_model_cpu_offload.assert_not_called()
        diffusers.AutoPipelineForInpainting.from_pretrained.assert_called_once()

    def test_models_survive_search_and_switches_without_loading_again(self):
        pool=ModelPool(retain=True)
        qwen=Mock(return_value=SimpleNamespace(model=object()))
        sdxl=Mock(return_value=SimpleNamespace(pipeline=SimpleNamespace(remove_all_hooks=Mock())))
        for name,factory in [('qwen:test',qwen),('sdxl',sdxl),('retrieval:test',lambda:SimpleNamespace(model=object()))]:
            with pool.lease(name,factory):pass
        pool.release('retrieval:test')
        self.assertTrue(pool.is_loaded('qwen:test'));self.assertTrue(pool.is_loaded('sdxl'))
        for name,factory in [('qwen:test',qwen),('sdxl',sdxl)]:
            with pool.lease(name,factory):pass
        self.assertEqual(qwen.call_count,1);self.assertEqual(sdxl.call_count,1)
        pool.close()
        self.assertFalse(pool.resident);self.assertIsNone(pool.model)

    def test_preloaded_adapters_reuse_actual_factory_results(self):
        pool=ModelPool(retain=True)
        actions=ManagedActions(pool,model_profile='qwen3-4b')
        painter=ManagedInpainter(pool)
        language=Mock();language.interpret.return_value=({}, {})
        image=Mock()
        with patch('src.face_actions.runtime.load_engine',return_value=language) as load,patch('src.appearance.inpainting.SdxlInpainter',return_value=image) as create:
            actions.preload();painter.preload();actions.interpret('Nase länger');painter.run('source','output')
            load.assert_called_once();create.assert_called_once_with(local_files_only=True,cpu_offload=False)
            image.load.assert_called_once();image.run.assert_called_once()
        pool.close()

    def test_insufficient_gpu_fails_before_loading_either_model(self):
        pool=ModelPool(retain=True)
        actions=Mock();actions.payload={'model_profile':'qwen3-14b'}
        painter=Mock()
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,mem_get_info=lambda:(14*1024**3,16*1024**3)))
        with patch.dict('sys.modules',{'torch':torch}):
            with self.assertRaisesRegex(ValueError,'21.5 GiB'):preload_models(pool,actions,painter)
        actions.preload.assert_not_called();painter.preload.assert_not_called()

    def test_preload_failure_releases_previously_loaded_models(self):
        pool=ModelPool(retain=True)
        actions=Mock();actions.payload={'model_profile':'qwen3-4b'}
        actions.preload.side_effect=lambda:pool.resident.update({'qwen':SimpleNamespace(model=object())})
        painter=Mock();painter.preload.side_effect=RuntimeError('load failed')
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,mem_get_info=lambda:(30*1024**3,40*1024**3),empty_cache=lambda:None))
        with patch.dict('sys.modules',{'torch':torch}),patch('src.integrated_prototype.resources.require_ram'):
            with self.assertRaisesRegex(RuntimeError,'load failed'):preload_models(pool,actions,painter,progress=lambda _:None)
        self.assertFalse(pool.resident);self.assertIsNone(pool.model)
