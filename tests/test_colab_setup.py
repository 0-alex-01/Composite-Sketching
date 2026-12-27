import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from src.integrated_prototype.colab_setup import install_environment,configure_caches
from src.integrated_prototype.colab_data import stage_images,staging_root


class ColabSetupTests(unittest.TestCase):
    def test_exact_notebook_install_cell_survives_kernel_restart(self):
        from src.integrated_prototype.final_colab import environment_cell
        with TemporaryDirectory() as folder:
            cell=environment_cell(['pillow==12.3.0']).replace("'/content/composite-setup'",repr(folder))
            runner=Mock(return_value=SimpleNamespace(returncode=0))
            with patch('subprocess.run',runner),patch('os.getpid',return_value=100),patch('signal.SIGKILL',9,create=True), \
                    patch('os.kill',side_effect=SystemExit('restart')) as restart:
                with self.assertRaises(SystemExit):exec(compile(cell,'install-cell','exec'),{})
                restart.assert_called_once()
            self.assertEqual(runner.call_count,2)
            with patch('subprocess.run',runner),patch('os.getpid',return_value=101),patch('os.kill') as restart:
                exec(compile(cell,'install-cell','exec'),{})
                restart.assert_not_called()
            self.assertEqual(runner.call_count,2)

    def test_install_restart_reuses_verified_environment_without_reinstall_loop(self):
        with TemporaryDirectory() as folder:
            runner=Mock(return_value=SimpleNamespace(returncode=0))
            versions={'torch':'2.11.0+cu128','torchvision':'0.26.0+cu128','numpy':'2.0.2'}
            result=install_environment(['pillow==12.3.0'],folder,run=runner,versions=versions,pid=100)
            self.assertTrue(result['restart']);self.assertEqual(runner.call_count,2)
            constraints=(Path(folder)/'constraints.txt').read_text()
            self.assertIn('torch==2.11.0+cu128',constraints)
            self.assertIn('numpy==2.0.2',constraints)
            self.assertTrue(install_environment(['pillow==12.3.0'],folder,run=runner,versions=versions,pid=100)['restart'])
            self.assertFalse(install_environment(['pillow==12.3.0'],folder,run=runner,versions=versions,pid=101)['restart'])
            self.assertEqual(runner.call_count,2)
            install_environment(['pillow==12.3.0'],folder,run=runner,versions=dict(versions,pillow='changed'),pid=102)
            self.assertEqual(runner.call_count,4)

    def test_failed_install_or_import_never_marks_environment_ready(self):
        for codes in ([1],[0,1]):
            with self.subTest(codes=codes),TemporaryDirectory() as folder:
                runner=Mock(side_effect=[SimpleNamespace(returncode=code) for code in codes])
                with self.assertRaises(RuntimeError):install_environment(['example'],folder,run=runner,versions={},pid=100)
                self.assertFalse((Path(folder)/'environment.json').exists())

    def test_explicit_hf_override_and_absent_cache_are_configured(self):
        with TemporaryDirectory() as folder,patch.dict(os.environ,{'HF_HUB_CACHE':'wrong'}), \
                patch.dict('sys.modules',{'huggingface_hub.constants':None}):
            paths=configure_caches(folder)
            self.assertEqual(os.environ['HF_HUB_CACHE'],str(paths['HF_HUB_CACHE']))
            self.assertTrue(paths['HF_HUB_CACHE'].is_dir())

    def test_stages_entire_dataset_incrementally_and_preserves_originals(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/'drive/daten';source.mkdir(parents=True)
            local=staging_root(source,Path(folder)/'local')
            for number in range(13):(source/f'{number:05}.png').write_bytes(bytes([number])*20)
            original={path.name:path.read_bytes() for path in source.iterdir()}
            first=stage_images(source,local,reserve_bytes=0,progress=lambda _:None)
            self.assertEqual(first['discovered'],13);self.assertEqual(first['copied'],13)
            self.assertEqual(stage_images(source,local,reserve_bytes=0,progress=lambda _:None)['copied'],0)
            (source/'00013.png').write_bytes(b'new')
            (source/'00000.png').write_bytes(b'changed-size')
            second=stage_images(source,local,reserve_bytes=0,progress=lambda _:None)
            self.assertEqual(second['copied'],2);self.assertEqual(second['reused'],12)
            for name,data in original.items():
                if name!='00000.png':self.assertEqual((source/name).read_bytes(),data)
            for path in source.iterdir():
                self.assertEqual(path.read_bytes(),(local/path.name).read_bytes())
                self.assertEqual(path.stat().st_mtime_ns,(local/path.name).stat().st_mtime_ns)
            (source/'00013.png').unlink()
            self.assertEqual(stage_images(source,local,reserve_bytes=0,progress=lambda _:None)['removed_local'],1)
            self.assertFalse((local/'00013.png').exists())

    def test_copy_failure_can_resume_and_never_touches_source(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/'drive';source.mkdir();(source/'a.png').write_bytes(b'original')
            destination=Path(folder)/'local'
            with patch('src.integrated_prototype.colab_data.shutil.copyfile',side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):stage_images(source,destination,reserve_bytes=0)
            self.assertEqual((source/'a.png').read_bytes(),b'original')
            self.assertEqual(stage_images(source,destination,reserve_bytes=0,progress=lambda _:None)['copied'],1)

    def test_disk_shortage_does_not_copy_or_alter_originals(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/'drive';source.mkdir();(source/'a.png').write_bytes(b'original')
            with patch('src.integrated_prototype.colab_data.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(ValueError,'STAGE_IMAGES=False'):
                    stage_images(source,Path(folder)/'local',reserve_bytes=0)
            self.assertEqual((source/'a.png').read_bytes(),b'original')


if __name__=='__main__':unittest.main()
