"""Checkpoint discovery/upload preparation uses temporary fake files, no downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from evaluation.scripts.method_checkpoints import resolve_maskgan_checkpoint


class MethodCheckpointTests(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name);self.cache=self.root/'cache'

    def resolve(self,path=None,roots=()):
        return resolve_maskgan_checkpoint(path,roots=roots,cache_dir=self.cache)

    def test_existing_project_layout_is_found_without_a_weights_folder(self):
        checkpoint=self.root/'project/data/maskgan/checkpoints/label2face_512p/latest_net_G.pth'
        checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'controlled weights')
        self.assertEqual(self.resolve(roots=[self.root/'project']),checkpoint.resolve())
        with self.assertRaises(FileNotFoundError):self.resolve(self.root/'wrong.pth',roots=[self.root/'project'])

    def test_uploaded_checkpoint_is_reused_and_ambiguous_weights_are_not_chosen_silently(self):
        checkpoint=self.cache/'upload/latest_net_G.pth';checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'controlled weights');self.assertEqual(self.resolve(),checkpoint.resolve())
        second=self.cache/'weights/latest_net_G.pth';second.parent.mkdir();second.write_bytes(b'other weights')
        with self.assertRaisesRegex(ValueError,'Mehrere'):self.resolve()

    def test_official_zip_extracts_only_the_checkpoint_and_reuses_local_copy(self):
        archive=self.root/'maskgan_checkpoints.zip'
        with ZipFile(archive,'w') as stream:
            stream.writestr('checkpoints/label2face_512p/latest_net_G.pth',b'controlled checkpoint')
            stream.writestr('../../should-not-exist.py',b'no execution')
        result=self.resolve(archive)
        self.assertTrue(result.is_relative_to(self.cache));self.assertEqual(result.read_bytes(),b'controlled checkpoint')
        self.assertEqual(self.resolve(roots=[self.root]),result)
        self.assertFalse((self.root/'should-not-exist.py').exists())
        self.assertEqual(sorted(p.name for p in self.cache.rglob('*') if p.is_file()),['latest_net_G.pth'])

    def test_zip_with_multiple_generators_is_rejected(self):
        archive=self.root/'ambiguous.zip'
        with ZipFile(archive,'w') as stream:
            stream.writestr('a/latest_net_G.pth',b'a');stream.writestr('b/latest_net_G.pth',b'b')
        with self.assertRaisesRegex(ValueError,'genau einen'):self.resolve(archive)

    def test_missing_weights_explain_the_local_file_and_do_not_create_caches(self):
        with self.assertRaisesRegex(FileNotFoundError,'Dateiauswahl'):self.resolve(roots=[self.root])
        self.assertFalse(self.cache.exists())


if __name__=='__main__':unittest.main()
