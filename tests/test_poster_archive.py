from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import json

from evaluation.scripts.poster_archive import make_archive,make_review_archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'blind';self.source.mkdir()
        (self.source/'annotations.csv').write_text('rating\nerfüllt\n',encoding='utf-8')
        (self.source/'tasks.json').write_text('{}')
        self.destination=self.root/'review.zip'
    def test_google_references_are_skipped_and_csv_is_unchanged(self):
        (self.source/'annotations.gsheet').write_text('native Google document')
        (self.source/'notes.gdoc').write_text('native Google document')
        original=(self.source/'annotations.csv').read_bytes();messages=[]
        original_write=ZipFile.write
        def guarded_write(archive,path,*args,**kwargs):
            if Path(path).suffix in ('.gsheet','.gdoc'):raise OSError(95,'Operation not supported')
            return original_write(archive,path,*args,**kwargs)
        with patch.object(ZipFile,'write',guarded_write):
            result=make_archive(self.source,self.destination,required=('annotations.csv',),progress=messages.append)
        with ZipFile(result) as archive:
            self.assertEqual(set(archive.namelist()),{'annotations.csv','tasks.json'})
            self.assertEqual(archive.read('annotations.csv'),original)
        self.assertTrue((self.source/'annotations.gsheet').exists());self.assertEqual(len(messages),1)
    def test_read_failure_of_real_file_is_not_ignored_and_preserves_old_archive(self):
        self.destination.write_bytes(b'previous archive')
        with patch.object(ZipFile,'write',side_effect=OSError(95,'real file unreadable')):
            with self.assertRaises(OSError):make_archive(self.source,self.destination)
        self.assertEqual(self.destination.read_bytes(),b'previous archive')
        self.assertFalse(self.destination.with_suffix('.zip.tmp').exists())
    def test_google_sheet_does_not_replace_required_csv(self):
        (self.source/'annotations.csv').unlink();(self.source/'annotations.gsheet').write_text('reference')
        with self.assertRaisesRegex(ValueError,'als CSV exportieren'):
            make_archive(self.source,self.destination,required=('annotations.csv',))
        self.assertFalse(self.destination.exists())
    def test_empty_review_and_missing_images_cannot_be_downloaded(self):
        (self.source/'tasks.json').write_text(json.dumps({'tasks':[]}))
        with self.assertRaisesRegex(ValueError,'Keine Bewertungsbilder'):make_review_archive(self.source,self.destination)
        (self.source/'tasks.json').write_text(json.dumps({'tasks':[{'task_id':'one','image':'images/one.jpg'}]}))
        with self.assertRaisesRegex(ValueError,'Bild fehlt|bild fehlt'):make_review_archive(self.source,self.destination)
        self.assertFalse(self.destination.exists())
    def test_review_requires_csv_task_rows_and_exports_existing_images(self):
        (self.source/'images').mkdir();(self.source/'images/one.jpg').write_bytes(b'test image fixture')
        (self.source/'tasks.json').write_text(json.dumps({'tasks':[{'task_id':'one','image':'images/one.jpg'}]}))
        with self.assertRaisesRegex(ValueError,'Bewertungszeilen fehlen'):make_review_archive(self.source,self.destination)
        (self.source/'annotations.csv').write_text('task_id,rating\none,\n')
        make_review_archive(self.source,self.destination)
        with ZipFile(self.destination) as archive:self.assertIn('images/one.jpg',archive.namelist())
    def test_blind_export_excludes_private_key_and_full_export_can_include_gallery(self):
        (self.root/'private').mkdir();(self.root/'private/key.json').write_text('secret')
        gallery=self.root/'manifest.json';gallery.write_text('gallery')
        make_archive(self.source,self.destination,extra_files=[(gallery,'gallery/manifest.json')])
        with ZipFile(self.destination) as archive:
            self.assertNotIn('private/key.json',archive.namelist())
            self.assertEqual(archive.read('gallery/manifest.json'),b'gallery')


if __name__=='__main__':unittest.main()
