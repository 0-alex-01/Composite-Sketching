"""Two small subsets of real FFHQ images; modify only private fixture copies."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_pipeline.prepare import prepare
from PIL import Image


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    source=ROOT.parent/'data/05000'
    files=sorted(source.glob('*.png'))[:8]
    if len(files)!=8:raise ValueError('Acht echte FFHQ-Dateien unter ../data/05000 erforderlich.')
    original={str(path):sha(path) for path in files}
    output=ROOT/'.cache/final-validation/incremental';output.mkdir(parents=True,exist_ok=True)
    fixture=output/('fixture-'+uuid4().hex[:8]);fixture.mkdir()
    data=fixture/'daten';(data/'00000').mkdir(parents=True)
    for path in files[:4]:shutil.copy2(path,data/'00000'/path.name)
    first=prepare(data,fixture/'manifest')
    (data/'01000').mkdir()
    for path in files[4:]:shutil.copy2(path,data/'01000'/path.name)
    changed=data/'00000'/files[0].name
    with Image.open(changed) as opened:image=opened.convert('RGB')
    value=image.getpixel((0,0));image.putpixel((0,0),((value[0]+1)%256,value[1],value[2]));image.save(changed)
    second=prepare(data,fixture/'manifest');third=prepare(data,fixture/'manifest')
    assert first['statistics']['filtered']==4
    assert second['statistics']['filtered']==5 and second['statistics']['cache_hits']==3
    assert third['statistics']['filtered']==0 and third['statistics']['cache_hits']==8
    assert all(sha(Path(path))==fingerprint for path,fingerprint in original.items())
    report=dict(kind='real_FFHQ_real_MediaPipe',first=first['statistics'],second=second['statistics'],third=third['statistics'],
                original_sha256_unchanged=True,source_fingerprints=original,
                embeddings='Not run with real weights: text-image models absent. Incremental vectors covered by separate encoder-contract tests.')
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
