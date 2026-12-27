"""Verify supplied method ZIPs and recalculate descriptive data, without inference.

Run from the repository root with .venv/Scripts/python.exe and this file's path.
Only JSON, CSV and images are read; code inside the archives is never executed.
"""
from collections import Counter,defaultdict
import csv
import hashlib
from io import BytesIO,StringIO
import json
from pathlib import Path
import statistics
from zipfile import ZipFile

import numpy as np
from PIL import Image

OUTPUT=Path(__file__).resolve().parent
ROOT=OUTPUT.parents[2]
INPUT=ROOT/'evaluation/model_stuff'
SOURCES={
    'warp':'warp-20261218T120955691135Z.zip',
    'maskgan':'maskgan-20261218T125849749058Z.zip',
    'sdxl':'sdxl-20261218T115608520896Z.zip',
    'flux-fill':'flux-fill-20261218T183941695786Z.zip',
    'flux-kontext':'flux-kontext-20261218T132546071850Z.zip',
}
COLLECTION='20261218T202234496850Z.zip'


def sha(data):return hashlib.sha256(data).hexdigest()


def pixels(archive,name):
    with Image.open(BytesIO(archive.read(name))) as image:return np.asarray(image).copy()


def write_csv(name,rows):
    with (OUTPUT/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    reference=None;metadata={};cases=[];run_rows={};summaries=[]
    for profile,name in SOURCES.items():
        path=INPUT/name
        with ZipFile(path) as archive:
            assert archive.testzip() is None,name
            run=json.loads(archive.read('run.json'));manifest=json.loads(archive.read('shared/manifest.json'))
            assert run['profile']==profile and run['status']=='completed'
            assert sha(json.dumps({k:v for k,v in manifest.items() if k!='experiment_sha256'},sort_keys=True).encode())==manifest['experiment_sha256']
            assert run['experiment_sha256']==manifest['experiment_sha256']
            identity=(run['source_sha256'],manifest)
            if reference is None:reference=identity
            assert identity==reference,'Source, protocol, images or masks differ'
            for relative,expected in manifest['files'].items():assert sha(archive.read('shared/'+relative))==expected
            metadata[profile]=dict(archive=name,archive_sha256=sha(path.read_bytes()),
                created_utc=run['created_utc'],source_sha256=run['source_sha256'],
                experiment_sha256=run['experiment_sha256'],environment=run['environment'],
                model_metadata=run['model_metadata'],status_counts=dict(Counter(r['status'] for r in run['results'])))
            groups=defaultdict(list)
            for row in run['results']:
                key=(row['image'],row['prompt_id'],row['method']);assert key not in run_rows
                run_rows[key]=row
                if row['status']!='executed':continue
                assert sha(archive.read(row['result']))==row['result_sha256']
                original=pixels(archive,'shared/'+row['image']+'/original.png')
                result=pixels(archive,row['result']);mask=pixels(archive,'shared/'+row['image']+'/'+row['prompt_id']+'-mask.png')
                assert result.shape==original.shape==(512,512,3)
                diff=np.abs(result.astype(float)-original.astype(float));inside=mask>0
                inner=float(diff[inside].mean());outer=float(diff[~inside].mean())
                assert abs(inner-row['inside_mae'])<1e-10 and abs(outer-row['outside_mae'])<1e-10
                if row['method'] in ('maskgan-local','sdxl','flux-fill'):assert outer==0
                case=dict(image=row['image'],prompt_id=row['prompt_id'],method=row['method'],
                    status=row['status'],seconds=row['seconds'],inside_mae=inner,outside_mae=outer,
                    changed_outside_fraction=float(np.any(result!=original,axis=2)[~inside].mean()))
                cases.append(case);groups[row['method']].append(case)
                if profile=='sdxl':
                    request=row['details']['request'];assert request['inference_size']==[1024,1024]
                    assert request['operation']==('add_beard' if row['prompt_id']=='M03' else 'custom')
            for method,rows in groups.items():
                summaries.append(dict(method=method,count=len(rows),median_seconds=statistics.median(r['seconds'] for r in rows),
                    minimum_seconds=min(r['seconds'] for r in rows),maximum_seconds=max(r['seconds'] for r in rows),
                    model_load_seconds=run['model_metadata']['model_load_seconds'],
                    timing_note='Includes segmentation only for first global task per image; local task reuses cached labels.' if profile=='maskgan' else 'Main model loading excluded; case preparation and result saving included.'))
    with ZipFile(INPUT/COLLECTION) as archive:
        assert archive.testzip() is None
        selected=json.loads(archive.read('selection.json'));assert set(selected)==set(SOURCES)
        rows=list(csv.DictReader(StringIO(archive.read('results.csv').decode('utf-8-sig'),newline='')))
        assert len(rows)==len(run_rows)==54
        for profile,choice in selected.items():
            assert choice['source_sha256']==metadata[profile]['source_sha256']
            assert choice['created_utc']==metadata[profile]['created_utc']
            assert choice['model_metadata']==metadata[profile]['model_metadata']
        for row in rows:
            original=run_rows[(row['image'],row['prompt_id'],row['method'])]
            assert row['status']==original['status']
            if original['status']=='executed':
                assert float(row['seconds'])==original['seconds']
                assert sha(archive.read(f"images/{row['image']}/{row['prompt_id']}/{row['method']}.png"))==original['result_sha256']
        collection=dict(archive=COLLECTION,archive_sha256=sha((INPUT/COLLECTION).read_bytes()),
            cells=len(rows),status_counts=dict(Counter(r['status'] for r in rows)))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write_csv('runtime-summary.csv',summaries);write_csv('verified-cases.csv',cases)
    result=dict(scope='Descriptive reanalysis of supplied runs; no new model inference or automatic visual-quality score.',
        protocol=reference[1]['protocol'],images=reference[1]['images'],runs=metadata,collection=collection,
        runtime_summary=summaries,verification='ZIP CRCs; input/result SHA-256; same source/protocol/images/masks; collection matches selected runs; pixel metrics recalculated.')
    (OUTPUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for row in summaries:print(row['method'],row['count'],'cases; median',round(row['median_seconds'],3),'s')
    print('Verified:',len(cases),'executed results;',collection['status_counts'])


if __name__=='__main__':main()
