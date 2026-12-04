"""Repeatable CPU-only positive/negative mask inspection. Never edits a face."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import tempfile

import numpy as np
from PIL import Image,ImageDraw
from .masks import MaskProvider
from .service import digest,AppearanceService,mask_payload

ROOT=Path(__file__).resolve().parents[2]
CASES=(
    ('05555','beard','negative','Kein Bart: falscher Kandidat darf nicht ungeprüft entfernt werden.'),
    ('05333','beard','positive','Echter Schnurrbart, kein pauschales Aussortieren.'),
    ('05992','beard','positive','Echter Vollbart, brauchbare zusammenhängende Kontur.'),
    ('05988','beard','positive','Kurzer echter Bart: schwache Kandidaten nicht pauschal verwerfen.'),
    ('05797','beard','negative','Bartloses Vergleichsgesicht.'),
    ('05102','hair','positive','Echte Haare; Stirnband und Haut möglichst aussparen.'),
    ('05002','hair','positive','Echte Haare vor einfachem Hintergrund.'),
    ('05797','hair','positive','Echte dunkle Haare; Brille und Hintergrund aussparen.'),
    ('05757','hair','negative','Weitgehend kahler Kopf; keine große erfundene Haarfläche.'),
    ('05555','hair','occluded','Hut ist keine Haarfläche; niedrige Sichtbarkeit prüfen.'),
)


def verify_gate(image,mask,meta,region,positive):
    """Use actual predicted pixels through the real job guard, without a GPU."""
    from io import BytesIO
    from types import SimpleNamespace
    class ForbiddenGpu:
        calls=0
        def run(self,*args):
            self.calls+=1;raise AssertionError('Unchecked detection reached the GPU.')
    with tempfile.TemporaryDirectory(prefix='detection-gate-') as folder:
        provider=SimpleNamespace(generate=lambda *a,**kw:(mask,meta));remote=ForbiddenGpu()
        service=AppearanceService(folder,provider=provider,remote=remote)
        try:
            stream=BytesIO();image.save(stream,format='PNG');ident=service.upload(stream.getvalue())['image_id']
            payload=dict(image_id=ident,revision=0,region=region)
            def wait(job):
                until=time.monotonic()+20
                while time.monotonic()<until:
                    state=service.state(job['id'])
                    if state['status']!='running':return state
                    time.sleep(.02)
                raise ValueError('Prüfauftrag antwortet nicht.')
            wait(service.submit(dict(payload,action='mask')))
            operation='remove_beard' if region=='beard' else 'hairstyle'
            job=dict(payload,action='inpaint',mask=mask_payload(mask),operation=operation,
                prompt='A clean-shaven face.' if region=='beard' else 'Short natural hair.')
            blocked=wait(service.submit(job))
            result=dict(unreviewed_blocked=blocked['status']=='error' and 'bestätigen' in blocked.get('error','') and remote.calls==0)
            if positive:
                token=service.review_mask(dict(payload,mask=mask_payload(mask),confirmed=True))['review_token']
                exported=wait(service.submit(dict(job,action='export_inpaint',review_token=token)))
                result['confirmed_export']=exported['status']=='done'
            return result
        finally:service.close()


def run(output,provider=None):
    folder=Path(output);folder.mkdir(parents=True,exist_ok=True)
    provider=provider or MaskProvider();results=[]
    sheet=Image.new('RGB',(640,345*len(CASES)),'white');draw=ImageDraw.Draw(sheet)
    for row,(name,region,expected,note) in enumerate(CASES):
        image=Image.open(ROOT/f'data/segmentation_test/{name}.png').convert('RGB')
        started=time.perf_counter();record=dict(image=name,region=region,expected=expected,note=note,
            image_sha256=digest(image))
        try:
            mask,meta=provider.generate(image,region)
            record.update(mask=meta,pixels=int(np.count_nonzero(mask)),
                area_fraction=round(float((np.asarray(mask)>0).mean()),6),
                review_required=meta.get('review_required') is True)
            record.update(verify_gate(image,mask,meta,region,expected=='positive'))
            mask.save(folder/f'{name}-{region}-mask.png')
            overlay=Image.blend(image,Image.composite(Image.new('RGB',image.size,'#f04155'),image,mask),.48)
        except ValueError as error:
            (folder/f'{name}-{region}-mask.png').unlink(missing_ok=True)
            record.update(pixels=0,rejected=True,error=str(error),review_required=True)
            overlay=image
        record['seconds']=round(time.perf_counter()-started,3);results.append(record)
        for column,picture in enumerate((image,overlay)):
            sheet.paste(picture.resize((320,320)),(320*column,345*row))
        draw.text((5,345*row+322),f'{name} {region} {expected}: {record["pixels"]} px; review={record["review_required"]}',fill='black')
        print(json.dumps(record,ensure_ascii=False),flush=True)
    report=dict(type='appearance-detection-check-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        model_changes=False,images_edited=False,results=results,
        note='Keine Ground-Truth-IoU. Positive/negative Bilder und Masken visuell prüfen; Review-Gate separat technisch testen.')
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    sheet.save(folder/'comparison.png');return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.cache/detection_check'))
    args=parser.parse_args();run(args.output)


if __name__=='__main__':main()
