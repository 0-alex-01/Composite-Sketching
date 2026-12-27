"""Compare a separately generated model PNG against a bound laboratory request.

No weights are loaded. The raw candidate and protected composite are both kept;
the declared model/seed are labels supplied by the experimenter, not attested inference.
"""
import argparse
from io import BytesIO
import json
import time
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image
from src.appearance.packages import load_request
from src.appearance.variants import read_batch
from src.appearance.service import read_image,save_result


def compare(request_path,candidate_path,output,*,model_label,seed=None):
    if not isinstance(model_label,str) or not model_label.strip() or len(model_label)>200:
        raise ValueError('Modellbezeichnung mit 1 bis 200 Zeichen angeben.')
    with ZipFile(request_path) as archive:is_batch='batch.json' in archive.namelist()
    if is_batch:
        sources=[load_request(BytesIO(content)) for _,content in read_batch(request_path)]
        choices=[item for item in sources if item[2]['parameters']['seed']==seed]
        if len(choices)!=1:raise ValueError('Bei Dreierpaketen einen enthaltenen --seed wählen.')
        original,mask,reference=choices[0]
    else:
        original,mask,reference=load_request(request_path)
        if seed is not None and seed!=reference['parameters']['seed']:raise ValueError('Seed stimmt nicht mit dem Referenzauftrag überein.')
    raw=read_image(Path(candidate_path).read_bytes())
    if raw.size!=original.size:raise ValueError('Modellausgabe muss zur Arbeitsauflösung passen; kein stilles Skalieren.')
    started=time.perf_counter()
    changed=np.any(np.asarray(raw)!=np.asarray(original),axis=2)
    outside=np.asarray(mask)==0
    result=Image.composite(raw,original,mask)
    recorded=dict(backend='external-model-comparison-v1',declared_model=model_label.strip(),
        provenance='external PNG; model identity and generation parameters not independently verified',
        reference_request=reference,seconds_scope='local comparison/compositing; excludes model inference',raw_changed_pixels=int(changed.sum()),
        raw_changed_outside_mask=int((changed&outside).sum()),pixel_protection='composite with reviewed request mask')
    folder=Path(output)/uuid4().hex
    metrics=save_result(folder,original,original,mask,result,recorded,time.perf_counter()-started)
    # No measured inference time is available for an imported PNG.
    recorded['inference_seconds']=None
    (folder/'request.json').write_text(json.dumps(recorded,ensure_ascii=False,indent=2),encoding='utf8')
    raw.save(folder/'raw.png')
    with ZipFile(folder/'bundle.zip','w',ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if path.suffix!='.zip':archive.write(path,path.name)
    return dict(folder=str(folder),metrics=metrics,raw_changed_outside_mask=recorded['raw_changed_outside_mask'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--model-label',required=True)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--output',type=Path,default=Path('.cache/model_comparison'))
    args=parser.parse_args()
    print(json.dumps(compare(args.request,args.candidate,args.output,model_label=args.model_label,seed=args.seed),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
