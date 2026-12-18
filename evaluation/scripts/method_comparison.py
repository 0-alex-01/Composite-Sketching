"""Common real-image method comparison; unsupported and unavailable stay explicit."""
import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sys
import time
import textwrap
import csv

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from src.face_retrieval.dataset import read_rgb
from src.appearance.masks import detect_landmarks
from src.integrated_prototype.resources import require_ram

TASKS={
 'nose_wider':('Nase breiter','nose','width','increase','Make the entire nose wider.'),
 'nose_narrower':('Nase schmaler','nose','width','decrease','Make the entire nose narrower.'),
 'nose_shorter':('Nase kürzer','nose','height','decrease','Make the entire nose shorter.'),
 'lips_fuller':('Lippen voller','lips','thickness','increase','Make both lips fuller.'),
 'eyes_larger':('Augen größer','eyes','size','increase','Make both eyes slightly larger.'),
 'eye_spacing':('Augenabstand größer','eyes','spacing','increase','Increase the spacing between both eyes.'),
 'add_beard':('Bart hinzufügen','beard',None,None,'Add a natural full beard.'),
 'add_moustache':('Schnurrbart hinzufügen','beard',None,None,'Add a natural moustache, keeping the cheeks clean-shaven.'),
 'hair_color':('Braune Haare','hair',None,None,'Change only the hair color to brown.')}
METHODS={'warp':'Lokales Warping','maskgan-global':'MaskGAN global','maskgan-local':'MaskGAN lokal',
         'flux-fill':'FLUX Fill','flux-kontext':'FLUX Kontext','sdxl':'SDXL Inpainting'}
MODELS={}
LABELS={}


def cached_model(name,factory):
    if name not in MODELS:
        MODELS.clear()
        import gc;gc.collect()
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available():sys.modules['torch'].cuda.empty_cache()
        MODELS[name]=factory()
    return MODELS[name]


def common_mask(image,points,task,allow_download=False):
    region=TASKS[task][1]
    if region=='beard':
        from src.appearance.beard import creation_mask
        return creation_mask(image,points,part='moustache' if task=='add_moustache' else 'all')[0]
    if region=='hair':
        if not allow_download:
            from src.data_pipeline.occlusion import semantic_identity
            semantic_identity()
        from src.appearance.masks import MaskProvider
        return MaskProvider().generate(image,'hair')[0]
    from src.landmarks.mapping import build_annotations
    from src.llm_edit.catalog import spec_for
    annotations,_=build_annotations(points,image.size,(region,));mask=Image.new('L',image.size)
    draw=ImageDraw.Draw(mask)
    for r in annotations[region].values():
        contour=np.asarray(r['contour'] if region=='eyes' else r['points'])[list(range(8)) if region=='eyes' else list(spec_for(region).outline)]
        draw.polygon([tuple(p) for p in contour],fill=255)
    return mask.filter(ImageFilter.MaxFilter(31))


def execute(method,image,points,mask,task,seed,folder,allow_download,maskgan_checkpoint=None,*,prompt_override=None):
    title,region,operation,direction,prompt=TASKS[task]
    prompt=(prompt_override if prompt_override is not None else
            prompt+' Preserve the same person, all other features, skin texture and lighting.')
    if method=='warp':
        if operation is None:raise NotImplementedError('Neue Haarinhalte benötigen ein generatives Verfahren; Farbe separat kontrolliert.')
        from src.integrated_prototype.session import IntegratedSession,ExistingTools
        action=dict(tool='warp',region=region,operation=operation,direction=direction,intensity='medium',selection='all',reference='current')
        decision=dict(schema_version=1,status='edit',action=action,reason=None,question=None)
        session=IntegratedSession(folder,tools=ExistingTools(detect=lambda _:dict(pixel_xy=points.tolist())))
        stream=BytesIO();image.save(stream,format='PNG');session.load(stream.getvalue());session.prepare(decision);record=session.apply()
        return session.current,record
    if method.startswith('maskgan'):
        if task not in ('nose_wider','nose_narrower','lips_fuller','eyes_larger'):raise NotImplementedError('Keine passende semantische Maskenoperation; kein Textprompt-Ersatz.')
        require_ram(2_000_000_000,'MaskGAN und Segmentierung')
        import torch
        from src.segmentation.segmentation_utils import FaceSegmenter
        from src.maskgan.labels import convert_facer
        from src.maskgan.inference import MaskGAN,output_image
        from src.maskgan.edit_nose import edit_nose
        from src.maskgan.edit_lip import edit_lip
        from src.maskgan.edit_eye import edit_eye
        checkpoint=Path(maskgan_checkpoint) if maskgan_checkpoint else ROOT/'data/maskgan/checkpoints/label2face_512p/latest_net_G.pth'
        if not checkpoint.is_file():raise ValueError('MaskGAN-Checkpoint fehlt. Er wird nicht automatisch heruntergeladen.')
        if not allow_download:
            required=['mobilenet0.25_Final.pth','face_parsing.farl.celebm.main_ema_181500_jit.pt']
            if any(not (Path(torch.hub.get_dir())/'checkpoints'/p).is_file() for p in required):raise ValueError('FACER-Checkpoints fehlen im Torch-Hub-Cache.')
        import hashlib
        key=hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
        if key not in LABELS:
            segmenter=FaceSegmenter(device='cpu');labels=segmenter.segment(image,require_single=True,face_landmarks=points)
            LABELS[key]=convert_facer(np.asarray(labels),segmenter.parser.label_names);del segmenter
        labels=LABELS[key]
        target=edit_nose(labels,1.16 if task=='nose_wider' else .84) if task.startswith('nose_') else labels.copy()
        if task=='lips_fuller':
            for name in ('upper-lip','lower-lip'):target=edit_lip(target,name,height=1.16)
        if task=='eyes_larger':
            for name in ('left-eye','right-eye'):target=edit_eye(target,name,width=1.16,height=1.16)
        torch.manual_seed(seed);model=cached_model('maskgan',lambda:MaskGAN(checkpoint,device='cuda' if torch.cuda.is_available() else 'cpu'))
        pixels=torch.from_numpy(np.array(image)).permute(2,0,1).float()[None]/127.5-1
        raw=output_image(model.inference(target,labels,pixels))
        result=Image.composite(raw,image,mask) if method=='maskgan-local' else raw
        return result,dict(checkpoint=str(checkpoint),local_compositing=method=='maskgan-local',
            semantics='target labels, source labels, source RGB [-1,1]',seed_note='Deterministic generator: no noise input; seed is not a style parameter.')
    import torch
    if not torch.cuda.is_available():raise ValueError('CUDA fehlt; keine großen Gewichte geladen. Vorbereitetes Colab-Notebook verwenden.')
    if method.startswith('flux'):require_ram(32_000_000_000,'FLUX ohne Quantisierung (sonst vorhandene quantisierte Diagnose-Notebooks verwenden)')
    else:require_ram(6_000_000_000,'SDXL CPU-Offload')
    if method=='flux-fill':
        from src.inpainting.inpainting_utils import FluxInpainter
        mask_path=folder/'mask.pt';torch.save(torch.from_numpy((np.asarray(mask)>0).astype('uint8')),mask_path)
        model=cached_model(method,lambda:FluxInpainter(local_files_only=not allow_download))
        return model.inpaint(image,mask_path,prompt,seed=seed,num_inference_steps=50),dict(model='black-forest-labs/FLUX.1-Fill-dev',steps=50,seed=seed)
    if method=='flux-kontext':
        from src.kontext.kontext_utils import FluxKontextEditor
        model=cached_model(method,lambda:FluxKontextEditor(local_files_only=not allow_download,cpu_offload=True))
        return model.edit(image,prompt,seed=seed),dict(model='black-forest-labs/FLUX.1-Kontext-dev',mask_policy='global image-conditioned editing; no hard mask',seed=seed)
    from src.appearance.inpainting import SdxlInpainter
    from src.appearance.packages import request_for,write_request
    request=request_for(image,mask,'custom','custom',prompt,dict(seed=seed,steps=25,max_side=512,guidance=7.5,strength=.99))
    source=write_request(folder/'request.zip',image,mask,request)
    model=cached_model(method,lambda:SdxlInpainter(local_files_only=not allow_download))
    result=model.run(source,folder/'sdxl')
    return read_rgb(Path(result['folder'])/'result.png'),dict(request=request)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'evaluation/config.json')
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=['nose_wider','nose_narrower','nose_shorter','lips_fuller','eyes_larger','eye_spacing'])
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--maskgan-checkpoint',type=Path)
    parser.add_argument('--allow-model-download',action='store_true');args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8'));output=ROOT/'evaluation/results/methods';output.mkdir(parents=True,exist_ok=True)
    rows=[]
    contexts=[]
    for path in [ROOT/p for p in config['images']]:
        image=read_rgb(path).resize((512,512),Image.Resampling.LANCZOS);points=np.asarray(detect_landmarks(image)['pixel_xy'])
        masks={}
        for task in args.tasks:
            try:masks[task]=common_mask(image,points,task,args.allow_model_download)
            except Exception as error:masks[task]=str(error)
        contexts.append((path,image,points,masks))
    for method in args.methods:
        for path,image,points,masks in contexts:
            for task in args.tasks:
                mask=masks[task]
                folder=output/path.stem/task/method;folder.mkdir(parents=True,exist_ok=True)
                row=dict(image=path.name,task=task,method=method,seed=args.seed,resolution=[512,512])
                start=time.perf_counter()
                try:
                    if not isinstance(mask,Image.Image):raise ValueError('Gemeinsame Vergleichsmaske fehlt: '+str(mask))
                    result,details=execute(method,image,points,mask,task,args.seed,folder,args.allow_model_download,args.maskgan_checkpoint)
                    result.save(folder/'result.png');image.save(folder/'original.png');mask.save(folder/'common-mask.png')
                    diff=abs(np.asarray(result).astype(float)-np.asarray(image).astype(float));inside=np.asarray(mask)>0
                    row.update(status='executed',seconds=time.perf_counter()-start,details=details,inside_mae=float(diff[inside].mean()),outside_mae=float(diff[~inside].mean()))
                except NotImplementedError as error:row.update(status='N/A',reason=str(error))
                except Exception as error:row.update(status='unavailable_or_failed',reason=str(error))
                rows.append(row);(output/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');print(row['image'],task,method,row['status'],flush=True)
                import gc;gc.collect()
                if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available():sys.modules['torch'].cuda.empty_cache()
    # One common figure per task; missing methods are labeled, never simulated.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for task in args.tasks:
        fig,axes=plt.subplots(len(config['images']),len(args.methods)+1,figsize=(3*(len(args.methods)+1),3*len(config['images'])),squeeze=False)
        fig.subplots_adjust(left=.01,right=.99,top=.9,bottom=.02,wspace=.10,hspace=.22)
        for i,path in enumerate([ROOT/p for p in config['images']]):
            axes[i,0].imshow(read_rgb(path).resize((512,512),Image.Resampling.LANCZOS));axes[i,0].set_title('Original '+path.name)
            for j,method in enumerate(args.methods,1):
                row=next(r for r in rows if r['image']==path.name and r['task']==task and r['method']==method)
                result=output/path.stem/task/method/'result.png'
                if row['status']=='executed':axes[i,j].imshow(read_rgb(result))
                else:axes[i,j].text(.5,.5,'N/A' if row['status']=='N/A' else 'Nicht ausgeführt\n'+textwrap.fill(row['reason'][:125],28),ha='center',va='center',fontsize=9)
                axes[i,j].set_title(METHODS[method])
        for ax in axes.ravel():ax.axis('off')
        fig.suptitle(TASKS[task][0]+' · gemeinsamer Eingang 512×512 · Seed '+str(args.seed),fontsize=17)
        for extension in ('.png','.pdf'):fig.savefig(output/(task+extension),dpi=220,bbox_inches='tight')
        plt.close(fig)
    fields=['image','task','method','status','seconds','inside_mae','outside_mae','reason','seed']
    with (output/'results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
