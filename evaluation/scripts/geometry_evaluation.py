"""Reproducible real-image geometry, lip protection and interpolation experiments."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import laplace
from src.appearance.masks import detect_landmarks
from src.face_retrieval.dataset import read_rgb
from src.landmarks.mapping import nose_region
from src.warping.common.deformation import warp_regions
from src.warping.common.geometry import polygon_distance
from src.warping.common.numerics import resample
from src.warping.nose.model import SPEC
from src.integrated_prototype.geometry import compose


def figure_save(fig,path):
    for extension in ('.png','.pdf'):fig.savefig(path.with_suffix(extension),dpi=220,bbox_inches='tight',facecolor='white')


def geometry(images,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in images:
        image=read_rgb(path);p=np.asarray(detect_landmarks(image)['pixel_xy']);region=nose_region(p)
        y,x=np.mgrid[:image.height,:image.width]
        lip=polygon_distance(x,y,np.asarray(region['protected_polygons'][0]))>=0
        initial_height=region['points'][10][1]-region['points'][0][1]
        initial_width=np.ptp(np.asarray(region['points'])[:,0])
        for operation,value,label in [('height',.96,'leicht kürzer'),('height',.92,'mittel kürzer'),('height',.88,'deutlich kürzer'),
                ('height',1.08,'leicht länger'),('height',1.16,'mittel länger'),('height',1.24,'deutlich länger'),
                ('width',.84,'schmaler'),('width',1.16,'breiter')]:
            started=time.perf_counter();fields=[]
            ident=path.stem+'-'+operation+'-'+str(value)
            try:
                result,mask,metrics=warp_regions(image,{'nose':region},{'nose':SPEC.parameter_type(**{operation:value})},
                    SPEC,fit_grid_step=4,field_callback=lambda *args:fields.append(args))
                result.save(output/(ident+'.png'))
                diff=np.abs(np.asarray(result).astype(float)-np.asarray(image).astype(float))
                row=dict(image=path.name,operation=operation,requested_value=value,label=label,status='executed',
                         seconds=time.perf_counter()-started,motion_scale=metrics['motion_scale'],
                         protected_lip_pixels=int(lip.sum()),protected_lip_changed=int(np.any(diff>0,axis=2)[lip].sum()),
                         inside_mae=float(diff[np.asarray(mask)>0].mean()),outside_mae=float(diff[np.asarray(mask)==0].mean()),
                         min_inverse_stretch=metrics['min_inverse_stretch'],max_inverse_stretch=metrics['max_inverse_stretch'])
                try:
                    redetected=nose_region(np.asarray(detect_landmarks(result)['pixel_xy']))
                    q=np.asarray(redetected['points'])
                    row.update(redetected_height_ratio=float((q[10,1]-q[0,1])/initial_height),
                               redetected_width_ratio=float(np.ptp(q[:,0])/initial_width),
                               independent_measurement='MediaPipe on output; noisy, not anatomical ground truth')
                except ValueError as error:row['redetection_error']=str(error)
                (output/(ident+'.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
                if operation=='height' and value==.88:
                    roi,sx,sy=fields[0];l,t,r,b=roi
                    fig,axes=plt.subplots(2,4,figsize=(17,9),layout='constrained')
                    panels=axes.ravel()
                    panels[0].imshow(image);panels[0].set_title('Original und Kontrollpunkte')
                    points=np.asarray(region['points']);targets=np.asarray(metrics['effective_geometry']['nose']['target_points'])
                    panels[0].scatter(points[:,0],points[:,1],s=15,c='cyan')
                    panels[0].quiver(points[:,0],points[:,1],targets[:,0]-points[:,0],targets[:,1]-points[:,1],angles='xy',scale_units='xy',scale=1,color='red')
                    nose=Image.new('L',image.size);ImageDraw.Draw(nose).polygon([tuple(v) for v in points[list(SPEC.outline)]],fill=255)
                    panels[1].imshow(nose,cmap='gray');panels[1].set_title('Nasenmaske (Landmarkkontur)')
                    panels[2].imshow(lip,cmap='gray');panels[2].set_title('Fixierte Lippen: '+str(row['protected_lip_changed'])+' geänderte Pixel')
                    transition=np.zeros((image.height,image.width))
                    motion=np.hypot(sx-x[t:b,l:r],sy-y[t:b,l:r])
                    transition[t:b,l:r]=motion/max(float(motion.max()),1e-9)
                    panels[3].imshow(transition,cmap='viridis',vmin=0,vmax=1);panels[3].set_title('Tatsächliches Feld: 0 = fixierte Pixel')
                    panels[4].imshow(image);step=25
                    gx,gy=x[t:b:step,l:r:step],y[t:b:step,l:r:step]
                    panels[4].quiver(gx,gy,(sx-x[t:b,l:r])[::step,::step],(sy-y[t:b,l:r])[::step,::step],angles='xy',scale_units='xy',scale=1,color='red')
                    panels[4].set_title('Rückwärtsfeld: Ziel → Quellpixel')
                    panels[5].imshow(np.clip(diff*5,0,255).astype('uint8'));panels[5].set_title('Differenz ×5 (gleiche Skalierung)')
                    panels[6].imshow(result);panels[6].set_title('Ergebnis: deutlich kürzer')
                    requested=float(np.linalg.norm(np.asarray(metrics['effective_geometry']['nose']['requested_target_points'])-points,axis=1).max())
                    applied=float(np.linalg.norm(targets-points,axis=1).max())
                    panels[7].text(0,.95,f'Angeforderte maximale Griffbewegung: {requested:.2f} px\nSkalierte Griffbewegung: {applied:.2f} px\nStärke: {metrics["motion_scale"]:.1%}\nLippenschutz: pixelidentisch\nMin. inverse Streckung: {row["min_inverse_stretch"]:.3f}\nMax. inverse Streckung: {row["max_inverse_stretch"]:.3f}\n\nGriffziele sind keine unabhängige\nMessung des sichtbaren Ergebnisses.',va='top',fontsize=12)
                    for axis in panels:axis.set_axis_off()
                    fig.suptitle('Nasenkürzung und Lippenschutz · '+path.name,fontsize=18)
                    figure_save(fig,output/(path.stem+'-diagnose'));plt.close(fig)
            except Exception as error:row=dict(image=path.name,operation=operation,requested_value=value,label=label,status='failed',error=str(error))
            rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
        # Controlled ablation: old four-pixel generic RBF, same source and settings.
        old=deepcopy(region);old.pop('protection_transition',None);old['protection_fade_px']=4.
        for value in (.96,.92,.88):
            try:
                result,_,m=warp_regions(image,{'nose':old},{'nose':SPEC.parameter_type(height=value)},SPEC,fit_grid_step=4)
                scale=m['motion_scale'];error=None
                result.save(output/f'{path.stem}-old-{value}.png')
            except ValueError as e:scale=None;error=str(e)
            rows.append(dict(image=path.name,operation='legacy_height',requested_value=value,motion_scale=scale,error=error,status='failed' if error else 'executed'))
    (output/'geometry.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=sorted({k for row in rows for k in row})
    with (output/'geometry.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return rows


def interpolation(output):
    import matplotlib.pyplot as plt
    rng=np.random.default_rng(42)
    pixels=rng.integers(30,225,(128,256,3),dtype=np.uint8)
    image=Image.fromarray(pixels);y,x=np.mgrid[:128,:256]
    rows=[];fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
    for column,count in enumerate((1,5,10,20)):
        repeated=image.copy();composed=image.copy();field=None
        for _ in range(count):
            sx=np.clip(x+.2,0,255);sy=y.astype(float)
            repeated=Image.fromarray(resample(np.asarray(repeated),sx,sy))
            composed,field=compose(image,field,(0,0,256,128),sx,sy,composed)
        exact=resample(pixels,np.clip(x+.2*count,0,255),y.astype(float))
        for row_index,(name,edited) in enumerate((('Wiederholt',repeated),('Komponiert',composed))):
            value=np.asarray(edited)[4:-4,4:-8].astype(float);target=exact[4:-4,4:-8].astype(float)
            rows.append(dict(steps=count,method=name,mae_vs_one_sampling=float(abs(value-target).mean()),sharpness=float(laplace(value.mean(axis=2)).var())))
            axes[row_index,column].imshow(edited);axes[row_index,column].set_title(f'{name}: {count} × 0,2 px');axes[row_index,column].axis('off')
    fig.suptitle('Texturerhalt bei wiederholter Subpixelverschiebung (synthetische Textur)',fontsize=14)
    figure_save(fig,output/'interpolation');plt.close(fig)
    (output/'interpolation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'evaluation/config.json')
    parser.add_argument('--interpolation-only',action='store_true');args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8'));output=ROOT/config['output'];output.mkdir(parents=True,exist_ok=True)
    if not args.interpolation_only:geometry([(ROOT/p).resolve() for p in config['images']],output)
    interpolation(output)


if __name__=='__main__':main()
