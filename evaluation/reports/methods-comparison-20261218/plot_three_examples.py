"""Poster figure: image 1/prompt 1, image 2/prompt 2, image 3/prompt 3.

Uses only saved images and per-case timings, never model inference or medians.
Run with .venv/Scripts/python.exe and this file's path from the repository root.
"""
import argparse
import csv
import hashlib
from io import BytesIO,StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_INPUT=ROOT/'evaluation/model_stuff/20261218T202234496850Z.zip'
DEFAULT_OUTPUT=ROOT/'.cache/methods-comparison-20261218/poster-three-examples'
EXAMPLES=(('05026','M01','Die Nase\nmittel breiter'),
          ('05563','M02','Beide Lippen\nmittel voller'),
          ('05960','M03','Einen natürlichen\nVollbart hinzufügen'))
METHODS=('warp','maskgan-global','maskgan-local','sdxl','flux-fill','flux-kontext')
HEADERS=('Original','Lokales Warping\nCPU','MaskGAN\nglobal','MaskGAN\nlokal','SDXL\nInpainting','FLUX Fill\nNF4 / BF16','FLUX Kontext\nNF4 / BF16')
COLORS=('#64748b','#25689a','#7956a0','#9966b1','#b66c20','#158178','#a24770')


def time_label(seconds):
    if seconds<60:return f'{seconds:.2f}'.replace('.',',')+' s'
    minutes=int(seconds//60);remaining=seconds-minutes*60
    return f'{minutes} min '+f'{remaining:04.1f}'.replace('.',',')+' s'


def create(archive_path,output,dpi=300):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    selected=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    figure,axes=plt.subplots(3,7,figsize=(20,10.2),squeeze=False)
    figure.subplots_adjust(left=.115,right=.992,top=.84,bottom=.18,wspace=.065,hspace=.31)
    with ZipFile(archive_path) as archive:
        rows=list(csv.DictReader(StringIO(archive.read('results.csv').decode('utf-8-sig'),newline='')))
        by_key={(r['image'],r['prompt_id'],r['method']):r for r in rows}
        assert len(rows)==len(by_key)==54,'Unexpected comparison cells'
        selection=json.loads(archive.read('selection.json'))
        assert len({v['source_sha256'] for v in selection.values()})==1,'Mixed benchmark source versions'
        assert all(v['environment']['gpu']=='Tesla T4' for v in selection.values()),'Figure is labelled Tesla T4'
        for i,(image_id,prompt_id,label) in enumerate(EXAMPLES):
            for j,method in enumerate(('original',*METHODS)):
                axis=axes[i,j];axis.set_xticks([]);axis.set_yticks([]);axis.set_box_aspect(1)
                for spine in axis.spines.values():spine.set_color('#d6dfe8');spine.set_linewidth(.8)
                if method=='original':
                    name=f'inputs/{image_id}/original.png';runtime='Eingangsbild'
                else:
                    row=by_key[(image_id,prompt_id,method)];selected.append(dict(row))
                    if row['status']=='N/A':
                        axis.set_facecolor('#f6f8fb')
                        axis.add_patch(Rectangle((0,0),1,1,transform=axis.transAxes,facecolor='none',edgecolor='#dbe2eb',hatch='///',linewidth=0))
                        axis.text(.5,.53,'N/A',transform=axis.transAxes,ha='center',va='center',fontsize=17,fontweight='bold',color='#556477')
                        axis.text(.5,.38,'kein Bartauftrag',transform=axis.transAxes,ha='center',va='center',fontsize=9,color='#556477')
                        continue
                    assert row['status']=='executed','Do not substitute images for failed or missing results'
                    name=f'images/{image_id}/{prompt_id}/{method}.png'
                    runtime=time_label(float(row['seconds']))
                    if method.startswith('maskgan'):
                        runtime+=' *' if method=='maskgan-global' and prompt_id=='M01' else ' †'
                with Image.open(BytesIO(archive.read(name))) as image:
                    assert image.size==(512,512)
                    axis.imshow(np.array(image.convert('RGB')),interpolation='none')
                axis.text(.5,-.055,runtime,transform=axis.transAxes,ha='center',va='top',fontsize=11,
                    fontweight='normal' if method=='original' else 'bold',color=COLORS[j],
                    bbox=dict(boxstyle='round,pad=.32',facecolor='#f1f5f9' if j==0 else COLORS[j]+'14',edgecolor='none'))
            position=axes[i,0].get_position()
            figure.text(.014,(position.y0+position.y1)/2+.012,label,va='center',fontsize=12,fontweight='bold',color='#243348')
            figure.text(.014,position.y0+.025,f'{prompt_id} · Bild {image_id}',va='bottom',fontsize=9,color='#617087')
    for j,title in enumerate(HEADERS):
        box=axes[0,j].get_position()
        figure.add_artist(Rectangle((box.x0,box.y1+.025),box.width,.063,transform=figure.transFigure,
            facecolor=COLORS[j],edgecolor='none'))
        figure.text((box.x0+box.x1)/2,box.y1+.056,title,ha='center',va='center',color='white',fontsize=11,fontweight='bold')
    figure.text(.115,.975,'Drei Änderungswünsche im Methodenvergleich',fontsize=21,fontweight='bold',color='#18283c')
    figure.text(.115,.945,'Tesla T4 · Seed 42 · Originale und Ergebnisse 512 × 512 · Zeit je gezeigtem Ergebnis',fontsize=11,color='#556477')
    figure.text(.115,.105,'Zeiten: Verarbeitung und Ergebnissicherung, ohne vorgelagertes Laden des Hauptmodells. '
        'N/A = in der getesteten Anbindung nicht unterstützt.',fontsize=9,color='#4a5b70')
    figure.text(.115,.075,'MaskGAN: * einschließlich erster Segmentierung; † bereits berechnete Segmentierung wiederverwendet. '
        'Die Varianten sind damit zeitlich nicht isoliert vergleichbar.',fontsize=9,color='#4a5b70')
    figure.text(.115,.045,'SDXL: FP16, 25 Schritte, intern 1024 Pixel. FLUX: NF4/BF16, 50 Schritte, intern 512 Pixel. '
        'Explorative Beispiele, keine vollständige Qualitätsbewertung.',fontsize=9,color='#4a5b70')
    paths=[]
    for suffix in ('.png','.pdf','.svg'):
        path=output.with_suffix(suffix);figure.savefig(path,dpi=dpi,facecolor='white',bbox_inches='tight',pad_inches=.12);paths.append(path)
    preview=output.with_name(output.name+'-preview.png');figure.savefig(preview,dpi=110,facecolor='white',bbox_inches='tight',pad_inches=.12)
    plt.close(figure)
    with output.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    manifest=dict(archive=Path(archive_path).name,archive_sha256=hashlib.sha256(Path(archive_path).read_bytes()).hexdigest(),
        examples=[dict(image=i,prompt_id=p) for i,p,_ in EXAMPLES],timings='Per displayed case, not model medians.',
        comparison_selection=selection,executed=sum(r['status']=='executed' for r in selected),
        unsupported=sum(r['status']=='N/A' for r in selected))
    output.with_suffix('.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return paths,preview


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_INPUT);parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--dpi',type=int,default=300);args=parser.parse_args()
    paths,preview=create(args.input,args.output,args.dpi)
    for path in (*paths,preview):print(path)


if __name__=='__main__':main()
