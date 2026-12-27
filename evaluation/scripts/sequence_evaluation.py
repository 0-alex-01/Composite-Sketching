"""Poster-ready sequence from a genuine exported session; no model inference."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import textwrap
from zipfile import ZipFile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,default=ROOT/'.cache/final-validation/browser/05026-session.zip')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/sequences');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.session) as archive:
        history=json.loads(archive.read('history.json'));steps=history['steps']
        if not 1<=len(steps)<=100 or sum(i.file_size for i in archive.infolist())>500_000_000:raise ValueError('Zu großer Sitzungs-Export.')
        images=[]
        for i in range(len(steps)):
            with Image.open(BytesIO(archive.read(f'{i:03d}.png'))) as opened:images.append(opened.convert('RGB').copy())
        measurements=[]
        for i,(before,after) in enumerate(zip(images,images[1:]),1):
            diff=abs(np.asarray(after).astype(float)-np.asarray(before).astype(float))
            row=dict(step=i,instruction=steps[i].get('user_instruction'),changed_pixels=int(np.any(diff>0,axis=2).sum()),mae=float(diff.mean()))
            field=f'geometry/{i:03d}.npz'
            if field in archive.namelist():
                with np.load(BytesIO(archive.read(field)),allow_pickle=False) as data:
                    l,t,r,b=map(int,data['roi']);y,x=np.mgrid[t:b,l:r]
                    active=np.zeros(diff.shape[:2],dtype=bool)
                    active[t:b,l:r]=np.hypot(data['sx']-x,data['sy']-y)>1e-7
                    row['changed_outside_incremental_field']=int(np.any(diff>0,axis=2)[~active].sum())
            measurements.append(row)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=list(range(len(images))) if len(images)<=8 else [0,1,2,3,len(images)-3,len(images)-2,len(images)-1]
    fig,axes=plt.subplots(1,len(chosen),figsize=(3.3*len(chosen),4.5),squeeze=False,layout='constrained')
    for ax,i in zip(axes[0],chosen):
        ax.imshow(images[i]);ax.axis('off')
        title='Ausgangsbild' if i==0 else f'Schritt {i}: '+(steps[i].get('user_instruction') or 'Direkte Auswahl')
        ax.set_title('\n'.join(textwrap.wrap(title,30)),fontsize=12)
    fig.suptitle('Sequenzielle Bearbeitung · echte FFHQ-Bilder, lokales Warping',fontsize=17)
    for extension in ('.png','.pdf'):fig.savefig(args.output/('sequence'+extension),dpi=250,bbox_inches='tight')
    plt.close(fig)
    (args.output/'sequence.json').write_text(json.dumps(dict(source=str(args.session),measurements=measurements,
        interpretation='Pixel changes and field support, not semantic quality or identity accuracy.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(measurements)


if __name__=='__main__':main()
