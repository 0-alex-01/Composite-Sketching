"""Reproducible 2D contour cases; new real-image measurements are made by the run."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from src.face_retrieval.dataset import read_rgb
from src.integrated_prototype.session import IntegratedSession,ExistingTools
from src.appearance.masks import detect_landmarks
from src.experimental_lab.geometry import protection
from src.warping.common.geometry import polygon_distance

WISHES=('Der Kiefer kantiger','Die Kieferkontur weicher','Das Kinn runder','Das Kinn spitzer',
        'Die Wangenknochen ausgeprägter','Die Wangenkonturen weicher')


def run(config,output,include_forehead=False):
    from PIL import Image
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    images=json.loads(Path(config).read_text(encoding='utf-8'))['images']
    for raw_path in images:
        path=Path(raw_path);path=path if path.is_absolute() else ROOT/path
        image=read_rgb(path)
        points=np.asarray(detect_landmarks(image)['pixel_xy'])
        tools=ExistingTools(detect=lambda _:dict(pixel_xy=points.tolist()))
        yy,xx=np.mgrid[:image.height,:image.width];protected=np.zeros(image.size[::-1],dtype=bool)
        for polygon in protection(points):protected |= polygon_distance(xx,yy,np.asarray(polygon))>=0
        source=BytesIO();image.save(source,format='PNG')
        wishes=WISHES+('Die Stirn höher','Die Stirn niedriger') if include_forehead else WISHES
        for i,wish in enumerate(wishes):
            folder=output/path.stem/f'{i+1:02d}';folder.mkdir(parents=True,exist_ok=True)
            session=IntegratedSession(folder,tools=tools);session.load(source.getvalue())
            row=dict(image=path.name,instruction=wish,kind='2D-contour',status='not_executed')
            started=time.perf_counter()
            try:
                session.interpret(wish);record=session.apply()
                result=session.current;result.save(folder/'result.png')
                changed=np.any(np.asarray(result)!=np.asarray(image),axis=2)
                # Redetect independently rather than trusting requested handles.
                try:
                    detected=detect_landmarks(result)
                    row['redetected_landmarks']=detected['pixel_xy']
                except Exception as error:row['redetection_error']=str(error)
                row.update(status='executed',changed_pixels=int(changed.sum()),
                    protected_changed_pixels=int((changed & protected).sum()),step=record)
                comparison(image,result,folder/'comparison',wish)
            except Exception as error:row.update(status='unavailable_or_failed',error=str(error))
            row['seconds']=time.perf_counter()-started;rows.append(row)
            (output/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    return rows


def comparison(original,result,path,wish):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import ImageChops
    fig,axes=plt.subplots(1,3,figsize=(10,4),layout='constrained')
    for ax,image,title in zip(axes,(original,result,ImageChops.difference(original,result).point(lambda v:min(255,v*4))),
                              ('Ausgangsbild','2D-Konturänderung','Differenz ×4')):
        ax.imshow(image);ax.set_title(title);ax.axis('off')
    fig.suptitle(wish)
    for ext in ('.png','.pdf'):fig.savefig(path.with_suffix(ext),dpi=250,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'evaluation/config.json')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/contours')
    parser.add_argument('--include-forehead',action='store_true')
    args=parser.parse_args();rows=run(args.config,args.output,args.include_forehead)
    print(sum(r['status']=='executed' for r in rows),'/',len(rows),'ausgeführt')


if __name__=='__main__':main()
