"""Reference-separated case study: retrieval sees text and exclusion hashes only."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageOps
from src.face_retrieval.dataset import read_rgb
from src.data_pipeline.embeddings import SearchIndex
from src.appearance.masks import detect_landmarks


def dhash(image):
    values=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    return (values[:,1:]>values[:,:-1]).ravel()


def excluded_duplicates(index,reference,reference_path,threshold=2):
    reference_sha=hashlib.sha256(reference_path.read_bytes()).hexdigest();target=dhash(reference)
    excluded=[]
    for row in index.index['images']:
        distance=int(np.count_nonzero(dhash(read_rgb(index.path(row['id'])))!=target))
        if row['sha256']==reference_sha or distance<=threshold:
            excluded.append(dict(id=row['id'],sha256=row['sha256'],reason='exact_file' if row['sha256']==reference_sha else 'near_duplicate_dhash',hamming=distance))
    return excluded


def landmark_error(reference,image):
    p=np.asarray(detect_landmarks(reference)['pixel_xy'])/np.asarray(reference.size)
    q=np.asarray(detect_landmarks(image)['pixel_xy'])/np.asarray(image.size)
    a=p-p.mean(axis=0);b=q-q.mean(axis=0)
    u,s,vt=np.linalg.svd(b.T@a)
    correction=np.diag([1.,np.sign(np.linalg.det(u@vt))]);rotation=u@correction@vt
    scale=float(np.trace(np.diag(s)@correction)/np.sum(b*b))
    aligned=b@rotation*scale
    normalizer=float(np.linalg.norm(p[33]-p[263]))
    return dict(mean_landmark_error_interocular=float(np.linalg.norm(aligned-a,axis=1).mean()/normalizer),
                note='Similarity-aligned, independently redetected MediaPipe points; no identity or memory accuracy metric.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reference',required=True,type=Path)
    parser.add_argument('--description',required=True);parser.add_argument('--index',type=Path,default=ROOT/'.cache/ffhq-index')
    parser.add_argument('--session',type=Path,help='Optional ZIP export from the real editing session')
    parser.add_argument('--export-candidates',action='store_true',help='Fünf ausgeschlossene/referenzfreie Kandidaten für manuelle Studio-Auswahl speichern')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/results/reference');args=parser.parse_args(argv);args.output.mkdir(parents=True,exist_ok=True)
    reference=read_rgb(args.reference)
    report=dict(description=args.description,reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                status='preparing',selection='human',warnings=['Explorative Fallstudie; keine allgemeine Leistungsbehauptung.'])
    try:
        index=SearchIndex(args.index);excluded=excluded_duplicates(index,reference,args.reference)
        # The reference pixels and their attributes NEVER enter encode_text or editing.
        ranking=index.search(args.description,exclude_hashes=[row['sha256'] for row in excluded])
        if not ranking['results']:raise ValueError('Keine Kandidaten nach Referenzausschluss.')
        report.update(status='retrieved',excluded=excluded,ranking=ranking,measurements={})
        if args.export_candidates:
            candidates=args.output/'candidates';candidates.mkdir(exist_ok=True)
            for row in ranking['results']:
                read_rgb(index.path(row['id'])).save(candidates/f'{row["rank"]:02d}-{row["id"]}.png')
        images=[('Referenz (nur Evaluation)',reference),('Automatisch Rang 1',read_rgb(index.path(ranking['results'][0]['id'])))]
        if args.session:
            with ZipFile(args.session) as archive:
                entries=sorted(info for info in archive.namelist() if len(info)==7 and info.endswith('.png') and info[:3].isdigit())
                if not entries or len(entries)>500:raise ValueError('Ungültiger Sitzungs-Export.')
                selected=[]
                for name in entries:
                    info=archive.getinfo(name)
                    if info.file_size>40_000_000:raise ValueError('Zu großes Zwischenbild.')
                    with Image.open(BytesIO(archive.read(name))) as image:selected.append(image.convert('RGB').copy())
            # Confirm that the start really came from the reference-excluded gallery.
            hashes={hashlib.sha256(np.asarray(read_rgb(index.path(row['id']))).tobytes()).hexdigest() for row in ranking['results']}
            if hashlib.sha256(np.asarray(selected[0]).tobytes()).hexdigest() not in hashes:
                raise ValueError('Gewähltes Startbild ist nicht in den dokumentierten Kandidaten. Fallstudie vor der Bearbeitung neu beginnen.')
            images.append(('Manuell gewählter Start',selected[0]))
            for i,image in enumerate(selected[1:-1],1):images.append((f'Änderung {i}',image))
            if len(selected)>1:images.append(('Finales Phantombild',selected[-1]))
        for label,image in images[1:]:
            try:report['measurements'][label]=landmark_error(reference,image)
            except ValueError as error:report['measurements'][label]=dict(error=str(error))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(images),figsize=(3*len(images),4.3),squeeze=False,layout='constrained')
        for ax,(label,image) in zip(axes[0],images):ax.imshow(image);ax.set_title(label,fontsize=12);ax.axis('off')
        fig.suptitle('Explorative Phantombild-Fallstudie · menschliche Auswahl/Korrekturen',fontsize=15)
        for extension in ('.png','.pdf'):fig.savefig(args.output/('case-study'+extension),dpi=250,bbox_inches='tight')
        plt.close(fig)
    except Exception as error:report.update(status='blocked_or_invalid',reason=str(error))
    (args.output/'case.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(report['status'],report.get('reason',''))


if __name__=='__main__':main()
