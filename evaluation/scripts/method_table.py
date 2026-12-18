"""Offline visual comparison; never place an original in a missing result cell."""
import base64
import csv
from datetime import datetime,timezone
import html
from io import BytesIO
import json
from pathlib import Path
import shutil
import textwrap

from PIL import Image

from evaluation.scripts.method_comparison import METHODS
from evaluation.scripts.method_models import PROFILES,supported


def export_table(root,manifest,chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=root/'comparisons'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');output.mkdir(parents=True)
    methods=[m for group in PROFILES.values() for m in group]
    labels=dict(METHODS)
    synthetic=any(info.get('model_metadata',{}).get('test_double') for _,info in chosen.values())
    for profile,(path,info) in chosen.items():
        if profile.startswith('flux') and str(info.get('model_metadata',{}).get('quantization','')).startswith('NF4'):
            for method in PROFILES[profile]:labels[method]+=' (NF4)'
    rows=[];pages=[]
    def result(image,prompt,method):
        profile=next(k for k,v in PROFILES.items() if method in v)
        if profile not in chosen:return dict(status='missing' if supported(method,prompt['task']) else 'N/A',reason='Modell noch nicht ausgeführt.'),None
        path,info=chosen[profile]
        row=next(r for r in info['results'] if (r['image'],r['prompt_id'],r['method'])==(image,prompt['id'],method))
        return row,path/row['result'] if row['status']=='executed' else None
    def data_image(path):
        with Image.open(path) as opened:
            stream=BytesIO();opened.convert('RGB').resize((256,256)).save(stream,format='PNG')
        return '<img width="180" height="180" src="data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()+'">'
    headers=['Prompt','Original',*[labels[m] for m in methods]];body=[]
    for image in manifest['images']:
        original=root/'shared'/image['id']/'original.png'
        shutil.copytree(root/'shared'/image['id'],output/'inputs'/image['id'])
        fig,axes=plt.subplots(3,len(methods)+1,figsize=(3*(len(methods)+1)+2.5,9),squeeze=False)
        fig.subplots_adjust(left=.12,right=.995,top=.89,bottom=.07,wspace=.04,hspace=.2)
        for i,prompt in enumerate(manifest['protocol']['prompts']):
            axes[i,0].imshow(Image.open(original));axes[i,0].set_ylabel(textwrap.fill(prompt['de'],23),
                fontsize=11,rotation=0,ha='right',va='center',labelpad=18)
            if i==0:axes[i,0].set_title('Original',fontsize=12)
            cells=[html.escape(image['id']+' · '+prompt['id'])+'<br>'+html.escape(prompt['de']),data_image(original)]
            for j,method in enumerate(methods,1):
                row,path=result(image['id'],prompt,method)
                if path:
                    axes[i,j].imshow(Image.open(path));cells.append(data_image(path))
                    destination=output/'images'/image['id']/prompt['id']/(method+'.png')
                    destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
                else:
                    message='N/A\nNicht unterstützt' if row['status']=='N/A' else 'Noch kein Ergebnis' if row['status']=='missing' else 'Fehlgeschlagen / nicht ausgeführt'
                    axes[i,j].text(.5,.5,textwrap.fill(message,24),ha='center',va='center',fontsize=10)
                    cells.append('<strong>'+html.escape(message)+'</strong><br>'+html.escape(row.get('reason','')))
                if i==0:axes[i,j].set_title(labels[method],fontsize=12)
                rows.append(dict(image=image['id'],prompt_id=prompt['id'],prompt_de=prompt['de'],method=method,
                    **{k:row.get(k) for k in ('status','seconds','inside_mae','outside_mae','reason')}))
            body.append('<tr>'+''.join('<td>'+cell+'</td>' for cell in cells)+'</tr>')
        for axis in axes.ravel():
            axis.set_xticks([]);axis.set_yticks([]);axis.set_box_aspect(1);axis.set_facecolor('#F8FAFC')
            for spine in axis.spines.values():spine.set_visible(True);spine.set_color('#D5DCE5');spine.set_linewidth(.7)
        fig.suptitle(('TECHNISCHER CPU-TEST · KEINE MODELLERGEBNISSE · ' if synthetic else '')+
            'Bild '+image['id']+' · drei gemeinsame Änderungswünsche · Seed '+str(manifest['protocol']['seed']),fontsize=16)
        fig.text(.12,.025,'Gemeinsame Eingänge 512×512. N/A = Fähigkeit fehlt; leere/fehlgeschlagene Zellen sind keine Ergebnisse. Maskenmodelle komponieren lokal, Kontext bearbeitet global.',fontsize=9)
        for extension in ('.png','.pdf'):fig.savefig(output/(image['id']+'-matrix'+extension),dpi=160,bbox_inches='tight',facecolor='white')
        plt.close(fig);pages.append(output/(image['id']+'-matrix.png'))
    document='<!doctype html><html lang="de"><meta charset="utf-8"><title>Bildvergleich</title><style>body{font-family:Arial;background:white;color:#1b2735;padding:20px}table{border-collapse:collapse}th,td{border:1px solid #d5dce5;padding:10px;vertical-align:top;min-width:180px}th{background:#e8f0fa}img{object-fit:contain}td:first-child{max-width:210px}</style><h1>Bildvergleich: drei gemeinsame Prompts</h1><p>Pro Bild und Wunsch wird vom identischen Original gestartet. N/A zeigt nicht unterstützte Aufgaben. Unterschiede innerhalb/außerhalb der Maske sind keine Qualitätsbewertung.</p><table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></html>'
    if synthetic:document=document.replace('<h1>','<p><strong>TECHNISCHER CPU-TEST – KEINE MODELLERGEBNISSE</strong></p><h1>',1)
    (output/'index.html').write_text(document,encoding='utf-8')
    with (output/'results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/'selection.json').write_text(json.dumps({profile:dict(run=str(path),created_utc=info['created_utc'],
        source_sha256=info.get('source_sha256'),model_metadata=info.get('model_metadata'),environment=info.get('environment'))
        for profile,(path,info) in chosen.items()},ensure_ascii=False,indent=2),encoding='utf-8')
    archive=Path(shutil.make_archive(str(output),'zip',root_dir=output))
    return dict(folder=output,archive=archive,pages=pages,rows=rows)


def preview_inputs(root,manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);figure,axes=plt.subplots(3,4,figsize=(12,9))
    for i,entry in enumerate(manifest['images']):
        base=root/'shared'/entry['id']
        paths=[base/'original.png',*[base/(p['id']+'-mask.png') for p in manifest['protocol']['prompts']]]
        for j,path in enumerate(paths):
            with Image.open(path) as opened:axes[i,j].imshow(opened,cmap='gray' if j else None)
            axes[i,j].set_title(entry['id']+' · '+('Original' if not j else manifest['protocol']['prompts'][j-1]['id']))
            axes[i,j].axis('off')
    figure.tight_layout();target=root/'shared/input-masks.png';figure.savefig(target,dpi=130);plt.close(figure)
    return target
