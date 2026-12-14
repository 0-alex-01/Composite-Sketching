"""Poster-ready exports; quality charts require actual completed annotations."""
import json
from pathlib import Path
import textwrap

from PIL import Image,ImageDraw,ImageFont,ImageOps
from src.data_pipeline.embeddings import verified_image

COLORS=['#14314b','#16807c','#a49bd7','#547b9e','#609f98','#ccc4e5']
LABELS={'clip':'CLIP','farl':'FaRL','flip':'FLIP','flip_itm':'FLIP + ITM','hf-clip':'HF CLIP','siglip2':'SigLIP2'}


def _font(size):
    for name in ('DejaVuSans.ttf','arial.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default(size=size)


def _save(canvas,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path.with_suffix('.png'),dpi=(300,300))
    canvas.save(path.with_suffix('.pdf'),resolution=300)


def _tile(canvas,xy,image,label,width=500,height=500):
    x,y=xy
    canvas.paste(ImageOps.contain(image.convert('RGB'),(width,height)),(x,y))
    ImageDraw.Draw(canvas).multiline_text((x,y+height+6),label,fill=COLORS[0],font=_font(23))


def export_grids(experiment,gallery,protocol,results,models,*,pair=('P05','P06')):
    experiment=Path(experiment);folder=experiment/'grids';folder.mkdir(exist_ok=True)
    lookup={row['id']:row for row in gallery['images']}
    queries={q['id']:q for q in protocol['queries']}
    if len(pair)!=2 or any(qid not in queries for qid in pair):raise ValueError('Zwei gültige Prompt-IDs für das zweite Poster-Raster angeben.')
    for result in results:
        image=Image.new('RGB',(5*350,490),'white');draw=ImageDraw.Draw(image)
        title=f"{LABELS.get(result['model'],result['model'])} · {result['query_id']} · Galerie: {gallery['count']} Bilder"
        draw.text((10,8),title,fill=COLORS[0],font=_font(25))
        draw.multiline_text((10,45),textwrap.fill(result['search_text'],110),fill=COLORS[0],font=_font(19))
        for column,row in enumerate(result['rows']):
            photo=verified_image(gallery['root'],lookup[row['image_id']])
            _tile(image,(column*350,110),photo,f"Top {row['rank']}\n{row['image_id']}",340,300)
        _save(image,folder/(result['model']+'-'+result['query_id']+'-top5'))
    by_query={(r['model'],r['query_id']):r for r in results}
    for prompts in (('P03','P04'),tuple(pair)):
        canvas=Image.new('RGB',(1340,220+len(models)*570),'white');draw=ImageDraw.Draw(canvas)
        draw.text((15,10),f"Top 1 · Galerie: {gallery['count']} Bilder · explorativer Vergleich",fill=COLORS[0],font=_font(27))
        for column,qid in enumerate(prompts):
            draw.multiline_text((240+column*540,65),textwrap.fill(qid+' '+queries[qid]['search_text'],35),fill=COLORS[0],font=_font(23))
        for line,model in enumerate(models):
            y=200+570*line;draw.text((10,y+200),LABELS.get(model,model),fill=COLORS[line%len(COLORS)],font=_font(27))
            for column,qid in enumerate(prompts):
                result=by_query.get((model,qid));x=240+column*540
                if result:
                    row=result['rows'][0];photo=verified_image(gallery['root'],lookup[row['image_id']])
                    _tile(canvas,(x,y),photo,'Top 1 · '+row['image_id'])
                else:draw.text((x,y+220),'Kein ausgeführter Modelllauf',fill=COLORS[0],font=_font(23))
        _save(canvas,folder/('poster-'+'-'.join(prompts)))
    return folder


def export_blind(experiment,gallery,tasks,key):
    folder=Path(experiment)/'blind';images=folder/'images';images.mkdir(exist_ok=True)
    lookup={row['id']:row for row in gallery['images']};groups={}
    for task in tasks:
        photo=verified_image(gallery['root'],lookup[key[task['task_id']]['image_id']])
        photo.thumbnail((500,500));photo.save(folder/task['image'],quality=94)
        groups.setdefault(task['prompt_id'],[]).append(task)
    for qid,items in groups.items():
        # Paginate to keep memory bounded even when additional models are added.
        for page,start in enumerate(range(0,len(items),15),1):
            chunk=items[start:start+15];canvas=Image.new('RGB',(1500,170+((len(chunk)+4)//5)*370),'white')
            draw=ImageDraw.Draw(canvas);draw.multiline_text((10,10),textwrap.fill(qid+' '+items[0]['text'],100),fill=COLORS[0],font=_font(24))
            for index,task in enumerate(chunk):
                with Image.open(folder/task['image']) as image:
                    _tile(canvas,((index%5)*300,150+(index//5)*370),image,
                          f"{task['display_order']:02} · {task['task_id'][:10]}",290,300)
            _save(canvas,folder/(qid+f'-kontakt-{page:02}'))
    (folder/'ANLEITUNG.txt').write_text(
        'Kontaktbögen enthalten weder Modell noch Rang. Zuordnung über task_id in annotations.csv.\n'
        'rating: erfüllt / teilweise erfüllt / nicht erfüllt / nicht beurteilbar.\n'
        'Alternativ: 2=erfüllt, 1=teilweise erfüllt, 0=nicht erfüllt, NB=nicht beurteilbar.\n'
        'Intern: 2 -> 1.0, 1 -> 0.5, 0 -> 0.0; NB bleibt unbekannt und wird nicht als 0 gewertet.\n'
        'usable: ja / nein mindestens einmal pro Bild; optionale Begründung in reason.\n'
        'Brauchbar: wesentliche Merkmale passen, übrige Abweichungen sind mit Dialogoperationen plausibel bearbeitbar.\n'
        'Mann/Frau nur als visuelle Passung zur Angabe bewerten, keine Geschlechtsidentität ableiten.\n'
        'CSV mit UTF-8 und unveränderten IDs/Spalten speichern. Leere Felder bleiben fehlende Bewertungen.\n',encoding='utf-8')
    guidelines=json.loads((folder/'tasks.json').read_text(encoding='utf-8')).get('rating_guidelines')
    if guidelines:
        with (folder/'ANLEITUNG.txt').open('a',encoding='utf-8') as stream:
            stream.write('\nVorab festgelegte zusätzliche Bewertungsrichtlinien:\n'+guidelines+'\n')
    return folder


def hit_chart(experiment,metrics):
    if not metrics['common_prompts']:
        # Preserve previous exports, but never offer an outdated chart as the
        # result of a now-incomplete annotation/comparison selection.
        from datetime import datetime,timezone
        existing=[Path(experiment)/('poster-hit-at-5'+suffix) for suffix in ('.png','.pdf','-metrics.json')]
        if any(p.exists() for p in existing):
            history=Path(experiment)/'chart-history'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
            history.mkdir(parents=True,exist_ok=True)
            for path in existing:
                if path.exists():path.replace(history/path.name)
        return None
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    rows=metrics['models'];n=len(metrics['common_prompts'])
    figure,axis=plt.subplots(figsize=(8,2+len(rows)*.48))
    positions=list(range(len(rows)))
    axis.barh(positions,[r['hit_at_5'] for r in rows],color=[COLORS[i%len(COLORS)] for i in positions])
    axis.set_yticks(positions,[LABELS.get(r['model'],r['model']) for r in rows]);axis.invert_yaxis()
    axis.set_xlim(0,1.42);axis.set_xticks([0,.25,.5,.75,1],['0 %','25 %','50 %','75 %','100 %'])
    axis.set_xlabel('Hit@5 – mindestens ein brauchbares Startbild');axis.spines[['top','right']].set_visible(False)
    for i,row in enumerate(rows):axis.text(row['hit_at_5']+.02,i,f"{row['hits']} von {n} Prompts",va='center',color=COLORS[0])
    figure.text(.04,.02,f"Galerie: {metrics['gallery_count']} Bilder. {n} gemeinsam vollständig bewertete von 10 explorativen Prompts.\nManuelle Brauchbarkeit; keine Ableitung aus Ähnlichkeitsscores.",fontsize=9,color=COLORS[0])
    figure.tight_layout(rect=(0,.13,1,1));path=Path(experiment)/'poster-hit-at-5'
    figure.savefig(path.with_suffix('.png'),dpi=350);figure.savefig(path.with_suffix('.pdf'));plt.close(figure)
    from src.data_pipeline.prepare import atomic_json
    atomic_json(Path(experiment)/'poster-hit-at-5-metrics.json',metrics)
    return path
