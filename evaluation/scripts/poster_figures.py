"""Poster exports from actual reviews, including explicit uncertainty bounds."""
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
        'unsicher, ja/unsicher oder ja? bleiben offene Bildurteile; der bewertete Prompt zählt trotzdem mit.\n'
        'Hit@5/P@5: sichere Ja bilden die Untergrenze, offene Bildurteile zusätzlich die mögliche Obergrenze.\n'
        'Unsicherheit bei rating bleibt ebenfalls offen; sie ist kein automatisches teilweise erfüllt oder NB.\n'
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
        # result of a comparison with no shared reviewed prompt.
        from datetime import datetime,timezone
        existing=[Path(experiment)/('poster-hit-at-5'+suffix) for suffix in ('.png','.pdf','-metrics.json')]
        existing.extend(Path(experiment)/('success-thresholds'+suffix) for suffix in ('.png','.pdf'))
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
    figure,axis=plt.subplots(figsize=(8,2.6+len(rows)*.48))
    positions=list(range(len(rows)))
    lower=[r['hit_at_5'] for r in rows];upper=[r.get('hit_at_5_upper',r['hit_at_5']) for r in rows]
    axis.barh(positions,lower,color=[COLORS[i%len(COLORS)] for i in positions],label='Sicher bestätigt')
    if any(hi>lo for lo,hi in zip(lower,upper)):
        axis.barh(positions,[hi-lo for lo,hi in zip(lower,upper)],left=lower,
            facecolor='#edf0f3',edgecolor='#64748b',hatch='///',label='Zusätzlich möglich (offene Urteile)')
        axis.legend(loc='lower left',bbox_to_anchor=(0,1.01),fontsize=8,frameon=False)
    axis.set_yticks(positions,[LABELS.get(r['model'],r['model']) for r in rows]);axis.invert_yaxis()
    axis.set_xlim(0,1.42);axis.set_xticks([0,.25,.5,.75,1],['0 %','25 %','50 %','75 %','100 %'])
    axis.set_xlabel('Hit@5 – sichere Treffer und mögliche Obergrenze');axis.spines[['top','right']].set_visible(False)
    for i,row in enumerate(rows):
        hits=row['hits'];possible=row.get('hits_upper',hits)
        caption=f'{hits} von {n} Prompts' if hits==possible else f'{hits}–{possible} von {n} Prompts'
        axis.text(upper[i]+.02,i,caption,va='center',color=COLORS[0])
    figure.text(.04,.02,f"Galerie: {metrics['gallery_count']} Bilder. {n} gemeinsam bewertete von {metrics.get('total_prompts',10)} explorativen Prompts.\nTeilbewertungen und Unsicherheit zählen mit; ganz unbewertete Prompts bleiben ausgeschlossen.\nBewertungsgrenzen, keine statistischen Konfidenzintervalle.",fontsize=8,color=COLORS[0])
    figure.tight_layout(rect=(0,.17,1,1));path=Path(experiment)/'poster-hit-at-5'
    figure.savefig(path.with_suffix('.png'),dpi=350);figure.savefig(path.with_suffix('.pdf'));plt.close(figure)
    from src.data_pipeline.prepare import atomic_json
    atomic_json(Path(experiment)/'poster-hit-at-5-metrics.json',metrics)
    success_chart(experiment,metrics)
    return path


def success_chart(experiment,metrics):
    """Show how often Top 5 contains at least one, two or three usable choices."""
    if not metrics['common_prompts'] or not metrics.get('success_thresholds'):return None
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    rows=metrics['models'];positions=list(range(len(rows)))
    lookup={(row['model'],row['min_usable']):row for row in metrics['success_thresholds']}
    figure,axes=plt.subplots(1,3,figsize=(11,2.4+len(rows)*.44),sharey=True)
    for minimum,axis in enumerate(axes,1):
        entries=[lookup[(row['model'],minimum)] for row in rows]
        lower=[row['confirmed_rate'] for row in entries];upper=[row['possible_rate'] for row in entries]
        axis.barh(positions,lower,color=[COLORS[i%len(COLORS)] for i in positions])
        axis.barh(positions,[hi-lo for lo,hi in zip(lower,upper)],left=lower,
            facecolor='#edf0f3',edgecolor='#64748b',hatch='///')
        axis.set_title(f'≥ {minimum} brauchbar aus Top 5',fontsize=11)
        axis.set_xlim(0,1.4);axis.set_xticks([0,.5,1],['0 %','50 %','100 %'])
        axis.spines[['top','right']].set_visible(False)
        for i,row in enumerate(entries):
            confirmed=row['confirmed_successful_prompts'];possible=row['possible_successful_prompts']
            count=str(confirmed) if confirmed==possible else f'{confirmed}–{possible}'
            axis.text(upper[i]+.025,i,f'{count}/{row["prompts"]}',va='center',fontsize=9,color=COLORS[0])
    axes[0].set_yticks(positions,[LABELS.get(row['model'],row['model']) for row in rows]);axes[0].invert_yaxis()
    figure.legend(handles=[Patch(facecolor=COLORS[0],label='Sicher bestätigt'),
        Patch(facecolor='#edf0f3',edgecolor='#64748b',hatch='///',label='Zusätzlich möglich (offene Urteile)')],
        loc='upper center',ncols=2,frameon=False,fontsize=9)
    figure.text(.025,.025,f'{len(metrics["common_prompts"])} gemeinsame bewertete Prompts; Galerie: {metrics["gallery_count"]} Bilder. '
        'Zahlen an den Balken: erfolgreiche Prompts / bewertete Prompts.\n'
        'Schwelle ≥1 entspricht Hit@5; ≥2/≥3 ergänzen die Auswahlbreite. Bewertungsgrenzen, keine Konfidenzintervalle.',fontsize=8,color=COLORS[0])
    figure.tight_layout(rect=(0,.13,1,.91));path=Path(experiment)/'success-thresholds'
    figure.savefig(path.with_suffix('.png'),dpi=350);figure.savefig(path.with_suffix('.pdf'));plt.close(figure)
    return path
