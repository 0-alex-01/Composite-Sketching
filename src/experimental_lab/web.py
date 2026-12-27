"""Mount the laboratory on the existing browser port, with explicit image copying."""
import base64
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
from src.appearance.server import create_handler
from .geometry import FEATURES
from .masks import TASKS
from .service import LabService

STATIC=Path(__file__).with_name('static')


def render(html):
    start,end=html.index('<header>'),html.index('</header>')+len('</header>')
    html=html[:start]+'''<header><nav class="lab-nav" aria-label="Bearbeitungsmodus"><a href='/text'>Text &amp; LLM</a><a href='/manual'>Manuelle Regler</a><a href='/lab' aria-current="page">Experimentierwerkstatt</a></nav><span class="tag">EXPERIMENTELL / OHNE DIALOG</span><h1>Neue Merkmale gezielt untersuchen.</h1><p>Ohrkonturen, Kinn, Wangen und Haaransatz prüfen. Drei Bildvarianten vergleichen und eine auswählen. Dieser Bereich besitzt ein eigenes Arbeitsbild; dein Textdialog wird nicht verändert.</p></header>'''+html[end:]
    html=html.replace('</head>','<link rel="stylesheet" href="/lab.css"></head>')
    html=html.replace('<div class="workspace">',STATIC.joinpath('panel.html').read_text(encoding='utf8')+'<div class="workspace">',1)
    html=html.replace('<section class="card" id="action-panel">','<section class="card" id="action-panel" hidden>')
    html=html.replace('</body>','<script src="/lab.js"></script></body>')
    return html.replace('<title>Gesichtslabor · Farbe & Masken</title>','<title>Gesichtslabor · Experimentierwerkstatt</title>')


def handler_for(workbench):
    if not hasattr(workbench,'lab'):workbench.lab=LabService(workbench.workspace/'experimental_lab')
    service=workbench.lab
    def get(handler,path):
        if path in ('/lab.js','/lab.css'):
            handler.appearance_file(STATIC/path[1:]);return True
        if path=='/api/lab/catalog':
            handler.send(200,dict(features={key:value[0] for key,value in FEATURES.items()},tasks=TASKS));return True
        if path=='/api/lab/source':
            query=parse_qs(urlsplit(handler.path).query);ident=query.get('source_image',[''])[0]
            entry=workbench.get(ident);result_id=query.get('source_result',[''])[0]
            if result_id:
                result=workbench.results.get(result_id)
                if not result or result['image_id']!=ident:raise ValueError('Ergebnis gehört nicht zu diesem Bild.')
                source=result['folder']/'result.png'
            else:source=entry['session'].image_path
            handler.send(200,dict(content=base64.b64encode(source.read_bytes()).decode(),filename='browser-reference.png'));return True
        parts=path.strip('/').split('/')
        if len(parts)==6 and parts[:3]==['api','lab','groups']:
            handler.appearance_file(service.group_artifact(*parts[3:]));return True
        return False
    def post(handler,path,data):
        if path=='/api/lab/jobs':handler.send(202,service.submit_lab(data));return True
        if path=='/api/lab/geometry/review':handler.send(200,service.review_geometry(data));return True
        return False
    return create_handler(service,prefix='/lab',html_transform=render,extra_get=get,extra_post=post,max_body=90_000_000)
