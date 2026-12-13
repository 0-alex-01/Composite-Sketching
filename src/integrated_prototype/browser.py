"""Loopback UI for the shared pipeline, using existing Colab transports."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import threading
from urllib.parse import urlsplit
import webbrowser
from uuid import uuid4
from http.cookies import SimpleCookie
from urllib.parse import parse_qs
import secrets

from PIL import Image, ImageChops

from .session import IntegratedSession

STATIC = Path(__file__).with_name('static')


def png(image):
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


class BrowserWorkbench:
    def __init__(self, workspace='.cache/integrated_browser', *, session=None, starting_faces=None, execution_location='local'):
        if execution_location not in ('local','colab'):raise ValueError('Unbekannter Ausführungsort.')
        self.execution_location=execution_location
        self.session = session if session is not None else IntegratedSession(workspace)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='integrated-ui')
        self.busy = False
        self.message = 'Wähle ein Bild, um zu beginnen.'
        self.error = None
        self.images = {}
        self.snapshot = {}
        from .retrieval import StartingFaces
        self.starting_faces=starting_faces or StartingFaces()
        self.gallery_images={}
        self.cancel_generation=threading.Event()
        self.refresh()

    def refresh(self):
        session = self.session
        pending = session.pending
        images = {}
        images.update(self.gallery_images)
        if session.history:
            original, current = session.original, session.current
            images.update(original=png(original), current=png(current),
                          difference=png(ImageChops.difference(original, current).point(lambda value: min(255, value * 4))))
            if pending is not None and pending['mask'] is not None:
                # Show permission on the actual current image, not only a technical mask.
                mask = pending['mask']
                images['mask'] = png(Image.composite(Image.new('RGB', current.size, '#b7a3ff'), current,
                                                      mask.point(lambda value: round(value * .55))))
        if pending is not None and pending.get('geometry_preview') is not None:
            images['mask'] = png(pending['geometry_preview'])
        prepared = None if pending is None else deepcopy(pending['plan'])
        pending_id = None if pending is None else pending.setdefault('browser_review_id', uuid4().hex)
        self.images = images
        variants=None
        if session.variants:
            batch=session.variants
            variants=dict(id=batch['id'],errors=batch['errors'],diversity=batch['diversity'],candidates=[dict(id=c['id'],seed=c['seed']) for c in batch['candidates']])
            for candidate in batch['candidates']:images['variant-'+candidate['id']]=png(candidate['image'])
        self.snapshot = dict(loaded=bool(session.history), revision=session.revision,execution_location=self.execution_location,
            cursor=session.cursor, total=len(session.history), dialogue=deepcopy(session.dialogue),
            transformations=session.transformations, pending=prepared,
            needs_review=pending is not None and (pending['mask'] is not None or pending.get('geometry_preview') is not None), pending_id=pending_id,
            geometry_review=pending is not None and pending.get('geometry_preview') is not None,
            details=deepcopy(session.last_details),
            qwen=bool(session.engine),text_available=True,queued=len(session.queued),variants=variants,retrieval=deepcopy(self.starting_faces.result),
            retrieval_connected=self.starting_faces.remote is not None,
            sdxl=session.tools.inpainter is not None)

    def state(self):
        with self.lock:
            return dict(deepcopy(self.snapshot), busy=self.busy, message=self.message, error=self.error)

    def submit(self, kind, payload):
        if kind not in ('upload', 'text', 'apply', 'control', 'prepare', 'connect', 'disconnect', 'cancel','search','select-start','select-variant'):
            raise ValueError('Unbekannter Auftrag.')
        with self.lock:
            if self.busy:
                if kind=='cancel':
                    self.cancel_generation.set()
                    self.message='Abbruch angefordert. Die laufende Variante wird noch beendet.'
                    return
                raise ValueError('Bitte die laufende Bearbeitung abwarten.')
            if kind in ('text', 'apply', 'control', 'prepare', 'cancel','select-start','select-variant') and payload.get('revision') != self.session.revision:
                raise ValueError('Der Bildstand hat sich geändert. Seite aktualisieren und erneut versuchen.')
            self.busy, self.error = True, None
            self.cancel_generation.clear()
            self.message = 'Verbindung wird geprüft …' if kind == 'connect' else 'Dein Auftrag wird verarbeitet …'
        self.pool.submit(self.run, kind, payload)

    def run(self, kind, payload):
        session = self.session
        try:
            message = 'Bereit.'
            if kind == 'upload':
                session.load(base64.b64decode(payload.get('content', ''), validate=True))
                message = 'Bild geladen. Beschreibe eine Änderung oder nutze die direkte Auswahl.'
            elif kind=='search':
                result=self.starting_faces.search(payload.get('text',''),offset=payload.get('offset',0),browse=payload.get('browse') is True)
                self.gallery_images={}
                for item in result['results']:
                    from src.face_retrieval.dataset import read_rgb
                    image=read_rgb(self.starting_faces.choose(item['id'],result['ticket']))
                    image.thumbnail((240,240));self.gallery_images['start-'+item['id']]=png(image)
                message=result['label']
            elif kind=='select-start':
                path=self.starting_faces.choose(payload.get('id'),payload.get('ticket'))
                session.load(path.read_bytes())
                self.starting_faces.release()
                message='Startbild gewählt. Beschreibe jetzt deine erste Änderung.'
            elif kind=='select-variant':
                session.select_variant(payload.get('id'),payload.get('group'))
                message='Variante übernommen. Weitere Änderungen sind jetzt möglich.'
            elif kind == 'text':
                text = payload.get('text')
                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 4000:
                    raise ValueError('Bitte einen Wunsch mit 1 bis 4000 Zeichen eingeben.')
                session.interpret(text)
                if session.pending is not None:
                    if session.pending['mask'] is None and session.pending.get('geometry_preview') is None:
                        session.apply(progress=self.progress)
                        message = 'Änderung angewendet.'
                    else:
                        message = 'Bitte den markierten Bereich prüfen und die Änderung bestätigen.'
                else:
                    message = session.dialogue[-1]['content']
            elif kind == 'prepare':
                session.prepare(payload.get('decision'))
                if session.pending['mask'] is None and session.pending.get('geometry_preview') is None:
                    session.apply(progress=self.progress)
                    message = 'Änderung angewendet.'
                else:
                    message = 'Bitte den markierten Bereich prüfen und die Änderung bestätigen.'
            elif kind == 'apply':
                if session.pending is None or payload.get('pending_id') != session.pending.get('browser_review_id'):
                    raise ValueError('Die Auswahl hat sich geändert. Aktuelle Markierung erneut prüfen.')
                if session.pending['plan']['tool']=='inpaint':
                    result=session.generate_variants(count=payload.get('count',3),reviewed=payload.get('reviewed') is True,
                        progress=self.progress,cancelled=self.cancel_generation.is_set)
                    message='Generierung abgebrochen. Der bestätigte Bildstand bleibt erhalten.' if result.get('cancelled') else f'{result["count"]} Varianten bereit. Bitte genau eine auswählen oder alle verwerfen.'
                else:
                    session.apply(reviewed=payload.get('reviewed') is True, progress=self.progress)
                    message = 'Änderung angewendet. Du kannst direkt mit dem nächsten Wunsch fortfahren.'
            elif kind == 'control':
                session.control(payload.get('action'))
                message = session.dialogue[-1]['content']
            elif kind == 'cancel':
                session.pending = session.question = None
                session.variants=None
                session.queued=[]
                message = 'Offenen Wunsch verworfen. Das Bild bleibt erhalten.'
            elif kind in ('connect', 'disconnect'):
                backend = payload.get('backend')
                if backend not in ('qwen', 'sdxl','retrieval'):
                    raise ValueError('Unbekannte Modellverbindung.')
                if kind == 'disconnect':
                    if backend == 'qwen': session.engine = None
                    elif backend=='sdxl': session.tools.inpainter = None
                    else:self.starting_faces.remote=None
                    message = 'Verbindung getrennt.'
                elif backend == 'qwen':
                    from src.face_actions.remote import RemoteActions
                    session.engine = RemoteActions(payload.get('url'), payload.get('token')).connect()
                    message = 'Textmodell verbunden. Du kannst jetzt Änderungswünsche schreiben.'
                elif backend=='retrieval':
                    self.starting_faces.connect(payload.get('url'),payload.get('token'))
                    message='Suchmodell verbunden. Personenbeschreibung eingeben und Startbilder suchen.'
                else:
                    from src.appearance.remote_inpainting import RemoteInpainter
                    session.tools.inpainter = RemoteInpainter(payload.get('url'), payload.get('token')).connect()
                    message = 'Bildmodell verbunden. Inpainting ist bereit.'
            if kind in ('text','apply','select-variant') and session.variants is None:
                while session.queued and session.pending is None:
                    session.prepare_next()
                    if session.pending['mask'] is not None or session.pending.get('geometry_preview') is not None:
                        message='Nächste Änderung vorbereitet. Bitte den markierten Bereich prüfen.'
                        break
                    session.apply(progress=self.progress)
            with self.lock:
                self.refresh()
                self.message = message
        except Exception as error:
            with self.lock:
                session.last_details=dict(session.last_details,execution_error=dict(type=type(error).__name__,message=str(error)))
                self.refresh()
                technical=str(error)
                if isinstance(error,MemoryError) or 'out of memory' in technical.lower():
                    self.error='Der Arbeitsspeicher reicht nicht aus. Andere Anwendungen schließen oder Colab verwenden. Der bestätigte Bildstand bleibt erhalten.'
                elif isinstance(error,ValueError) and '\n' not in technical and len(technical)<500:
                    self.error=technical
                else:
                    self.error='Die Bearbeitung ist fehlgeschlagen. Der bestätigte Bildstand bleibt erhalten. Details stehen in der Entwickleransicht.'
                self.message = 'Der Auftrag konnte nicht abgeschlossen werden.'
        finally:
            with self.lock:
                self.busy = False

    def progress(self, message):
        with self.lock:
            self.message = message

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def create_server(workbench, port=8766, *, trusted_origins=(), proxy_token=None):
    # Explicit opt-in for the authenticated Colab kernel proxy. Local runs keep
    # their original localhost-only policy; arbitrary forwarded headers do not
    # grant access. No public bind address is introduced.
    proxies = set(trusted_origins)
    if proxy_token is not None and (not proxies or len(proxy_token)<32):
        raise ValueError('Proxy-Zugriff benötigt einen langen Sitzungsschlüssel und explizite HTTPS-Ursprünge.')
    for origin in proxies:
        parts = urlsplit(origin)
        if parts.scheme != 'https' or not parts.hostname or parts.path not in ('', '/') or parts.query or parts.fragment:
            raise ValueError('Proxy muss ein vollständiger HTTPS-Ursprung ohne Pfad sein.')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def check(self, *, write=False):
            cookie=SimpleCookie()
            try:cookie.load(self.headers.get('Cookie',''))
            except Exception:pass
            supplied=parse_qs(urlsplit(self.path).query).get('studio_key',[''])[0]
            saved=cookie.get('studio_key')
            authenticated=proxy_token is not None and any(secrets.compare_digest(value,proxy_token)
                for value in (supplied,saved.value if saved else ''))
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if proxy_token is not None and not authenticated:
                raise ValueError('Studio-Sitzungsschlüssel fehlt. Studio über die Notebookzelle öffnen.')
            if not authenticated and self.headers.get('Host') not in allowed | {urlsplit(origin).netloc for origin in proxies}:
                raise ValueError('Nur Zugriff über localhost erlaubt.')
            origin = self.headers.get('Origin')
            if origin and origin not in {'http://' + host for host in allowed} | proxies:
                raise ValueError('Anfragen anderer Webseiten werden abgewiesen.')
            if write and self.headers.get('X-Workbench') != '1':
                raise ValueError('Bitte die lokale Oberfläche verwenden.')

        def send(self, code, body, content_type='application/json; charset=utf-8', download=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            if proxy_token and secrets.compare_digest(parse_qs(urlsplit(self.path).query).get('studio_key',[''])[0],proxy_token):
                self.send_header('Set-Cookie',f'studio_key={proxy_token}; Path=/; HttpOnly; Secure; SameSite=None')
            if download:
                self.send_header('Content-Disposition', f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                self.check()
                path = urlsplit(self.path).path
                if path in ('/', '/app.js', '/style.css'):
                    file = STATIC / ('index.html' if path == '/' else path[1:])
                    return self.send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or 'text/plain')
                if path == '/api/state':
                    return self.send(200, workbench.state())
                if path == '/api/catalog':
                    from src.face_actions.contract import PALETTES, STYLES, HAIRSTYLES, warp_keys
                    from src.llm_edit.catalog import CATALOG, TITLES
                    from src.landmarks.mapping import FEATURES
                    return self.send(200, dict(regions={key: TITLES[key] for key in (*FEATURES, 'ears','face')},
                        controls=[dict(region=region, operation=operation, label=spec.label)
                                  for (region, operation), spec in CATALOG.items() if (region,operation) in warp_keys()],
                        palettes=PALETTES, styles=STYLES, hairstyles=HAIRSTYLES))
                if path.startswith('/images/'):
                    name = path.removeprefix('/images/').removesuffix('.png')
                    with workbench.lock:
                        data = workbench.images.get(name)
                    if data is None: raise ValueError('Bild noch nicht verfügbar.')
                    return self.send(200, data, 'image/png', 'gesicht.png' if name == 'download' else None)
                if path == '/export.png':
                    with workbench.lock:
                        data = workbench.images.get('current')
                    if data is None: raise ValueError('Zuerst ein Bild laden.')
                    return self.send(200, data, 'image/png', 'gesicht.png')
                if path == '/export.json':
                    with workbench.lock:
                        session=workbench.session
                        data=dict(dialogue=deepcopy(session.dialogue),transformations=session.transformations,
                                  interpretations=deepcopy(session.interpretations))
                    return self.send(200, json.dumps(data, ensure_ascii=False, indent=2).encode(),
                        'application/json', 'bearbeitungsverlauf.json')
                if path == '/export.zip':
                    with workbench.lock:data=workbench.session.export_bundle()
                    return self.send(200,data,'application/zip','gesichter-sitzung.zip')
                self.send(404, dict(error='Nicht gefunden.'))
            except (ValueError, OSError) as error:
                self.send(400, dict(error=str(error)))

        def do_POST(self):
            try:
                self.check(write=True)
                if urlsplit(self.path).path != '/api/action':
                    return self.send(404, dict(error='Nicht gefunden.'))
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 28_000_000:
                    raise ValueError('Anfrage leer oder zu groß. Bildlimit: 20 MB.')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict): raise ValueError('JSON-Objekt erwartet.')
                workbench.submit(payload.get('kind'), payload)
                self.send(202, dict(accepted=True))
            except (ValueError, TypeError) as error:
                self.send(400, dict(error=str(error)))

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description='Gesichter: integrierte lokale Browseroberfläche')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--workspace', default='.cache/integrated_browser')
    parser.add_argument('--prepared',default='.cache/ffhq')
    parser.add_argument('--index',default='.cache/ffhq-index')
    parser.add_argument('--local-qwen',action='store_true',help='Optional lokales Qwen-GGUF statt regelbasierter deutscher Steuerung')
    args = parser.parse_args()
    from .retrieval import StartingFaces
    workbench = BrowserWorkbench(args.workspace,starting_faces=StartingFaces(args.prepared,args.index))
    if args.local_qwen:
        from .language import LocalQwenActions
        workbench.session.engine=LocalQwenActions()
        workbench.refresh()
    server = create_server(workbench, args.port)
    url = f'http://localhost:{server.server_port}'
    print('Gesichter ist bereit:', url, flush=True)
    if not args.no_browser: webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        workbench.close()


if __name__ == '__main__':
    main()
