"""Independent localhost retrieval UI. The manipulation prototype is never imported."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import shutil
import threading
from urllib.parse import urlsplit
from uuid import uuid4
import webbrowser
from zipfile import ZipFile, ZIP_DEFLATED

from .dataset import DEFAULT_DATASET, discover, read_rgb, resolve_image, signature
from .evaluation import tasks, aggregate, LABELS
from .export import write_json, export_results
from .models import REGISTRY
from .remote import RemoteRetrieval

STATIC = Path(__file__).with_name('static')
QUERIES = Path(__file__).with_name('queries.json')


class Workbench:
    def __init__(self, dataset_path=DEFAULT_DATASET, results='.cache/face_retrieval/results'):
        self.path = str(dataset_path)
        self.root = Path(results); self.root.mkdir(parents=True, exist_ok=True)
        self.dataset = None; self.remote = None
        self.queries = json.loads(QUERIES.read_text(encoding='utf-8'))
        self.fixed_queries_fingerprint = signature(self.queries)
        self.results = []; self.measurements = []; self.annotations = {}; self.failures = {}
        self.lock = threading.RLock(); self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False; self.message = 'Bildbestand laden, danach Colab verbinden.'; self.error = None
        self.download = None; self.selected = None

    def state(self):
        with self.lock:
            dataset = None if self.dataset is None else dict(
                {key: value for key, value in self.dataset.items() if key != 'images'}, count=len(self.dataset['images']))
            return dict(busy=self.busy, message=self.message, error=self.error, connected=self.remote is not None,
                dataset=dataset, dataset_path=self.path, models=REGISTRY, queries=self.queries, results=deepcopy(self.results),
                failures=deepcopy(self.failures), metrics=aggregate(self.results, self.queries, self.annotations),
                measurements=deepcopy(self.measurements),
                tasks=tasks(self.results, self.queries), annotations=deepcopy(self.annotations),
                export_ready=self.download is not None, selected=self.selected)

    def progress(self, message):
        with self.lock: self.message = message

    def submit(self, payload):
        if payload.get('kind') not in ('dataset', 'connect', 'index', 'retrieve', 'benchmark', 'annotate', 'export', 'select'):
            raise ValueError('Unbekannter Auftrag.')
        with self.lock:
            if self.busy: raise ValueError('Bitte den laufenden Auftrag abwarten.')
            self.busy = True; self.error = None; self.message = 'Auftrag wird verarbeitet …'
        self.pool.submit(self.run, payload)

    def save(self):
        if self.dataset:
            folder = self.root / self.dataset['fingerprint']; folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / ('session-' + self.fixed_queries_fingerprint + '.json'), dict(queries=self.queries, results=self.results,
                measurements=self.measurements, annotations=self.annotations, failures=self.failures))

    def run(self, payload):
        try:
            kind = payload['kind']
            if kind == 'dataset':
                self.progress('Bilder werden gelesen und geprüft …')
                dataset = discover(payload.get('path') or self.path)
                with self.lock:
                    self.dataset = dataset; self.path = dataset['root']
                    self.results = []; self.measurements = []; self.annotations = {}; self.failures = {}
                    self.queries = json.loads(QUERIES.read_text(encoding='utf-8'))
                    saved = self.root / dataset['fingerprint'] / ('session-' + self.fixed_queries_fingerprint + '.json')
                    if saved.is_file():
                        previous = json.loads(saved.read_text(encoding='utf-8'))
                        for key in ('results', 'queries', 'measurements', 'annotations', 'failures'):
                            setattr(self, key, previous[key])
                    self.selected = None; self.download = None
                self.progress(f'{len(dataset["images"])} gültige Bilder geladen; {len(dataset["invalid"])} ungültig. '
                              + ('' if dataset['count_matches'] else 'Hinweis: Der Bestand enthält nicht genau 1000 gültige Bilder.'))
            elif kind == 'connect':
                remote = RemoteRetrieval(payload.get('url'), payload.get('token')).connect()
                with self.lock: self.remote = remote
                self.progress('Colab verbunden. Nun Bilder übertragen und Modelle indexieren.')
            elif kind in ('index', 'retrieve', 'benchmark'):
                if self.dataset is None or self.remote is None: raise ValueError('Zuerst Bilder laden und Colab verbinden.')
                models = payload.get('models')
                if not isinstance(models, list) or not models or any(name not in REGISTRY for name in models):
                    raise ValueError('Mindestens ein gültiges Modell auswählen.')
                self.remote.upload(self.dataset, self.progress)
                job = dict(kind='index' if kind == 'index' else 'retrieve', models=models,
                           fingerprint=self.dataset['fingerprint'], top_k=10, batch_size=payload.get('batch_size', 16))
                if kind != 'index':
                    if kind == 'benchmark': queries = [query for query in self.queries if query['id'].startswith('Q')]
                    else:
                        query_id = payload.get('query_id')
                        query = next((query for query in self.queries if query['id'] == query_id), None)
                        if query is None:
                            text = payload.get('text', '').strip()
                            attrs = payload.get('attributes', [])
                            if not text or len(text) > 4000 or not isinstance(attrs, list) or any(not isinstance(attr, str) or not attr.strip() for attr in attrs):
                                raise ValueError('Beschreibung und gegebenenfalls Attribute eingeben.')
                            query = dict(id='custom-' + signature(dict(text=text, attributes=attrs))[:12],
                                         text=text, attributes=list(dict.fromkeys(attrs)), category='Custom')
                            if not any(item['id'] == query['id'] for item in self.queries): self.queries.append(query)
                        queries = [query]
                    job.update(queries=queries, top_k=max(10, min(100, int(payload.get('top_k', 10)))))
                response = self.remote.run(job, self.progress)
                with self.lock:
                    self.failures = response['failures']
                    if kind != 'index':
                        replaced = {(query['id'], model) for query in queries for model in models}
                        self.results = [row for row in self.results if (row['query_id'], row['model']) not in replaced] + response['results']
                        self.measurements.extend(response['measurements'])
                    else:
                        self.measurements.append(dict(kind='index', indexes=response['indexes']))
                    self.download = None; self.save()
                self.progress('Abgeschlossen. Ergebnisse vergleichen und bei Bedarf blind bewerten.' if not self.failures
                              else 'Teilweise abgeschlossen. Die Modellhinweise zeigen fehlgeschlagene Varianten.')
            elif kind == 'annotate':
                query_id, image_id, labels = payload.get('query_id'), payload.get('image_id'), payload.get('labels')
                query = next((item for item in self.queries if item['id'] == query_id), None)
                if (query is None or not isinstance(labels, dict) or set(labels) != set(query['attributes'])
                    or any(value not in LABELS for value in labels.values())
                    or not any(row['query_id'] == query_id and row['image_id'] == image_id for row in self.results)):
                    raise ValueError('Bitte jedes angefragte Attribut gültig bewerten.')
                with self.lock:
                    self.annotations.setdefault(query_id, {})[image_id] = labels
                    self.download = None; self.save()
                self.progress('Bewertung gespeichert; identische Bild-Abfrage-Paare gelten für alle Modelle.')
            elif kind == 'select':
                if self.dataset is None: raise ValueError('Zuerst Bilder laden.')
                path = resolve_image(self.dataset, payload.get('image_id'))
                folder = self.root / self.dataset['fingerprint'] / 'selected'; folder.mkdir(parents=True, exist_ok=True)
                target = folder / (payload['image_id'] + path.suffix)
                shutil.copy2(path, target)
                with self.lock:
                    self.selected = dict(image_id=payload['image_id'], original_path=str(path), exported_path=str(target.resolve()))
                    write_json(folder / 'selection.json', self.selected)
                self.progress('Startbild ausgewählt und als unveränderte Kopie exportiert.')
            elif kind == 'export':
                if not self.results: raise ValueError('Zuerst Retrieval ausführen.')
                folder = self.root / self.dataset['fingerprint'] / ('export-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:6])
                export_results(folder, dataset=self.dataset, results=self.results, queries=self.queries,
                    annotations=self.annotations, metrics=aggregate(self.results, self.queries, self.annotations),
                    measurements=self.measurements, failures=self.failures)
                archive = folder.with_suffix('.zip')
                with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
                    for path in folder.iterdir(): zipped.write(path, path.name)
                with self.lock: self.download = archive
                self.progress('CSV, JSON, Bewertungen, Laufzeiten und Vergleichsabbildungen exportiert.')
        except Exception as error:
            with self.lock: self.error = str(error); self.message = 'Auftrag fehlgeschlagen; vorhandene Ergebnisse bleiben erhalten.'
        finally:
            with self.lock: self.busy = False

    def close(self): self.pool.shutdown(wait=True, cancel_futures=True)


def create_server(workbench, port=8770):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def check(self, write=False):
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if self.headers.get('Host') not in allowed: raise ValueError('Nur localhost erlaubt.')
            if self.headers.get('Origin') and self.headers['Origin'] not in {'http://' + host for host in allowed}:
                raise ValueError('Fremde Webseite abgewiesen.')
            if write and self.headers.get('X-Retrieval') != '1': raise ValueError('Lokale Oberfläche verwenden.')
        def send(self, code, body, content_type='application/json; charset=utf-8', filename=None):
            if not isinstance(body, bytes): body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code); self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff'); self.send_header('Referrer-Policy', 'no-referrer')
            if filename: self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            try:
                self.check(); path = urlsplit(self.path).path
                if path in ('/', '/style.css', '/app.js'):
                    file = STATIC / ('index.html' if path == '/' else path[1:])
                    return self.send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or 'text/plain')
                if path == '/api/state': return self.send(200, workbench.state())
                if path.startswith('/image/'):
                    if workbench.dataset is None: raise ValueError('Bildbestand fehlt.')
                    image = read_rgb(resolve_image(workbench.dataset, path.split('/')[-1]))
                    image.thumbnail((480, 480)); stream = BytesIO(); image.save(stream, format='JPEG', quality=90)
                    return self.send(200, stream.getvalue(), 'image/jpeg')
                if path == '/export.zip' and workbench.download:
                    return self.send(200, workbench.download.read_bytes(), 'application/zip', 'face-retrieval-results.zip')
                if path == '/selected' and workbench.selected:
                    file = Path(workbench.selected['exported_path'])
                    return self.send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or 'application/octet-stream', file.name)
                self.send(404, dict(error='Nicht gefunden.'))
            except (ValueError, OSError) as error: self.send(400, dict(error=str(error)))
        def do_POST(self):
            try:
                self.check(True)
                if self.path != '/api/action': return self.send(404, dict(error='Nicht gefunden.'))
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 100000: raise ValueError('Anfrage leer oder zu groß.')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict): raise ValueError('JSON-Objekt erwartet.')
                workbench.submit(payload); self.send(202, dict(accepted=True))
            except (ValueError, TypeError) as error: self.send(400, dict(error=str(error)))
    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description='Facial Retrieval Lab · unabhängiges Experiment')
    parser.add_argument('--dataset', default=str(DEFAULT_DATASET))
    parser.add_argument('--results', default='.cache/face_retrieval/results')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args(); workbench = Workbench(args.dataset, args.results)
    server = create_server(workbench, args.port); url = f'http://localhost:{server.server_port}'
    print('Facial Retrieval Lab:', url, flush=True)
    if not args.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); workbench.close()


if __name__ == '__main__': main()
