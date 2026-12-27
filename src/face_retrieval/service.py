"""Authenticated Colab indexing/retrieval service with one serialized GPU worker."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from uuid import uuid4
from functools import partial

from .dataset import signature, read_rgb, resolve_image
from .engine import RetrievalEngine
from .models import REGISTRY

PROTOCOL = 'face-retrieval-v1'


class Worker:
    def __init__(self, workspace, *, engine=None,allow_download=False):
        self.root = Path(workspace); self.root.mkdir(parents=True, exist_ok=True)
        from .models import load_encoder
        self.engine = engine if engine is not None else RetrievalEngine(self.root,factory=partial(load_encoder,allow_download=allow_download))
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.RLock()
        self.job = dict(status='idle', message='Bereit')

    def dataset(self, manifest):
        with self.lock:
            if self.job['status'] == 'running': raise ValueError('GPU-Auftrag zuerst abwarten.')
            images = manifest.get('images')
            if not isinstance(images, list) or not 1 <= len(images) <= 10000:
                raise ValueError('Ein bis 10000 Bilder übergeben.')
            if manifest.get('fingerprint') != signature(images): raise ValueError('Manifest-Fingerabdruck stimmt nicht.')
            seen = set()
            for record in images:
                if not isinstance(record, dict) or set(record) != {'id', 'relative_path', 'sha256', 'size', 'bytes'}:
                    raise ValueError('Ungültiger Bildeintrag.')
                relative = record['relative_path']
                if not isinstance(relative, str) or relative.startswith('/') or '\\' in relative or ':' in relative or '..' in relative.split('/'):
                    raise ValueError('Ungültiger relativer Bildpfad.')
                if record['id'] != signature(relative)[:24] or record['id'] in seen:
                    raise ValueError('Ungültige oder doppelte Bild-ID.')
                seen.add(record['id'])
                if not isinstance(record['sha256'], str) or len(record['sha256']) != 64:
                    raise ValueError('Ungültige Prüfsumme.')
                if type(record['bytes']) is not int or not 1 <= record['bytes'] <= 20_000_000:
                    raise ValueError('Einzelbilder dürfen maximal 20 MB groß sein.')
            root = self.root / 'datasets' / manifest['fingerprint']
            root.mkdir(parents=True, exist_ok=True)
            self.engine.dataset = dict(manifest, root=str(root))
            self.engine.indexes.clear()
            missing = []
            for record in images:
                path = resolve_image(self.engine.dataset, record['id'])
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                    missing.append(record['id'])
            return dict(missing=missing, count=len(images), fingerprint=manifest['fingerprint'])

    def upload(self, payload):
        with self.lock:
            if self.job['status'] == 'running': raise ValueError('GPU-Auftrag zuerst abwarten.')
            dataset = self.engine.dataset
            if dataset is None or payload.get('fingerprint') != dataset['fingerprint']:
                raise ValueError('Falscher Bildbestand.')
            files = payload.get('files')
            if not isinstance(files, list) or not 1 <= len(files) <= 16: raise ValueError('1 bis 16 Bilder pro Upload.')
            lookup = {record['id']: record for record in dataset['images']}
            for item in files:
                record = lookup.get(item.get('id'))
                if record is None: raise ValueError('Unbekannte Bild-ID.')
                data = base64.b64decode(item.get('content', ''), validate=True)
                if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                    raise ValueError('Bildinhalt hat sich geändert oder ist unvollständig.')
                path = resolve_image(dataset, record['id']); path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + '.tmp')
                temporary.write_bytes(data)
                if list(read_rgb(temporary).size) != record['size']:
                    temporary.unlink(missing_ok=True)
                    raise ValueError('Bildgröße stimmt nicht.')
                temporary.replace(path)
            return dict(uploaded=len(files))

    def submit(self, payload):
        with self.lock:
            if self.job['status'] == 'running': raise ValueError('GPU bearbeitet bereits einen Auftrag.')
            if self.engine.dataset is None or payload.get('fingerprint') != self.engine.dataset['fingerprint']:
                raise ValueError('Bildbestand zuerst übertragen.')
            if payload.get('kind') not in ('index', 'retrieve'): raise ValueError('Unbekannter Auftrag.')
            models = payload.get('models')
            if not isinstance(models, list) or not models or any(name not in REGISTRY for name in models):
                raise ValueError('Gültige Modelle auswählen.')
            ident = uuid4().hex
            self.job = dict(id=ident, status='running', message='GPU-Auftrag beginnt')
        self.pool.submit(self.run, payload)
        return dict(id=ident)

    def run(self, payload):
        try:
            result = dict(results=[], measurements=[], failures={}, indexes={})
            for name in sorted(set(payload['models']), key=lambda name: {'clip': 0, 'flip': 1, 'flip_itm': 2, 'farl': 3}[name]):
                try:
                    if payload['kind'] == 'index':
                        result['indexes'][name] = self.engine.index(name, batch_size=payload.get('batch_size', 16), progress=self.progress)
                    else:
                        queries = payload.get('queries')
                        if not isinstance(queries, list) or not 1 <= len(queries) <= 100: raise ValueError('Ungültige Abfragen.')
                        for query in queries:
                            self.progress(f'{REGISTRY[name]["name"]} · {query["id"]}')
                            response = self.engine.retrieve(query['text'], [name], top_k=payload.get('top_k', 10),
                                query_id=query['id'], progress=self.progress)
                            for key in ('results', 'measurements'): result[key].extend(response[key])
                            result['failures'].update(response['failures'])
                except Exception as error:
                    result['failures'][name] = str(error)
            result['dataset_fingerprint'] = self.engine.dataset['fingerprint']
            result['run_id'] = self.job['id']
            for record in result['results'] + result['measurements']:
                record['run_id'] = self.job['id']
            with self.lock: self.job.update(status='done', message='Auftrag abgeschlossen', result=result)
        except Exception as error:
            with self.lock: self.job.update(status='error', message=str(error))

    def progress(self, message):
        with self.lock: self.job['message'] = message

    def state(self):
        with self.lock: return dict(self.job)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def start_service(workspace='/content/face_retrieval', *, port=8791, worker=None):
    worker = worker if worker is not None else Worker(workspace)
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def send(self, code, payload):
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
        def auth(self):
            if not hmac.compare_digest(self.headers.get('Authorization', '').encode(), ('Bearer ' + token).encode()):
                self.send(401, dict(error='Nicht autorisiert.')); return False
            return True
        def do_GET(self):
            if not self.auth(): return
            if self.path == '/health': return self.send(200, dict(service=PROTOCOL, models=REGISTRY))
            if self.path.startswith('/jobs/'):
                state = worker.state()
                if state.get('id') == self.path.split('/')[-1]: return self.send(200, state)
            self.send(404, dict(error='Nicht gefunden.'))
        def do_POST(self):
            if not self.auth(): return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 48_000_000: raise ValueError('Anfrage leer oder zu groß.')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict): raise ValueError('JSON-Objekt erwartet.')
                if self.path == '/dataset': return self.send(200, worker.dataset(payload))
                if self.path == '/images': return self.send(200, worker.upload(payload))
                if self.path == '/jobs': return self.send(202, worker.submit(payload))
                self.send(404, dict(error='Nicht gefunden.'))
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.send(400, dict(error=str(error)))
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, worker, token
