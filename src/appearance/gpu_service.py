"""Authenticated asynchronous SDXL worker, suitable for an interactive GPU host."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import hmac
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from .packages import MODEL_ID, PREPARATION_VERSION, PRESETS, load_request
from .diagnostics import FILES,VERSION as DIAGNOSTICS_VERSION

PROTOCOL = 'appearance-sdxl-v1'
MAX_TRANSFER = 20_000_000


class GpuWorker:
    def __init__(self, engine, workspace):
        self.engine, self.workspace = engine, Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.jobs, self.active = {}, None
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sdxl')

    def health(self):
        with self.lock:
            return dict(service=PROTOCOL, model_id=MODEL_ID, loaded=self.engine.pipeline is not None,
                        busy=self.active is not None,preparation_version=PREPARATION_VERSION,
                        supported_operations=sorted(PRESETS),diagnostics_version=DIAGNOSTICS_VERSION)

    def submit(self, content):
        if not 0 < len(content) <= MAX_TRANSFER:
            raise ValueError('Testauftrag maximal 20 MB.')
        # Validate before queueing, allocating a model or trusting archive paths.
        load_request(BytesIO(content))
        with self.lock:
            if self.active is not None:
                raise BlockingIOError('Die GPU bearbeitet bereits einen Auftrag. Bitte abwarten.')
            ident = uuid4().hex
            folder = self.workspace / ident
            folder.mkdir()
            source = folder / 'request.zip';source.write_bytes(content)
            self.active = ident
            self.jobs[ident] = dict(id=ident, status='running', phase='Auftrag geprüft', started=time.monotonic())
            self.pool.submit(self._run, ident, source, folder)
            return dict(id=ident)

    def _run(self, ident, source, folder):
        def progress(phase):
            with self.lock:self.jobs[ident]['phase'] = str(phase)[:300]
        try:
            outcome = self.engine.run(source, folder / 'outputs', progress=progress)
            # Transfer only the files needed for independent local validation.
            archive = folder / 'result.zip'
            with ZipFile(archive, 'w', ZIP_DEFLATED) as target:
                for name in ('base.png', 'mask.png', 'result.png', 'request.json'):
                    target.write(Path(outcome['folder']) / name, name)
                for name in FILES:
                    path=Path(outcome['folder'])/name
                    if path.is_file():target.write(path,name)
            if archive.stat().st_size > MAX_TRANSFER:
                raise ValueError('Ergebnis größer als 20 MB. Ein kleineres Ausgangsbild verwenden.')
            with self.lock:self.jobs[ident].update(status='done', phase='Ergebnis bereit', result=archive)
        except Exception as error:
            import traceback
            traceback.print_exc()
            message = ('GPU-Speicher erschöpft. Mit 512/768 Pixeln testen und andere GPU-Modelle entladen.'
                       if 'out of memory' in str(error).lower() else str(error)[:400] if isinstance(error,ValueError) else
                       'SDXL-Bearbeitung fehlgeschlagen. Ausgabe im GPU-Notebook prüfen.')
            with self.lock:self.jobs[ident].update(status='error', error=message)
        finally:
            with self.lock:self.active = None

    def state(self, ident):
        with self.lock:
            if ident not in self.jobs:raise ValueError('GPU-Auftrag nicht gefunden.')
            state = {k:v for k,v in self.jobs[ident].items() if k != 'result'}
        state['elapsed'] = round(time.monotonic() - state.pop('started'), 1)
        return state

    def result(self, ident):
        with self.lock:
            if ident not in self.jobs or self.jobs[ident]['status'] != 'done':
                raise ValueError('GPU-Ergebnis noch nicht verfügbar.')
            return self.jobs[ident]['result'].read_bytes()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def create_gpu_server(worker, port=8788, token=None):
    token = secrets.token_urlsafe(32) if token is None else token
    if not isinstance(token, str) or len(token) < 20 or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError('Verbindungscode mit mindestens 20 ASCII-Zeichen ohne Leerraum erforderlich.')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):pass  # Never log headers, tokens or image content.

        def send(self, code, data, kind='application/json'):
            if not isinstance(data, bytes):data = json.dumps(data, ensure_ascii=False).encode('utf8')
            self.send_response(code)
            for key, value in {'Content-Type':kind, 'Content-Length':str(len(data)),
                'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff'}.items():self.send_header(key,value)
            self.end_headers();self.wfile.write(data)

        def authorized(self):
            actual = self.headers.get('Authorization', '').encode('utf8')
            if not hmac.compare_digest(actual, ('Bearer '+token).encode('ascii')):
                self.send(401, dict(error='Verbindungscode stimmt nicht.'));return False
            return True

        def do_GET(self):
            if not self.authorized():return
            path = urlsplit(self.path).path
            try:
                if path == '/health':return self.send(200, worker.health())
                parts = path.strip('/').split('/')
                if len(parts) == 2 and parts[0] == 'jobs':return self.send(200, worker.state(parts[1]))
                if len(parts) == 3 and parts[0] == 'jobs' and parts[2] == 'result':
                    return self.send(200, worker.result(parts[1]), 'application/zip')
                self.send(404,dict(error='Nicht gefunden.'))
            except ValueError as error:self.send(404,dict(error=str(error)))

        def do_POST(self):
            if not self.authorized():return
            if urlsplit(self.path).path != '/jobs':return self.send(404,dict(error='Nicht gefunden.'))
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= MAX_TRANSFER:raise ValueError('Testauftrag maximal 20 MB.')
                if self.headers.get('Content-Type') != 'application/zip':raise ValueError('ZIP-Auftrag erwartet.')
                self.connection.settimeout(60)
                content = self.rfile.read(size)
                if len(content) != size:raise ValueError('Unvollständiger Upload.')
                self.send(202,worker.submit(content))
            except BlockingIOError as error:self.send(429,dict(error=str(error)))
            except Exception:
                self.send(400,dict(error='Ungültiger Bild-/Maskenauftrag; aktuellen lokalen Editor verwenden.'))
    return ThreadingHTTPServer(('127.0.0.1',port),Handler), token


def start_service(engine, workspace, port=8788, token=None):
    worker = GpuWorker(engine,workspace)
    server, token = create_gpu_server(worker,port,token)
    threading.Thread(target=server.serve_forever,daemon=True,name='sdxl-http').start()
    return server, worker, token


def main():
    import argparse
    from .inpainting import SdxlInpainter
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8788)
    parser.add_argument('--workspace',type=Path,default=Path('.cache/appearance_gpu'))
    args=parser.parse_args()
    engine=SdxlInpainter().load()
    worker=GpuWorker(engine,args.workspace);server,token=create_gpu_server(worker,args.port)
    print('GPU-Dienst:',f'http://127.0.0.1:{server.server_port}',flush=True)
    print('Verbindungscode:',token,flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();worker.close()


if __name__=='__main__':main()
