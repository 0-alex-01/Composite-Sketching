"""Loopback-only manual editor, independent of the existing dialogue application."""
import argparse
import base64
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser

from PIL import Image
from .service import AppearanceService, read_mask, mask_payload

STATIC = Path(__file__).with_name('static')


def create_handler(service, *, prefix='', html_transform=None, extra_get=None, extra_post=None,max_body=29_000_000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):pass

        def send(self, code, body, content_type='application/json; charset=utf-8', filename=None):
            if not isinstance(body, bytes):body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(code)
            for key, value in {'Content-Type':content_type, 'Content-Length':str(len(body)),
                'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff', 'Referrer-Policy':'no-referrer'}.items():
                self.send_header(key, value)
            if filename:self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.end_headers();self.wfile.write(body)

        def check_host(self):
            hosts = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if self.headers.get('Host') not in hosts or self.headers.get('Origin', 'http://' + self.headers.get('Host', '')) not in {'http://' + host for host in hosts}:
                raise ValueError('Nur Zugriff aus der lokalen Anwendung erlaubt.')

        def appearance_file(self, path):
            content=path.read_bytes()
            if path.name=='index.html':
                html=content.decode('utf8')
                if html_transform:html=html_transform(html)
                if prefix:html=html.replace('href="/','href="'+prefix+'/').replace('src="/','src="'+prefix+'/')
                content=html.encode('utf8')
            self.send(200, content, mimetypes.guess_type(path.name)[0] or 'application/octet-stream',
                      path.name if path.suffix in ('.zip', '.json') else None)

        def do_GET(self):
            try:
                self.check_host()
                path = urlsplit(self.path).path
                if prefix:path=path[len(prefix):] or '/'
                if extra_get and extra_get(self,path):return
                if path == '/':return self.appearance_file(STATIC / 'index.html')
                if path == '/appearance_inpainting.ipynb':
                    return self.appearance_file(Path(__file__).resolve().parents[2] / 'notebooks' / 'appearance' / 'appearance_inpainting.ipynb')
                if path == '/appearance_gpu_service.ipynb':
                    return self.appearance_file(Path(__file__).resolve().parents[2] / 'notebooks' / 'appearance' / 'appearance_gpu_service.ipynb')
                if path == '/face_actions_qwen.ipynb':
                    return self.appearance_file(Path(__file__).resolve().parents[2] / 'notebooks/appearance/face_actions_qwen.ipynb')
                if path == '/api/inpainting/connection':return self.send(200,service.connection())
                if path == '/api/actions/connection':return self.send(200,service.actions_connection())
                if path == '/api/actions/cases':
                    from src.face_actions.check import CASES
                    from src.face_actions.contract import PROMPT_VERSION
                    return self.send(200,dict(prompt_version=PROMPT_VERSION,
                        cases=json.loads(CASES.read_text(encoding='utf8'))))
                if path in ('/app.js', '/style.css'):return self.appearance_file(STATIC / path[1:])
                parts = path.strip('/').split('/')
                if len(parts) == 3 and parts[:2] == ['api', 'jobs']:
                    return self.send(200, service.state(parts[2]))
                if len(parts) == 4 and parts[:2] == ['api', 'images']:
                    if parts[3] == 'mask-data':
                        with Image.open(service.artifact(parts[2], 'mask.png')) as mask:
                            return self.send(200, mask_payload(mask))
                    return self.appearance_file(service.artifact(parts[2], parts[3]))
                if len(parts) == 6 and parts[:2] == ['api', 'images'] and parts[3] == 'runs':
                    if parts[5]=='mask-data':
                        with Image.open(service.artifact(parts[2],'mask.png',parts[4])) as mask:
                            return self.send(200,mask_payload(mask))
                    return self.appearance_file(service.artifact(parts[2], parts[5], parts[4]))
                self.send(404, dict(error='Nicht gefunden.'))
            except (ValueError, OSError) as error:self.send(404, dict(error=str(error)))

        def do_POST(self):
            try:
                self.check_host()
                if self.headers.get('X-Appearance') != '1':raise ValueError('Anfrage muss aus der Testoberfläche stammen.')
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= max_body:raise ValueError('Anfrage zu groß oder leer.')
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):raise ValueError('JSON-Objekt erwartet.')
                path = urlsplit(self.path).path
                if prefix:path=path[len(prefix):] or '/'
                if extra_post and extra_post(self,path,data):return
                if path == '/api/images':
                    return self.send(200, service.upload(base64.b64decode(data.get('content', ''), validate=True), data.get('filename', 'image')))
                if path == '/api/jobs':return self.send(202, service.submit(data))
                if path == '/api/masks/review':return self.send(200,service.review_mask(data))
                if path == '/api/actions/connection':return self.send(200,service.configure_actions(data))
                if path == '/api/actions/interpret':return self.send(202,service.interpret_action(data.get('text')))
                if path == '/api/actions/plan':return self.send(200,service.action_plan(data.get('decision')))
                if path == '/api/actions/prepare':return self.send(202,service.prepare_action(data))
                if path == '/api/actions/apply':return self.send(202,service.apply_action(data))
                if path == '/api/inpainting/connection':
                    return self.send(200,service.configure_remote(data.get('url'),data.get('token'),
                        disconnect=data.get('disconnect') is True))
                if path in ('/api/masks/decode', '/api/masks/png'):
                    entry = service.entry(data.get('image_id'))
                    mask = read_mask(data.get('mask'), entry['base'].size)
                    if path.endswith('/decode'):
                        return self.send(200, mask_payload(mask))
                    stream = BytesIO();mask.save(stream, format='PNG')
                    return self.send(200, stream.getvalue(), 'image/png', 'mask.png')
                self.send(404, dict(error='Nicht gefunden.'))
            except (ValueError, TypeError, OSError) as error:self.send(400, dict(error=str(error)))
            except Exception:
                import traceback
                traceback.print_exc()
                self.send(500, dict(error='Interner Fehler; lokale Konsole prüfen.'))

    return Handler


def create_server(service, port=8766):
    return ThreadingHTTPServer(('127.0.0.1', port), create_handler(service))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--workspace', type=Path, default=Path('.cache/appearance'))
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    service = AppearanceService(args.workspace)
    server = create_server(service, args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print('Manuelle Farb- und Maskentests:', url, flush=True)
    print('Ergebnisse:', service.workspace, flush=True)
    if not args.no_browser:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();service.close()
