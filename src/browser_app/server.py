"""Loopback HTTP server: static UI, asynchronous jobs, artifacts and diagnostics."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser

from PIL import Image

from src.edit_demo.diagnostics import diagnostic_archive
from src.llm_edit.assistance import capabilities_text
from .remote import RemoteInterpreter
from .workbench import Workbench

STATIC = Path(__file__).with_name('static')
MAX_BODY = 29_000_000


def create_server(workbench, port=8765):
    from src.experimental_lab.web import handler_for
    LabHandler=handler_for(workbench)
    class Handler(LabHandler):
        def log_message(self, fmt, *args):
            # Query strings/connection payloads and prompts never enter access logs.
            pass

        def send(self, code, body, content_type='application/json; charset=utf-8', filename=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            if filename:
                self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def check_host(self):
            allowed = {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            if self.headers.get('Host') not in allowed:
                raise ValueError('Nur lokaler Zugriff über localhost ist erlaubt.')
            origin = self.headers.get('Origin')
            if origin and origin not in {'http://'+host for host in allowed}:
                raise ValueError('Anfragen aus anderen Webseiten sind nicht erlaubt.')

        def file(self, path, *, download=False):
            path = Path(path)
            self.send(200,path.read_bytes(),mimetypes.guess_type(path.name)[0] or 'application/octet-stream',
                      path.name if download else None)

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/lab' or path.startswith('/lab/'):
                return super().do_GET()
            try:
                self.check_host()
                path = urlsplit(self.path).path
                parts = path.strip('/').split('/')
                if path in ('/','/text','/manual'):
                    return self.file(STATIC/'index.html')
                if path in ('/app.js','/style.css'):
                    return self.file(STATIC/path[1:])
                if path == '/api/status':
                    from src.landmarks.model import MODEL_PATH
                    return self.send(200,dict(connected=bool(workbench.engine.metadata),
                        model=workbench.engine.metadata, landmark_model_present=MODEL_PATH.is_file()))
                if path == '/api/help':
                    return self.send(200,dict(status='help',message=capabilities_text()))
                if len(parts)==3 and parts[:2]==['api','jobs']:
                    return self.send(200,workbench.state(parts[2]))
                if len(parts)==4 and parts[:2]==['api','images']:
                    entry = workbench.get(parts[2])
                    if parts[3]=='original.png':
                        return self.file(entry['session'].image_path)
                    if parts[3]=='manual.png':
                        return self.file(entry['manual'].image_path)
                    if parts[3]=='conversation':
                        return self.send(200,entry['session'].dialogue_status())
                    if parts[3]=='catalog':
                        return self.send(200,workbench.catalog(parts[2]))
                    if parts[3]=='diagnostics.zip':
                        return self.file(diagnostic_archive(entry['session']),download=True)
                    if parts[3]=='manual-diagnostics.zip':
                        return self.file(diagnostic_archive(entry['manual']),download=True)
                if len(parts)==4 and parts[:2]==['api','results']:
                    if parts[3]=='bundle.zip':
                        return self.file(workbench.archive(parts[2]),download=True)
                    return self.file(workbench.artifact(parts[2],parts[3]),download=parts[3].endswith('.json'))
                self.send(404,dict(error='Nicht gefunden.'))
            except (ValueError,KeyError,FileNotFoundError) as error:
                self.send(404,dict(error=str(error)))

        def do_POST(self):
            if urlsplit(self.path).path.startswith('/lab/'):
                return super().do_POST()
            try:
                self.check_host()
                if self.headers.get('X-Workbench') != '1':
                    raise ValueError('Anfrage muss aus der Testoberfläche stammen.')
                size = int(self.headers.get('Content-Length','0'))
                if not 0<size<=MAX_BODY:
                    raise ValueError('Anfrage zu groß oder leer (Bildlimit: 20 MB).')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload,dict):
                    raise ValueError('JSON-Objekt erwartet.')
                path = urlsplit(self.path).path
                if path == '/api/connect':
                    engine = RemoteInterpreter(payload.get('url',''),payload.get('token','')).connect()
                    with workbench.lock:
                        workbench.engine = engine
                    return self.send(200,dict(connected=True,model=engine.metadata))
                if path == '/api/disconnect':
                    from .remote import DisconnectedInterpreter
                    workbench.engine = DisconnectedInterpreter()
                    return self.send(200,dict(connected=False))
                if path == '/api/images':
                    content = base64.b64decode(payload.get('content',''),validate=True)
                    if len(content)>20_000_000:
                        raise ValueError('Das Bild darf höchstens 20 MB groß sein.')
                    with Image.open(BytesIO(content)) as image:
                        if image.width*image.height>20_000_000:
                            raise ValueError('Das Bild darf höchstens 20 Millionen Pixel haben.')
                        image.verify()
                    return self.send(200,workbench.upload(content,str(payload.get('filename','image'))))
                if path == '/api/jobs':
                    return self.send(202,workbench.submit(payload.get('image_id'),payload.get('kind'),payload))
                if path == '/api/annotations':
                    return self.send(200,workbench.import_recipe(payload.get('image_id'),payload.get('recipe')))
                self.send(404,dict(error='Nicht gefunden.'))
            except (ValueError,TypeError,KeyError,OSError) as error:
                self.send(400,dict(error=str(error)))
            except Exception:
                self.send(500,dict(error='Interner Fehler. Details in der lokalen Konsole prüfen.'))
                import traceback
                traceback.print_exc()

    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--workspace',type=Path,default=Path('.cache/browser_app'))
    parser.add_argument('--no-browser',action='store_true')
    args = parser.parse_args()
    workbench = Workbench(args.workspace)
    server = create_server(workbench,args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print('Gesichter-Testoberfläche:',url,flush=True)
    print('Ergebnisse:',workbench.workspace,flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer wird beendet. Laufende Bearbeitungen werden abgeschlossen.')
    finally:
        server.server_close()
        workbench.close()


if __name__=='__main__':
    main()
