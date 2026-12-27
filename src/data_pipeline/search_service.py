"""Authenticated text-only search service over an existing Colab image index."""
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import secrets
import threading
from .embeddings import SearchIndex

PROTOCOL='ffhq-search-v1'


def create_server(index,token,port=0):
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def send(self,status,value):
            data=json.dumps(value,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
        def allowed(self):
            return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token)
        def do_GET(self):
            if not self.allowed():return self.send(401,dict(error='Verbindungscode fehlt oder ist falsch.'))
            if self.path!='/health':return self.send(404,dict(error='Nicht gefunden.'))
            self.send(200,dict(service=PROTOCOL,model=index.index['model']['model_id']))
        def do_POST(self):
            if not self.allowed():return self.send(401,dict(error='Verbindungscode fehlt oder ist falsch.'))
            if self.path!='/search':return self.send(404,dict(error='Nicht gefunden.'))
            if not lock.acquire(blocking=False):return self.send(409,dict(error='Suchmodell bearbeitet gerade eine Anfrage.'))
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<32000:raise ValueError('Suchanfrage leer oder zu groß.')
                payload=json.loads(self.rfile.read(size))
                result=index.search(payload.get('text'),top_k=5,offset=payload.get('offset',0))
                self.send(200,result)
            except Exception as error:self.send(400,dict(error=str(error)))
            finally:lock.release()
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def start_service(directory,encoder=None,port=0):
    index=SearchIndex(directory,encoder=encoder);token=secrets.token_urlsafe(32)
    server=create_server(index,token,port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    return server,token
