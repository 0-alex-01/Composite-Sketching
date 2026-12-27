"""Authenticated text-only action interpreter; never accepts images or executes tools."""
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import secrets
import threading
from .contract import PROTOCOL,PROMPT_VERSION,validate,decode_semantic


def start_service(engine,port=8789,token=None):
    if engine.payload.get('prompt_version')!=PROMPT_VERSION:raise ValueError('Falscher Auftrags-Prompt.')
    token=token or secrets.token_urlsafe(32)
    if not isinstance(token,str) or len(token)<20:raise ValueError('Verbindungscode zu kurz.')
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def reply(self,status,data):
            body=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def auth(self):
            if not hmac.compare_digest(self.headers.get('Authorization','').encode(),('Bearer '+token).encode()):
                self.reply(401,dict(error='Unauthorized'));return False
            return True
        def do_GET(self):
            if not self.auth():return
            if self.path!='/health':return self.reply(404,dict(error='Not found'))
            self.reply(200,dict(service=PROTOCOL,prompt_version=PROMPT_VERSION,model=engine.metadata))
        def do_POST(self):
            if not self.auth():return
            if self.path!='/interpret':return self.reply(404,dict(error='Not found'))
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=20000:raise ValueError('Ungültige Textgröße.')
                payload=json.loads(self.rfile.read(length))
                if not isinstance(payload,dict) or set(payload)!={'text'}:raise ValueError('Nur Text erlaubt.')
                text=payload['text']
                if not isinstance(text,str) or not text.strip() or len(text)>4000:raise ValueError('1 bis 4000 Zeichen angeben.')
            except (ValueError,TypeError) as error:return self.reply(400,dict(error=str(error)))
            if not lock.acquire(False):return self.reply(429,dict(error='Inferenz läuft bereits.'))
            try:
                decision,details=engine.interpret(text)
                if decision is not None:
                    decision=validate(decision)
                    if decision!=decode_semantic(details.get('raw')):raise ValueError('Ungültige Rohantwort.')
                self.reply(200,dict(decision=decision,details=details))
            except (ValueError,TypeError) as error:self.reply(422,dict(error=str(error)))
            except Exception:
                import traceback
                traceback.print_exc();self.reply(503,dict(error='Qwen-Inferenz fehlgeschlagen. Notebook prüfen.'))
            finally:lock.release()
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True,name='face-action-http').start()
    return server,token
