"""Small authenticated text-only service around an already loaded interpreter."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
from src.llm_edit.dialogue import PROMPT_VERSION


def start_service(engine, port=8787, token=None):
    version=getattr(engine,'payload',{}).get('prompt_version') or engine.metadata.get('prompt_version')
    if version!=PROMPT_VERSION:
        raise ValueError('Veralteter LLM-Prompt. Bitte das aktuelle browser_llm_service.ipynb verwenden.')
    if getattr(engine,'dialogue_protocol',None)!='face-dialogue-v3.1':
        raise ValueError('Veraltete Inferenz-Laufzeit ohne Zielbereichsgrammatik. Bitte die Modellzelle des aktuellen Notebooks erneut ausführen.')
    token = token or secrets.token_urlsafe(32)
    if len(token)<20:
        raise ValueError('Verbindungscode ist zu kurz.')
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass

        def reply(self, status, value):
            body = json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authenticated(self):
            supplied = self.headers.get('Authorization','').encode('utf-8')
            if not hmac.compare_digest(supplied,('Bearer '+token).encode('utf-8')):
                self.reply(401,dict(error='Unauthorized'))
                return False
            return True

        def do_GET(self):
            if not self.authenticated():
                return
            if self.path != '/health':
                return self.reply(404,dict(error='Not found'))
            self.reply(200,dict(service='composite-llm-v1',prompt_version=version,protocol=engine.dialogue_protocol,model=engine.metadata))

        def do_POST(self):
            if not self.authenticated():
                return
            if self.path != '/interpret':
                return self.reply(404,dict(error='Not found'))
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0<length<=65000:
                    raise ValueError('Ungültige Anfragegröße.')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload,dict) or set(payload) != {'text'}:
                    raise ValueError('Nur text ist erlaubt; keine Bilder oder weiteren Felder.')
                text = payload['text']
                if not isinstance(text,str) or not text.strip() or len(text)>10000:
                    raise ValueError('Dialogkontext muss 1 bis 10000 Zeichen haben.')
            except (ValueError,TypeError) as error:
                return self.reply(400,dict(error=str(error)))
            if not lock.acquire(blocking=False):
                return self.reply(429,dict(error='Eine Inferenz läuft bereits.'))
            try:
                decision,details = engine.interpret(text)
                self.reply(200,dict(decision=decision,details=details))
            except Exception:
                import traceback
                traceback.print_exc()
                self.reply(503,dict(error='Inferenz fehlgeschlagen; Colab-Ausgabe prüfen.'))
            finally:
                lock.release()

    server = ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True,name='colab-llm-http').start()
    return server,token
