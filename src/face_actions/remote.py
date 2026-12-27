"""Text-only connection, independently versioned from the existing warping dialog."""
import json
from urllib.error import HTTPError,URLError
from urllib.request import Request,build_opener
from src.appearance.remote_inpainting import RemoteInpainter,NoRedirect
from .contract import PROTOCOL,PROMPT_VERSION,validate,decode_semantic


class RemoteActions(RemoteInpainter):
    def request(self,path,content=None):
        body=json.dumps(content,ensure_ascii=False).encode() if content is not None else None
        request=Request(self.url+path,data=body,headers={'Content-Type':'application/json',
            'Authorization':'Bearer '+self.token,'ngrok-skip-browser-warning':'1'})
        try:
            with build_opener(NoRedirect).open(request,timeout=180 if body is not None else 12) as response:
                raw=response.read(65001)
            if len(raw)>65000:raise ValueError('Qwen-Antwort zu groß.')
            value=json.loads(raw)
            if not isinstance(value,dict):raise ValueError('Ungültige Qwen-Antwort.')
            return value
        except HTTPError as error:
            raise ValueError({401:'Qwen-Verbindungscode stimmt nicht.',429:'Qwen bearbeitet bereits einen Auftrag.',
                422:'Qwen lieferte keinen gültigen Auftrag; keine Bearbeitung.',
                503:'Qwen nicht bereit. Notebook prüfen.'}.get(error.code,f'Qwen-Dienst meldet HTTP {error.code}.')) from None
        except (URLError,TimeoutError,OSError,json.JSONDecodeError):
            raise ValueError('Qwen-Verbindung unterbrochen. Kein automatischer Neuversuch und keine Bearbeitung.') from None
    def connect(self):
        result=self.request('/health')
        if result.get('service')!=PROTOCOL or result.get('prompt_version')!=PROMPT_VERSION:
            raise ValueError('Bitte das neue face_actions_qwen.ipynb verwenden; alter Warping-Dienst ist getrennt.')
        self.metadata=result.get('model',{});return self
    def interpret(self,text):
        result=self.request('/interpret',dict(text=text));decision=result.get('decision');details=result.get('details',{})
        if decision is None:raise ValueError('Keine vollständige gültige Qwen-Antwort; Bild bleibt unverändert.')
        decision=validate(decision)
        if decode_semantic(details.get('raw'))!=decision:raise ValueError('Rohantwort und Auftrag widersprechen sich.')
        return decision,details
