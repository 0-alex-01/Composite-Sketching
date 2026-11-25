"""Text-only authenticated connection to the user's Colab model service."""
import json
from src.llm_edit.dialogue import PROMPT_VERSION
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None  # Never forward the connection secret to another host.


class RemoteInterpreter:
    def __init__(self, url, token, *, allow_local=False):
        parsed = urlsplit(url.strip())
        local = parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1', 'localhost')
        if (parsed.scheme != 'https' and not (allow_local and local)) or not parsed.hostname:
            raise ValueError('Bitte die HTTPS-Adresse des Colab-Dienstes eintragen.')
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
            raise ValueError('Nur die Basisadresse ohne Pfad oder Zugangsdaten verwenden.')
        if not isinstance(token, str) or len(token) < 20:
            raise ValueError('Bitte den vollständigen Verbindungscode aus Colab eintragen.')
        self.url, self.token = url.rstrip('/'), token
        self.metadata = {}

    def _request(self, path, payload=None):
        request = Request(self.url+path, data=None if payload is None else json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+self.token, 'Content-Type':'application/json'})
        try:
            with build_opener(NoRedirect).open(request, timeout=180 if payload else 15) as response:
                content = response.read(2_000_001)
            if len(content) > 2_000_000:
                raise ValueError('Colab-Antwort überschreitet die erlaubte Größe.')
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError('Colab hat kein JSON-Objekt geliefert.')
            return result
        except HTTPError as error:
            messages = {401:'Verbindungscode stimmt nicht.', 429:'Colab bearbeitet bereits eine Anfrage.',
                        502:'Colab-Verbindung ist nicht erreichbar.', 503:'Colab-Dienst ist nicht bereit.'}
            raise ValueError(messages.get(error.code, f'Colab-Dienst meldet HTTP {error.code}.')) from None
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            raise ValueError('Keine gültige Antwort von Colab. Laufzeit und Verbindung prüfen.') from error

    def connect(self):
        response = self._request('/health')
        if response.get('service') != 'composite-llm-v1' or not isinstance(response.get('model'), dict):
            raise ValueError('Die Adresse gehört nicht zum erwarteten LLM-Dienst.')
        if response.get('prompt_version')!=PROMPT_VERSION or response.get('protocol')!='face-dialogue-v1':
            raise ValueError('Colab verwendet einen veralteten Prompt ohne Dialog/Bildseitenvertrag. Bitte das aktuelle browser_llm_service.ipynb ausführen und neu verbinden.')
        self.metadata = response['model']
        return self

    def interpret(self, text):
        result = self._request('/interpret', {'text':text})
        return result.get('decision'), result.get('details', {})


class DisconnectedInterpreter:
    metadata = {}

    def interpret(self, _text):
        raise ValueError('Bitte zuerst unter „Colab verbinden“ den LLM-Dienst verbinden.')
