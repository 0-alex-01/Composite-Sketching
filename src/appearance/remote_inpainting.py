"""Bounded authenticated transport; no browser secrets or long inference HTTP calls."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

from .gpu_service import MAX_TRANSFER, PROTOCOL
from .packages import MODEL_ID


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):return None


class RemoteInpainter:
    def __init__(self, url, token, *, poll_interval=1., timeout=1800):
        if not isinstance(url,str):raise ValueError('Dienst-Adresse angeben.')
        url = url.strip();parsed = urlsplit(url)
        local = parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1','localhost')
        if (parsed.scheme != 'https' and not local) or not parsed.hostname:
            raise ValueError('HTTPS-Adresse oder lokalen HTTP-Dienst eintragen.')
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('','/'):
            raise ValueError('Nur die Dienst-Basisadresse ohne Pfad oder Zugangsdaten eintragen.')
        if not isinstance(token,str) or len(token)<20 or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError('Vollständigen Verbindungscode aus dem GPU-Notebook eintragen.')
        self.url, self.token = url.rstrip('/'), token
        self.poll_interval, self.timeout, self.metadata = poll_interval, timeout, {}

    def request(self, path, content=None, *, binary=False):
        limit = MAX_TRANSFER if binary else 32_000
        request = Request(self.url+path,data=content,headers={
            'Authorization':'Bearer '+self.token,'ngrok-skip-browser-warning':'1',
            'Content-Type':'application/zip' if content is not None else 'application/json'})
        try:
            with build_opener(NoRedirect).open(request,timeout=60 if content is not None or binary else 12) as response:
                result = response.read(limit+1)
            if len(result)>limit:raise ValueError('GPU-Antwort überschreitet die erlaubte Größe.')
            if binary:return result
            result = json.loads(result)
            if not isinstance(result,dict):raise ValueError('Ungültige GPU-Antwort.')
            return result
        except HTTPError as error:
            messages={401:'GPU-Verbindungscode stimmt nicht.',429:'GPU bearbeitet bereits einen Auftrag.',
                400:'GPU-Dienst hat den Bildauftrag abgewiesen. Notebook aktualisieren und Bildgröße prüfen.',
                502:'GPU-Dienst nicht erreichbar. Notebook und Tunnel prüfen.',
                503:'GPU-Dienst ist nicht bereit.',404:'GPU-Auftrag oder Dienst nicht gefunden.'}
            raise ValueError(messages.get(error.code,f'GPU-Dienst meldet HTTP {error.code}.')) from None
        except (URLError,TimeoutError,OSError,json.JSONDecodeError) as error:
            raise ValueError('GPU-Verbindung unterbrochen oder ungültige Antwort. Laufzeit und Adresse prüfen. '
                             'Der Auftrag wird nicht automatisch erneut gestartet.') from None

    def connect(self):
        response = self.request('/health')
        if response.get('service')!=PROTOCOL or response.get('model_id')!=MODEL_ID:
            raise ValueError('Falscher oder veralteter GPU-Dienst. appearance_gpu_service.ipynb ausführen.')
        self.metadata = {key:response.get(key) for key in ('service','model_id','loaded','busy','preparation_version','supported_operations','diagnostics_version')}
        return self

    def run(self, source, progress):
        with ZipFile(source) as archive:operation=json.loads(archive.read('request.json'))['operation']
        if operation in ('add_glasses','remove_glasses') and operation not in (self.metadata.get('supported_operations') or []):
            raise ValueError('Der verbundene GPU-Dienst unterstützt den neuen Brillen-Ausschnitt noch nicht. '
                'Aktuelles appearance_gpu_service.ipynb hochladen und Quellpaket/Dienst neu ausführen. '
                'Die bereits geladene SDXL-Pipeline kann dabei wiederverwendet werden.')
        content = source.read_bytes()
        if not 0<len(content)<=MAX_TRANSFER:raise ValueError('Bildauftrag größer als 20 MB. Ausgangsbild verkleinern.')
        progress('Bild und Maske an GPU übertragen')
        submitted = self.request('/jobs',content)
        ident = submitted.get('id')
        if not isinstance(ident,str) or len(ident)!=32 or any(c not in '0123456789abcdef' for c in ident):
            raise ValueError('GPU lieferte keine gültige Auftragskennung.')
        deadline = time.monotonic()+self.timeout
        while time.monotonic()<deadline:
            state = self.request('/jobs/'+ident)
            if state.get('id')!=ident:raise ValueError('GPU-Status gehört zu einem anderen Auftrag.')
            if state.get('status')=='error':raise ValueError(str(state.get('error','GPU-Bearbeitung fehlgeschlagen.'))[:500])
            if state.get('status')=='done':
                progress('GPU-Ergebnis herunterladen und lokal prüfen')
                return self.request('/jobs/'+ident+'/result',binary=True)
            if state.get('status')!='running':raise ValueError('Unbekannter GPU-Auftragsstatus.')
            progress('GPU: '+str(state.get('phase','Verarbeitung'))[:300])
            time.sleep(self.poll_interval)
        raise ValueError(f'GPU-Zeitlimit nach {self.timeout:g} Sekunden erreicht. Notebook prüfen; kein automatischer Neustart des Auftrags.')
