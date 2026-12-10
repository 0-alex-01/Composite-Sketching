"""Small resumable image batches, then asynchronous GPU jobs with bounded responses."""
import base64
import json
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler

from .dataset import resolve_image
from .service import PROTOCOL


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs): return None


class RemoteRetrieval:
    def __init__(self, url, token, *, timeout=7200):
        if not isinstance(url, str): raise ValueError('Dienst-Adresse eingeben.')
        parsed = urlsplit(url.strip())
        if (parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1'))
                or not parsed.hostname or parsed.path not in ('', '/') or parsed.query or parsed.fragment or parsed.username):
            raise ValueError('HTTPS-Basisadresse ohne Pfad oder lokale HTTP-Adresse verwenden.')
        if not isinstance(token, str) or len(token) < 20 or not token.isascii() or any(ch.isspace() for ch in token):
            raise ValueError('Vollständigen Verbindungscode eingeben.')
        self.url, self.token, self.timeout = url.strip().rstrip('/'), token, timeout

    def request(self, path, payload=None):
        request = Request(self.url + path, data=None if payload is None else json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.token,
                     'ngrok-skip-browser-warning': '1'})
        try:
            with build_opener(NoRedirect).open(request, timeout=180) as response:
                data = response.read(16_000_001)
            if len(data) > 16_000_000: raise ValueError('Dienst-Antwort zu groß.')
            value = json.loads(data)
            if not isinstance(value, dict): raise ValueError('Ungültige Dienst-Antwort.')
            return value
        except HTTPError as error:
            try: message = json.loads(error.read(32000)).get('error')
            except Exception: message = None
            raise ValueError(message or f'Dienst meldet HTTP {error.code}.') from None

    def connect(self):
        if self.request('/health').get('service') != PROTOCOL:
            raise ValueError('Falscher Dienst. face_retrieval_experiments.ipynb starten.')
        return self

    def upload(self, dataset, progress=lambda message: None):
        manifest = {key: value for key, value in dataset.items() if key != 'root'}
        missing = self.request('/dataset', manifest)['missing']
        # Respect the encoded request bound even for a single 20 MB original.
        sizes = {item['id']: item['bytes'] for item in dataset['images']}
        offset = 0
        while offset < len(missing):
            batch, raw_bytes = [], 0
            while offset + len(batch) < len(missing) and len(batch) < 16:
                image_id = missing[offset + len(batch)]
                if batch and raw_bytes + sizes[image_id] > 28_000_000: break
                batch.append(image_id); raw_bytes += sizes[image_id]
            files = [dict(id=image_id, content=base64.b64encode(resolve_image(dataset, image_id).read_bytes()).decode())
                     for image_id in batch]
            self.request('/images', dict(fingerprint=dataset['fingerprint'], files=files))
            offset += len(batch)
            progress(f'Bilder nach Colab übertragen: {offset}/{len(missing)} fehlende Bilder')
        return dict(transferred=len(missing), reused=len(dataset['images']) - len(missing))

    def run(self, payload, progress=lambda message: None):
        ident = self.request('/jobs', payload)['id']
        if not isinstance(ident, str) or len(ident) != 32: raise ValueError('Ungültige Auftragskennung.')
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            state = self.request('/jobs/' + ident)
            if state.get('id') != ident: raise ValueError('Falscher GPU-Auftrag.')
            progress(state.get('message', 'GPU arbeitet …'))
            if state['status'] == 'done': return state['result']
            if state['status'] == 'error': raise ValueError(state['message'])
            time.sleep(1)
        raise ValueError('GPU-Zeitlimit erreicht. Kein automatischer Neuversuch.')
