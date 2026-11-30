"""Pinned Cloudflare Quick Tunnel helper for the interactive Linux notebook."""
from collections import deque
import hashlib
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import threading
from urllib.request import urlopen

VERSION = '2026.11.2'
SHA256 = '56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf'
SIZE = 40_334_417
URL = f'https://github.com/cloudflare/cloudflared/releases/download/{VERSION}/cloudflared-linux-amd64'


def binary(folder):
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64','amd64'):
        raise ValueError('Dieser Tunnel-Helfer ist für Colab/Linux x86_64. Andere GPU-Hosts separat verbinden.')
    folder = Path(folder);folder.mkdir(parents=True,exist_ok=True)
    target = folder / ('cloudflared-'+VERSION)
    if target.is_file():
        if target.stat().st_size==SIZE and hashlib.sha256(target.read_bytes()).hexdigest()==SHA256:return target
        raise ValueError('Tunnel-Datei verändert. Datei entfernen und erneut herunterladen.')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as stream:
            temporary=Path(stream.name);checksum=hashlib.sha256();count=0
            with urlopen(URL,timeout=45) as response:
                while chunk:=response.read(1024*1024):
                    count+=len(chunk)
                    if count>SIZE:raise ValueError('Unerwartete Tunnel-Dateigröße.')
                    checksum.update(chunk);stream.write(chunk)
        if count!=SIZE or checksum.hexdigest()!=SHA256:raise ValueError('Tunnel-Download unvollständig oder Prüfsumme falsch.')
        temporary.chmod(0o700);temporary.replace(target)
        return target
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


class Tunnel:
    def __init__(self, process):
        self.process,self.logs,self.url=process,deque(maxlen=40),None
        self.rate_limited=False
        self.ready=threading.Event()
        threading.Thread(target=self.read,daemon=True,name='sdxl-tunnel-log').start()

    def read(self):
        try:
            for line in self.process.stdout:
                self.logs.append(line.rstrip())
                if re.search(r'(?:status[=: ]+|HTTP\s+)429\b',line,re.IGNORECASE):
                    self.rate_limited=True;self.ready.set()
                match=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',line)
                if match:self.url=match.group(0);self.ready.set()
        finally:
            # An exited process cannot produce an address later. Report it now,
            # rather than waiting the full startup timeout and suggesting retries.
            self.ready.set()

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=10)


def start_tunnel(port,folder):
    process=subprocess.Popen([str(binary(folder)),'tunnel','--no-autoupdate',
        '--url',f'http://127.0.0.1:{int(port)}'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    tunnel=Tunnel(process)
    signaled=tunnel.ready.wait(timeout=35)
    if tunnel.rate_limited:
        tunnel.stop()
        raise RuntimeError('Cloudflare begrenzt die Tunnel-Erstellung (HTTP 429). '
            'Nicht fortlaufend neu starten. Später erneut versuchen oder TUNNEL_PROVIDER="ngrok" '
            'mit eigenem ngrok-Konto wählen. SDXL und GPU-Dienst bleiben geladen.')
    if not signaled or not tunnel.url or tunnel.process.poll() is not None:
        tunnel.stop()
        raise RuntimeError('Cloudflare konnte keinen Tunnel starten. SDXL bleibt geladen. '
            'Tunnel-Ausgabe prüfen oder den optionalen ngrok-Anbieter wählen.\n'+'\n'.join(tunnel.logs))
    return tunnel


class NgrokTunnel:
    def __init__(self,module,config,url):
        self.module,self.config,self.url=module,config,url

    def stop(self):
        try:self.module.disconnect(self.url,pyngrok_config=self.config)
        finally:self.module.kill(pyngrok_config=self.config)


def start_ngrok(port,folder,auth_token):
    """Optional account-backed alternative; never modify global ngrok settings."""
    if not isinstance(auth_token,str) or not auth_token.strip():
        raise ValueError('Persönlichen ngrok-Authtoken maskiert eingeben; nicht im Chat posten.')
    try:
        from pyngrok import conf, ngrok
    except ImportError:
        raise ValueError('Optionales Paket fehlt: pip install pyngrok==9.1.5') from None
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    config=conf.PyngrokConfig(ngrok_path=str(folder/'ngrok'),config_path=str(folder/'ngrok.yml'),
        auth_token=auth_token.strip(),config_version='2',startup_timeout=30)
    try:
        tunnel=ngrok.connect(addr=f'http://127.0.0.1:{int(port)}',proto='http',
            pyngrok_config=config,bind_tls=True,inspect=False)
        if not tunnel.public_url.startswith('https://'):
            ngrok.disconnect(tunnel.public_url,pyngrok_config=config)
            raise ValueError('Keine HTTPS-Adresse erhalten.')
    except Exception:
        # Do not include an agent exception that might echo account credentials.
        ngrok.kill(pyngrok_config=config)
        raise RuntimeError('ngrok konnte nicht starten. Konto/Authtoken und ngrok-Limits prüfen. '
                           'SDXL und GPU-Dienst bleiben geladen.') from None
    return NgrokTunnel(ngrok,config,tunnel.public_url)
