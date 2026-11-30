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
        self.ready=threading.Event()
        threading.Thread(target=self.read,daemon=True,name='sdxl-tunnel-log').start()

    def read(self):
        for line in self.process.stdout:
            self.logs.append(line.rstrip())
            match=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',line)
            if match:self.url=match.group(0);self.ready.set()

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=10)


def start_tunnel(port,folder):
    process=subprocess.Popen([str(binary(folder)),'tunnel','--no-autoupdate',
        '--url',f'http://127.0.0.1:{int(port)}'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    tunnel=Tunnel(process)
    if not tunnel.ready.wait(timeout=35):
        tunnel.stop()
        raise RuntimeError('Keine Tunnel-Adresse erhalten. Tunnel-Zelle erneut ausführen.\n'+'\n'.join(tunnel.logs))
    return tunnel
