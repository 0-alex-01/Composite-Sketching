"""Build a standalone notebook for direct browser-to-GPU inpainting tests."""
import json
from pathlib import Path
from .prepare_colab import build_notebook as manual_notebook


def build_notebook():
    base=manual_notebook();cells=[]
    def add(kind,source):
        cell=dict(cell_type=kind,metadata={},id=f'sdxl-service-{len(cells):02}',source=source.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','# SDXL direkt mit dem lokalen Gesichtslabor verbinden\n\n'
        'Einmal einrichten, danach Aufgaben, Masken und Bildbeschreibungen im Browser testen. '
        '**Kein manueller ZIP-Transfer und kein LLM.**\n\n'
        '1. Eine GPU-Laufzeit wählen, getrennt vom Qwen-Notebook.\n'
        '2. Installation und Quellpaket ausführen, SDXL einmal laden.\n'
        '3. Dienst und Tunnel starten; Adresse und Verbindungscode lokal eintragen.\n'
        '4. Im Browser Maske prüfen und **Bearbeitung starten** drücken.\n\n'
        '**Vorbereitung Version 4:** Modelleingabe, Modellmaske und Rohbild werden '
        'zur Diagnose mitübertragen. Beim Aktualisieren auch die Modellzelle erneut '
        'ausführen; sie übernimmt eine bereits geladene SDXL-Pipeline.\n\n'
        'Beim Start einer Bearbeitung werden das Arbeitsbild, die Maske und die '
        'Bildbeschreibung über HTTPS und den gewählten Tunnel-Anbieter an diese Laufzeit übertragen. Die Adresse allein '
        'genügt nicht: Alle Dienstendpunkte benötigen den zufälligen Verbindungscode. '
        'Code nicht weitergeben. Es handelt sich nicht um einen kostenpflichtigen API-Schlüssel.\n\n'
        '**Laufzeit beachten:** Kostenloses Colab schränkt primäre Nutzung über externe '
        'Weboberflächen ein. Dies ist eine interaktive Testeinrichtung für eine dafür geeignete '
        'Laufzeit, kein dauerhaft gehosteter Dienst. [Colab-FAQ](https://research.google.com/colaboratory/faq.html) · '
        '[Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)\n')
    add('code',''.join(base['cells'][1]['source']))
    add('code',"old_worker = globals().get('gpu_worker')\n"
        "if old_worker is not None and old_worker.active is not None:\n    raise RuntimeError('Laufenden GPU-Auftrag zuerst abwarten.')\n"
        "old_tunnel = globals().get('gpu_tunnel')\n"
        "if old_tunnel is not None:\n    old_tunnel.stop()\n"
        "old_server = globals().get('gpu_server')\n"
        "if old_server is not None:\n    old_server.shutdown()\n    old_server.server_close()\n"
        "if old_worker is not None:\n    old_worker.close()\n")
    add('code',''.join(base['cells'][2]['source']).replace('Manueller Code bereit:','GPU-Dienstcode bereit:'))
    add('markdown','## SDXL einmal laden\n\nErster Download und Ladezeit können mehrere Minuten dauern. '
        'Eine bereits in dieser Appearance-Laufzeit geladene SDXL-Pipeline wird wiederverwendet. '
        'Das erneute Ausführen der Quellpaket-/Dienstzellen lädt ihre Gewichte nicht doppelt.')
    add('code',"previous = globals().get('gpu_inpainter') or globals().get('inpainter')\n"
        "gpu_inpainter = SdxlInpainter(pipeline=getattr(previous, 'pipeline', None))\n"
        "gpu_inpainter.load()\nprint('SDXL bereit. Jetzt den Dienst starten.')\n")
    add('code',"from src.appearance.gpu_service import start_service\n"
        "gpu_server, gpu_worker, gpu_code = start_service(gpu_inpainter, Path('/content/appearance_gpu_jobs'))\n"
        "print('GPU-Dienst läuft lokal auf Port', gpu_server.server_port)\n")
    add('markdown','## Verbindung zum Browser\n\nNur diese Tunnel-Zelle erneut ausführen, '
        'falls die Adresse nicht erreichbar ist. SDXL bleibt geladen. '
        'Der Tunnel-Helfer lädt eine feste Cloudflare-Version mit SHA-256-Prüfung. '
        'Bei Cloudflare **HTTP 429** keine schnellen Wiederholungen: später erneut versuchen '
        'oder unten `TUNNEL_PROVIDER = "ngrok"` setzen. ngrok erfordert ein eigenes Konto '
        'und einen persönlichen [Authtoken](https://dashboard.ngrok.com/get-started/your-authtoken), '
        'der maskiert abgefragt wird. Dieser ist nicht der Verbindungscode des GPU-Dienstes. '
        'Das ngrok-Free-Angebot hat eigene Nutzungsgrenzen; kein kostenpflichtiger Tarif wird automatisch gebucht. '
        '[ngrok-Limits](https://ngrok.com/docs/pricing-limits/free-plan-limits)\n\n'
        'Nach einem Anbieter-/Adresswechsel lokal neu verbinden. Keinen Laufzeitneustart vornehmen; '
        'Modell und Dienst müssen dafür nicht neu geladen werden.')
    add('code',"from src.appearance.gpu_tunnel import start_tunnel, start_ngrok\n"
        "TUNNEL_PROVIDER = 'cloudflare'  # Bei HTTP 429 optional auf 'ngrok' setzen.\n"
        "if TUNNEL_PROVIDER not in ('cloudflare', 'ngrok'):\n    raise ValueError('cloudflare oder ngrok auswählen.')\n"
        "old_tunnel = globals().get('gpu_tunnel')\n"
        "if old_tunnel is not None:\n    old_tunnel.stop()\n"
        "if TUNNEL_PROVIDER == 'cloudflare':\n"
        "    gpu_tunnel = start_tunnel(gpu_server.server_port, Path('/content/appearance_tunnel'))\n"
        "else:\n"
        "    import getpass, subprocess, sys\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'pyngrok==9.1.5'], check=True)\n"
        "    ngrok_secret = getpass.getpass('Persönlichen ngrok-Authtoken eingeben (nicht den GPU-Code): ')\n"
        "    try:\n        gpu_tunnel = start_ngrok(gpu_server.server_port, Path('/content/appearance_ngrok'), ngrok_secret)\n"
        "    finally:\n        del ngrok_secret\n"
        "print('Dienst-Adresse:', gpu_tunnel.url)\nprint('Verbindungscode:', gpu_code)\n"
        "print('Im lokalen Gesichtslabor unter GPU-Dienst verbinden eintragen. Danach Bearbeitung starten.')\n")
    add('markdown','## Prüfen und testen\n\nDie folgende Zelle prüft nur den lokalen Dienst. '
        'Danach für weitere Bilder ausschließlich den Browser verwenden. '
        'Alle Aufträge bleiben in `/content/appearance_gpu_jobs`; die lokale Anwendung '
        'speichert Ergebnisse zusätzlich auf deinem Rechner. Zum Beenden in einer neuen Zelle:\n\n'
        '```python\ngpu_tunnel.stop()\ngpu_server.shutdown()\ngpu_server.server_close()\ngpu_worker.close()\n```\n\n'
        'Bei Speichermangel Qwen/andere GPU-Modelle nicht parallel laden und 512/768 Pixel wählen. '
        'Abbruch/Neustart kann einen laufenden Auftrag verlieren. Die Anwendung startet dann '
        'keine unbeabsichtigte doppelte Generierung.')
    add('code',"import json, urllib.request\n"
        "check = urllib.request.Request(f'http://127.0.0.1:{gpu_server.server_port}/health',\n"
        "    headers={'Authorization': 'Bearer ' + gpu_code})\n"
        "with urllib.request.urlopen(check, timeout=10) as response:\n    print(json.load(response))\n")
    return dict(base,cells=cells,metadata=dict(base['metadata'],colab=dict(name='appearance_gpu_service.ipynb')))


def main():
    target=Path(__file__).resolve().parents[2]/'notebooks/appearance/appearance_gpu_service.ipynb'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print(target)


if __name__=='__main__':main()
