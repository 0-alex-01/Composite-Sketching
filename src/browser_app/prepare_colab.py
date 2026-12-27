"""Generate a self-contained, text-only Qwen service notebook for the browser UI."""
import json
from pathlib import Path
from src.edit_demo.prepare_colab import build_notebook as demo_notebook

ROOT = Path(__file__).resolve().parents[2]


def build_notebook():
    notebook = demo_notebook(extra_files=[Path(__file__).with_name(name) for name in ('__init__.py','colab_service.py')])
    cut = next(i for i,c in enumerate(notebook['cells']) if '## Bild hochladen und bearbeiten' in ''.join(c['source']))
    notebook['cells'] = notebook['cells'][:cut]
    notebook['cells'][0]['source'] = ['# Qwen3-14B für die lokale Browser-Testoberfläche\n\n',
        '1. GPU aktivieren (T4 oder größer) und **Alle ausführen**. Das Modell lädt einmal.\n',
        '2. Am Ende werden eine Dienst-Adresse und ein zufälliger Verbindungscode ausgegeben.\n',
        '3. Lokal `.venv/Scripts/python.exe -m src.browser_app` starten und die beiden Werte unter **Colab verbinden** eintragen.\n\n',
        'Bilddateien bleiben auf deinem Rechner. Der Dienst akzeptiert ausschließlich Text. '
        'Die Verbindung verwendet einen temporären öffentlichen Cloudflare-Tunnel mit '
        'eigenem Verbindungscode. Colab und der Tunnel müssen während der Tests aktiv bleiben. '
        'Es wird keine kostenpflichtige LLM-API verwendet; Colab-Nutzungsgrenzen gelten weiterhin.\n']

    def add(kind,source):
        cell=dict(cell_type=kind,metadata={},id=f'browser-service-{len(notebook["cells"])}',source=source.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        notebook['cells'].append(cell)

    add('markdown','## Kurze Prüfung mit dem echten geladenen Modell\n\n'
        '13 Textanfragen prüfen auch die tatsächlich gemeldeten Formulierungen: Unterlippe dicker, '
        'rechtes Auge höher, Nasenflügel, Brauenwinkel und echte Rückfrageantworten. '
        'Kein Modell wird neu geladen, kein Bild verändert. '
        'Die Prüfung kann auf einer T4 ein bis zwei Minuten benötigen. '
        'Die Rohantworten und Sollwerte bleiben unter `dialogue_check` im Arbeitsspeicher. '
        'FEHLER bezeichnet eine tatsächliche Abweichung und keine bestandene Modellprüfung.')
    add('code','from src.llm_edit.dialogue_check import check_dialogue_engine\n'
        'dialogue_check = check_dialogue_engine(engine)\n'
        "if dialogue_check['passed'] != dialogue_check['total']:\n"
        "    print('Nicht alle Sprachtests bestanden. Bitte diese Abweichungen vor dem manuellen Bildtest prüfen.')\n")

    add('markdown','## Hilfe von Bearbeitungswünschen unterscheiden\n\n'
        'Drei zusätzliche echte Modellanfragen prüfen allgemeine Hilfe, Hilfe zur Nase und '
        'eine konkrete Bitte um eine Änderung. Die bisherigen 13 Fälle bleiben unverändert. '
        'Keine Bilder werden bearbeitet. Details bleiben unter `assistance_check` im Arbeitsspeicher.')
    add('code','from src.llm_edit.dialogue_check import check_assistance_engine\n'
        'assistance_check = check_assistance_engine(engine)\n'
        "if assistance_check['passed'] != assistance_check['total']:\n"
        "    print('Nicht alle Hilfefragen korrekt erkannt. Bitte FEHLER-Zeilen prüfen.')\n")

    add('markdown','## Textdienst starten\n\n'
        'Der bestehende Interpreter wird wiederverwendet. Es wird kein zweites Modell geladen. '
        'Parallele Inferenz wird abgelehnt. Jede Anfrage benötigt den Verbindungscode. '
        'Bilder und Bildpfade sind keine gültigen Eingaben. Den Code nicht öffentlich teilen.')
    add('code',"from src.browser_app.colab_service import start_service\n"
        "old_service = globals().get('llm_service')\n"
        "if old_service is not None:\n    old_service.shutdown()\n    old_service.server_close()\n"
        "llm_service, connection_code = start_service(engine)\n"
        "print('Textdienst läuft lokal auf Port', llm_service.server_port)\n")
    add('markdown','## Temporäre Verbindung zum Rechner öffnen\n\n'
        'Diese Zelle lädt `cloudflared` aus dem offiziellen Cloudflare-Repository und '
        'öffnet einen Quick Tunnel zum Textdienst. Keine Anmeldung erforderlich. '
        'Nach Ablauf der Colab-Sitzung diese Einrichtung erneut starten und die neue '
        'Adresse verbinden. [Cloudflare-Dokumentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)')
    add('code',"import os, re, subprocess, threading, urllib.request\n"
        "from pathlib import Path\n"
        "old_tunnel = globals().get('tunnel_process')\n"
        "if old_tunnel is not None and old_tunnel.poll() is None:\n    old_tunnel.terminate()\n    old_tunnel.wait(timeout=10)\n"
        "cloudflared = Path('/content/cloudflared')\n"
        "if not cloudflared.is_file():\n"
        "    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', cloudflared)\n"
        "    cloudflared.chmod(0o700)\n"
        "print(subprocess.check_output([str(cloudflared), '--version'], text=True).strip())\n"
        "tunnel_process = subprocess.Popen([str(cloudflared), 'tunnel', '--no-autoupdate', '--url',\n"
        "    f'http://127.0.0.1:{llm_service.server_port}'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "tunnel_ready = threading.Event()\ntunnel_address = {}\ntunnel_log = []\n"
        "def read_tunnel_logs(process, ready, address, logs):\n"
        "    for line in process.stdout:\n"
        "        logs.append(line.rstrip())\n"
        "        match = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', line)\n"
        "        if match:\n            address['url'] = match.group(0)\n            ready.set()\n"
        "threading.Thread(target=read_tunnel_logs, args=(tunnel_process,tunnel_ready,tunnel_address,tunnel_log), daemon=True).start()\n"
        "if not tunnel_ready.wait(timeout=35):\n"
        "    print('\\n'.join(tunnel_log[-12:]))\n"
        "    raise RuntimeError('Noch keine Tunnel-Adresse. Tunnel-Zelle erneut ausführen; Modell bleibt geladen.')\n"
        "print('Dienst-Adresse:', tunnel_address['url'])\n"
        "print('Verbindungscode:', connection_code)\n"
        "print('Beide Werte in der lokalen Browserseite unter Colab verbinden eintragen.')\n")
    add('markdown','## Verbindung prüfen / beenden\n\n'
        'Optional: Die nächste Zelle prüft den Dienst lokal, ohne neue Inferenz. '
        'Zum Beenden in einer neuen Zelle `tunnel_process.terminate(); llm_service.shutdown()` ausführen. '
        'Das Notebook hat keinen Bild-Upload und führt keine automatische Gesichtsbearbeitung aus.')
    add('code',"import json, urllib.request\n"
        "request = urllib.request.Request(f'http://127.0.0.1:{llm_service.server_port}/health',\n"
        "    headers={'Authorization':'Bearer '+connection_code})\n"
        "with urllib.request.urlopen(request, timeout=10) as response:\n"
        "    print(json.loads(response.read())['service'], 'bereit')\n")
    notebook['metadata']['colab']['name']='browser_llm_service.ipynb'
    return notebook


def main():
    output=ROOT/'notebooks'/'browser_app'/'browser_llm_service.ipynb'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(output)


if __name__=='__main__':main()
