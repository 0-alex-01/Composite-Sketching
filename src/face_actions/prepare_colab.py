"""Self-contained genuine-Qwen check and optional text-only browser service."""
import base64
import hashlib
from io import BytesIO
import inspect
import json
import textwrap
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from src.llm_edit.colab_runtime import PACKAGES,digest,MODEL_ID,MODEL_REVISION
from . import contract,prompt

ROOT=Path(__file__).resolve().parents[2]


def build_payload():
    frozen='FROZEN_WARP_KEYS='+repr(contract.warp_keys())+'\n'+Path(contract.__file__).read_text(encoding='utf8')
    frozen+='\n'+'\n'.join(inspect.getsource(function) for function in (
        prompt.messages_for_request,prompt.validate_for_request,prompt.schema_for_request))
    value=dict(prompt_version=contract.PROMPT_VERSION,grammar_policy=contract.GRAMMAR_POLICY,system_prompt=prompt.system_prompt(),
        schema=contract.schema(),contract_source=frozen,
        context_tokens=8192,max_output_tokens=384,
        cases_source=Path(__file__).with_name('cases.json').read_text(encoding='utf8'))
    value['integrity']={key:digest(item if isinstance(item,str) else json.dumps(item,sort_keys=True))
        for key,item in value.items()}
    return value


def bundle():
    files={'src/__init__.py':b'','src/llm_edit/__init__.py':b'','src/appearance/__init__.py':b''}
    for name in ('__init__.py','contract.py','runtime.py','http_service.py','check.py','cases.json','plans.py'):
        files['src/face_actions/'+name]=Path(__file__).with_name(name).read_bytes()
    for name in ('src/llm_edit/colab_runtime.py','src/appearance/gpu_tunnel.py'):
        files[name]=(ROOT/name).read_bytes()
    files['src/face_actions/warp_keys.json']=json.dumps(contract.warp_keys()).encode()
    files['payload.json']=json.dumps(build_payload(),ensure_ascii=False).encode()
    files['manifest.json']=json.dumps({name:hashlib.sha256(data).hexdigest() for name,data in files.items()},sort_keys=True).encode()
    stream=BytesIO()
    with ZipFile(stream,'w',ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            entry=ZipInfo(name,date_time=(1980,1,1,0,0,0));entry.compress_type=ZIP_DEFLATED
            archive.writestr(entry,data)
    return stream.getvalue()


def build_notebook():
    cells=[]
    def add(kind,source):
        value=dict(cell_type=kind,metadata={},id=f'face-actions-{len(cells):02}',source=source.splitlines(keepends=True))
        if kind=='code':value.update(outputs=[],execution_count=None)
        cells.append(value)
    add('markdown','# Qwen: Warping, Farbe und Bart getrennt prüfen\n\n'
        f'**Aktueller Vertrag {contract.PROMPT_VERSION}, noch ohne neuen GPU-Testbericht.** '
        'Der eingereichte Lauf der vorherigen Fassung erreichte 13/20. '
        '20 unveränderte Textfälle, Ziel mindestens 18 exakt korrekt. '
        'Rückfragen und Nichtänderungen bearbeiten kein Bild. Keine Wortlisten korrigieren Modellantworten.\n\n'
        f'Modell `{MODEL_ID}`, Revision `{MODEL_REVISION}`, NF4 4-Bit, Thinking aus. '
        'GPU mit 16 GiB als Testziel; tatsächlichen Bedarf messen die Zellen. Kein Training und kein kostenpflichtiger LLM-API-Key. '
        '**Separate Qwen-Laufzeit: SDXL hier nicht parallel laden.**\n\n'
        'Eine vorhandene passende Qwen-Pipeline kann in derselben Laufzeit wiederverwendet werden. '
        'Installation, Quellpaket und Modellzelle ausführen; anschließend die 20 Fälle prüfen. '
        'Bericht herunterladen und lokal mit `python -m src.face_actions.check --review BERICHT.json` prüfen. '
        'Für den reinen Sprachtest ist kein Tunnel nötig.\n\n'
        'Browserdienst und Tunnel sind optional. Nur in einer dafür geeigneten GPU-Laufzeit verwenden; '
        '[Colab-Betriebsgrenzen](https://research.google.com/colaboratory/faq.html). '
        'Der bestehende Warping-Dialog bleibt ein getrenntes Notebook.')
    add('code',"import subprocess,sys\n"
        f"subprocess.run([sys.executable,'-m','pip','install','--quiet',*{PACKAGES!r}],check=True)\n")
    data=bundle();encoded=base64.b64encode(data).decode()
    add('code',"import base64,hashlib,io,json,sys,zipfile\nfrom pathlib import Path\n"
        "if getattr(globals().get('gpu_inpainter'),'pipeline',None) is not None:\n"
        "    raise RuntimeError('SDXL ist geladen. Eine getrennte Qwen-Laufzeit verwenden.')\n"
        f"bundle=base64.b64decode({encoded!r})\nBUNDLE_SHA256={hashlib.sha256(data).hexdigest()!r}\n"
        "assert hashlib.sha256(bundle).hexdigest()==BUNDLE_SHA256\n"
        "action_root=Path('/content/face_actions')/BUNDLE_SHA256[:12]\naction_root.mkdir(parents=True,exist_ok=True)\n"
        "with zipfile.ZipFile(io.BytesIO(bundle)) as archive:\n    archive.extractall(action_root)\n"
        "manifest=json.loads((action_root/'manifest.json').read_text())\n"
        "for name,expected in manifest.items():\n    assert hashlib.sha256((action_root/name).read_bytes()).hexdigest()==expected,name\n"
        "for service_name in ('action_service','llm_service'):\n"
        "    old=globals().get(service_name)\n"
        "    if old is not None:\n        old.shutdown();old.server_close();globals()[service_name]=None\n"
        "for name in list(sys.modules):\n    if name=='src' or name.startswith('src.'):\n        del sys.modules[name]\n"
        "sys.path.insert(0,str(action_root))\npayload=json.loads((action_root/'payload.json').read_text())\n"
        "from src.llm_edit.colab_runtime import contract_for\ncontract_for(payload)\n"
        "print('Quellpaket geprüft:',BUNDLE_SHA256[:12],payload['prompt_version'])\n")
    add('markdown','## Modell und GPU-Speicher\n\nDie nächste Zelle lädt einmal oder bindet bereits geladene '
        'passende Qwen-Gewichte an den neuen Vertrag. Speicherwerte sind Messungen dieser Laufzeit, keine Schätzung.')
    add('code',"from src.face_actions.runtime import load_engine,memory_snapshot\n"
        "existing=globals().get('engine')\nengine=load_engine(payload,existing)\n"
        "print(json.dumps(engine.metadata,ensure_ascii=False,indent=2))\n"
        "messages=engine.contract.messages_for_request(payload['system_prompt'],'Nase etwas schmaler')\n"
        "tokens=engine.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)\n"
        "print('Prompt-Tokens:',len(tokens),'Ausgabelimit:',engine.max_tokens,'Kontextlimit:',engine.n_ctx)\n"
        "if len(tokens)+engine.max_tokens>engine.n_ctx:\n    raise RuntimeError('Prompt zu lang; nicht still abschneiden.')\n")
    add('markdown','## Die festen 20 Fälle\n\nEs werden ausschließlich Textentscheidungen geprüft. '
        'Rohantworten und Ergebnisse werden nach jeder Anfrage gesichert. '
        'Abweichende Felder werden einzeln genannt. Die Zusatzdiagnose gleicher Werkzeugaufträge '
        'ändert die strenge Quote nicht. Bei Abbruch bleibt ein erkennbarer Teilbericht. '
        'Keine Bilder werden verändert. Kein Tunnel erforderlich.')
    add('code',"from datetime import datetime,timezone\nfrom src.face_actions.check import run_check\n"
        "report_path=Path('/content')/('face_actions_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')\n"
        "report=run_check(engine,report_path,payload['cases_source'])\n"
        "print('Sprachkriterium erfüllt:',report['accepted'])\n"
        "from google.colab import files\nfiles.download(str(report_path))\n")
    add('markdown','## Eigene Texte ohne Bildbearbeitung\n\nDiese Zelle kann nach dem Modellladen beliebig oft ausgeführt werden. '
        'Die Ausgabe kann lokal auch ohne Qwen als JSON getestet werden.')
    add('code',"text='Füge einen Vollbart hinzu'\ndecision,details=engine.interpret(text)\n"
        "print(json.dumps(dict(decision=decision,details=details),ensure_ascii=False,indent=2))\n")
    add('markdown','## Optional: Textdienst für die Browserseite\n\nDie nächsten beiden Codezellen nur ausführen, '
        'wenn eine für diese Nutzung geeignete Laufzeit bereitsteht. Der Dienst verarbeitet nur Text, '
        'lädt kein SDXL und führt keinen Bildauftrag aus. In der lokalen Appearance-Seite unter '
        '„Textauftrag / JSON prüfen“ verbinden. Verbindungscode nicht weitergeben.')
    add('code',"from src.face_actions.http_service import start_service\n"
        "old=globals().get('action_service')\n"
        "if old is not None:\n    old.shutdown();old.server_close()\n"
        "action_service,action_code=start_service(engine)\nprint('Qwen-Dienst auf Port',action_service.server_port)\n")
    add('code',"from src.appearance.gpu_tunnel import start_tunnel,start_ngrok\n"
        "TUNNEL_PROVIDER='cloudflare'\nold=globals().get('action_tunnel')\n"
        "if old is not None:\n    old.stop()\n"
        "if TUNNEL_PROVIDER=='cloudflare':\n    action_tunnel=start_tunnel(action_service.server_port,Path('/content/action_tunnel'))\n"
        "elif TUNNEL_PROVIDER=='ngrok':\n"
        "    import getpass\n    subprocess.run([sys.executable,'-m','pip','install','--quiet','pyngrok==9.1.5'],check=True)\n"
        "    token=getpass.getpass('Persönlichen ngrok-Authtoken eingeben: ')\n"
        "    try:\n        action_tunnel=start_ngrok(action_service.server_port,Path('/content/action_ngrok'),token)\n"
        "    finally:\n        del token\n"
        "else:\n    raise ValueError('cloudflare oder ngrok wählen.')\n"
        "print('Qwen-Adresse:',action_tunnel.url)\nprint('Qwen-Verbindungscode:',action_code)\n")
    add('markdown','Cloudflare HTTP 429: warten, keine schnellen Wiederholungen. ngrok ist optional und '
        'benötigt ein eigenes Konto mit persönlichem Authtoken. Für den Sprachtest oben ist beides unnötig. '
        'Zum Beenden: `action_tunnel.stop(); action_service.shutdown()`. '
        'Für die Bildgenerierung bleibt das separate SDXL-Notebook zuständig.')
    # Run All performs the notebook language check only. Starting an external
    # browser connection is an explicit, optional choice.
    for cell in cells:
        if cell['cell_type']!='code':continue
        source=''.join(cell['source'])
        if 'from src.face_actions.http_service import start_service' in source:
            source="START_BROWSER_SERVICE=False  # Optional für die Browserverbindung auf True setzen.\nif START_BROWSER_SERVICE:\n"+textwrap.indent(source,'    ')+"else:\n    print('Browserdienst übersprungen; Sprachtest benötigt keinen Tunnel.')\n"
        elif "TUNNEL_PROVIDER='cloudflare'" in source:
            source="if globals().get('START_BROWSER_SERVICE',False):\n"+textwrap.indent(source,'    ')+"else:\n    print('Tunnel übersprungen.')\n"
        cell['source']=source.splitlines(keepends=True)
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python'),
        colab=dict(name='face_actions_qwen.ipynb')))


def main():
    target=ROOT/'notebooks/appearance/face_actions_qwen.ipynb'
    target.write_text(json.dumps(build_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    Path(__file__).with_name('action.schema.json').write_text(json.dumps(contract.schema(),indent=2)+'\n',encoding='utf8')
    print(target)


if __name__=='__main__':main()
