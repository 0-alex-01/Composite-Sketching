"""Add authentication before FLUX loading without changing frozen benchmark source.

Run with: python -m evaluation.notebooks.prepare_hf_login_notebooks
This generator deliberately lives outside evaluation/scripts: changing login UI
must not change the embedded inference package or invalidate existing results.
"""
from copy import deepcopy
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROFILES=('flux_fill','flux_kontext')
LOGIN_CODE='''import os, warnings
from getpass import getpass
from huggingface_hub import HfApi, get_token

if RUN_MODELS and ALLOW_MODEL_DOWNLOAD:
    hf_model={'flux-fill':'black-forest-labs/FLUX.1-Fill-dev',
              'flux-kontext':'black-forest-labs/FLUX.1-Kontext-dev'}[METHOD_PROFILE]
    hf_token=None
    try:
        from google.colab import userdata
        hf_token=userdata.get('HF_TOKEN')
    except Exception:
        print('HF_TOKEN aus Colab Secrets nicht verfügbar; vorhandene Anmeldung oder verdeckte Eingabe verwenden.')
    if not hf_token:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='The secret `HF_TOKEN` does not exist.*',category=UserWarning)
            hf_token=get_token()
    if not hf_token:
        print('Zuerst im Browser Zugriff bestätigen: https://huggingface.co/'+hf_model)
        hf_token=getpass('Hugging-Face-Token mit Leserecht (verdeckte Eingabe): ')
    hf_token=hf_token.strip()
    if not hf_token: raise RuntimeError('Kein Token eingegeben. HF_TOKEN in Colab Secrets hinterlegen oder die Zelle erneut ausführen.')
    try:
        HfApi().auth_check(repo_id=hf_model,repo_type='model',token=hf_token)
    except Exception as error:
        hf_status=getattr(getattr(error,'response',None),'status_code',None)
        if hf_status in (401,403):
            raise RuntimeError('Hugging-Face-Zugriff verweigert (HTTP '+str(hf_status)+'). '
                'Auf https://huggingface.co/'+hf_model+' mit dem Konto dieses Tokens anmelden und den Modellzugriff bestätigen. '
                'Der Token braucht Leserecht für dieses Modell. Danach HF_TOKEN korrigieren und diese Zelle erneut ausführen. '
                'Keine Modellgewichte wurden durch diese Zugangskontrolle geladen.') from None
        raise RuntimeError('Zugangsprüfung fehlgeschlagen ('+type(error).__name__+'). '
            'Netzwerkverbindung zu Hugging Face prüfen und die Zelle erneut ausführen.') from None
    os.environ['HF_TOKEN']=hf_token
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The secret `HF_TOKEN` does not exist.*',category=UserWarning)
        hf_effective_token=get_token()
    if hf_effective_token!=hf_token:
        raise RuntimeError('Hugging Face verwendet noch eine frühere Colab-Anmeldung. Python-Sitzung neu starten und alle Zellen erneut ausführen; die VM nicht löschen.')
    del hf_token,hf_effective_token
    print('Hugging-Face-Zugriff bestätigt:',hf_model)
else:
    print('Keine Online-Anmeldung: RUN_MODELS=False oder reiner Cachelauf.')
'''


def build(profile):
    original=ROOT/f'methods_{profile}_colab.ipynb'
    notebook=deepcopy(json.loads(original.read_text(encoding='utf-8')))
    index=next(i for i,c in enumerate(notebook['cells']) if c['cell_type']=='code'
        and 'from google.colab import userdata' in ''.join(c['source']))
    text=('## Hugging-Face-Zugang vor dem Modellladen prüfen\n\n'
        'Auf der verlinkten Modellseite mit deinem Hugging-Face-Konto die Zugangsbedingungen bestätigen. '
        'Unter https://huggingface.co/settings/tokens einen Token mit Leserecht erstellen. '
        'In Colab links über das Schlüsselsymbol als `HF_TOKEN` hinterlegen und Notebookzugriff aktivieren. '
        'Alternativ fragt die nächste Zelle den Token verdeckt ab. Ein Token ersetzt die Modellfreigabe nicht. '
        'Die Zelle prüft nur den Zugang und lädt keine Gewichte. '
        'Inferenzpaket, Prompts und Versuchsparameter sind unverändert; vorhandene Läufe bleiben vergleichbar.')
    notebook['cells'][index]=dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=LOGIN_CODE.splitlines(keepends=True))
    notebook['cells'].insert(index,dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))
    notebook['metadata']['colab']['name']=f'methods_{profile}_login_colab.ipynb'
    return notebook


def main():
    for profile in PROFILES:
        path=ROOT/f'methods_{profile}_login_colab.ipynb'
        path.write_text(json.dumps(build(profile),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print(path.name)


if __name__=='__main__':main()
