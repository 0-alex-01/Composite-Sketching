"""Standard-library-only bootstrap, embedded before any project imports in Colab."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


SMOKE = '''
import json
import torch, torchvision, numpy, scipy, matplotlib, mediapipe, facer
from PIL import Image, ImageFont, ImageDraw
from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from diffusers import StableDiffusionXLInpaintPipeline
import accelerate, bitsandbytes, lmformatenforcer
ImageDraw.Draw(Image.new('RGB',(16,16))).text((0,0),'Test')
assert torch.cuda.is_available(), 'Keine CUDA-GPU: GPU-Laufzeit verbinden.'
print(json.dumps({'torch':torch.__version__, 'gpu':torch.cuda.get_device_name(0)}))
'''


def installed_versions():
    return {item.metadata['Name'].lower().replace('_','-'): item.version
            for item in importlib.metadata.distributions() if item.metadata['Name']}


def install_environment(packages, directory, *, smoke=SMOKE, run=subprocess.run, versions=None, pid=None):
    """Install once, validate in a fresh process, then request exactly one kernel restart.

    The success stamp is local to this VM, not Drive. A failed install or import
    never receives a success stamp. Existing CUDA Torch and NumPy are constrained
    so pip cannot replace Colab's binary stack as a side effect of another package.
    """
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    pid = os.getpid() if pid is None else pid
    current = installed_versions() if versions is None else versions
    fingerprint = hashlib.sha256(json.dumps([packages,sys.version_info[:2],smoke],sort_keys=True).encode()).hexdigest()
    stamp = directory / 'environment.json'
    saved = json.loads(stamp.read_text()) if stamp.exists() else {}
    if saved.get('fingerprint') == fingerprint and saved.get('versions') == current:
        return dict(restart=saved['pid'] == pid, reused=True)
    protected = {name:current[name] for name in ('torch','torchvision','torchaudio','numpy') if name in current}
    constraints = directory / 'constraints.txt'
    constraints.write_text(''.join(f'{name}=={value}\n' for name,value in protected.items()))
    log = directory / 'install.log'
    print('Einmalige Installation und Importprüfung; das kann einige Minuten dauern.',flush=True)
    with log.open('w',encoding='utf-8') as stream:
        result = run([sys.executable,'-m','pip','install','--disable-pip-version-check',
                      '--constraint',str(constraints),*packages],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Paketinstallation fehlgeschlagen. Keine Modelle geladen.\n'+log.read_text(encoding='utf-8')[-14000:])
        checked = run([sys.executable,'-c',smoke],stdout=stream,stderr=subprocess.STDOUT)
    if checked.returncode:
        raise RuntimeError('Import-/GPU-Prüfung in frischem Python fehlgeschlagen.\n'+log.read_text(encoding='utf-8')[-14000:])
    after = installed_versions() if versions is None else versions
    stamp.write_text(json.dumps(dict(fingerprint=fingerprint,versions=after,pid=pid)))
    return dict(restart=True,reused=False)


def configure_caches(root):
    """Set all actual cache paths, including inherited HF_HUB_CACHE overrides."""
    root = Path(root).expanduser().resolve()
    paths = dict(HF_HOME=root/'huggingface', HF_HUB_CACHE=root/'huggingface/hub',
                 HUGGINGFACE_HUB_CACHE=root/'huggingface/hub', TORCH_HOME=root/'torch')
    for key,path in paths.items():
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    constants = sys.modules.get('huggingface_hub.constants')
    if constants and Path(constants.HF_HUB_CACHE).resolve() != paths['HF_HUB_CACHE']:
        raise RuntimeError('Cachepfad nach HF-Import geändert. Sitzung neu starten und Einstellungen erneut ausführen.')
    return paths
