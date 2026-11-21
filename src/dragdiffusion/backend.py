"""Adapter to the unmodified official Real Image functions; imported only on demand."""
import importlib
import importlib.metadata
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from .experiment import ROOT, fingerprint, git_value, read_json, write_json

UPSTREAM_URL = 'https://github.com/Yujun-Shi/DragDiffusion.git'
UPSTREAM_REVISION = 'ebe659a9c5b722f25d9690e74d813fca96531f97'


class ConsoleProgress:
    """Replace Gradio's UI-only training progress with a terminal progress bar."""
    def tqdm(self, iterable, **kwargs):
        from tqdm import tqdm
        return tqdm(iterable, file=sys.stdout, mininterval=1, **kwargs)


def check_upstream(path):
    path = Path(path).resolve()
    for filename in ['drag_pipeline.py', 'utils/ui_utils.py', 'utils/lora_utils.py']:
        if not (path/filename).is_file():
            raise ValueError(f'Offizieller Checkout unvollständig: {path/filename}')
    if git_value('rev-parse', 'HEAD', cwd=path) != UPSTREAM_REVISION:
        raise ValueError(f'Backend benötigt Upstream-Commit {UPSTREAM_REVISION}. Siehe setup_backend.py.')
    if git_value('status', '--porcelain', '--untracked-files=no', cwd=path):
        raise ValueError('Upstream enthält Änderungen an erfassten Dateien; unveränderten Checkout verwenden.')
    return path


def training_identity(recipe, revision=UPSTREAM_REVISION):
    import hashlib
    import json
    config = recipe['config']
    value = {'image': recipe['image_sha256'], 'prompt': recipe['prompt'], 'upstream': revision,
             'training_seed': 0, 'config': {k: config[k] for k in
             ['model', 'vae', 'lora_steps', 'lora_lr', 'lora_batch_size', 'lora_rank']}}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_official(recipe, image, mask, *, reconstruct=False, upstream=None, cache=None):
    print('[Backend] Checkout und CUDA pruefen; Module laden ...', flush=True)
    upstream = check_upstream(upstream or ROOT/'external/DragDiffusion')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Der offizielle DragDiffusion-Backend benötigt eine NVIDIA-CUDA-GPU.')
    # Upstream uses absolute imports (drag_pipeline and utils); one checkout per process.
    if 'utils' in sys.modules:
        origin = getattr(sys.modules['utils'], '__file__', None)
        if not origin or not Path(origin).resolve().is_relative_to(upstream):
            raise RuntimeError('Ein anderes utils-Modul ist geladen. Neuen Python-Prozess starten.')
    sys.path.insert(0, str(upstream))
    try:
        ui = importlib.import_module('utils.ui_utils')
        if not Path(ui.__file__).resolve().is_relative_to(upstream):
            raise RuntimeError('Falsches Backend importiert; neuen Python-Prozess starten.')
        config = recipe['config']
        key = training_identity(recipe)
        lora = Path(cache or ROOT/'data/dragdiffusion/cache')/key
        marker = lora/'training.json'
        reused = marker.is_file() and read_json(marker).get('key') == key
        if reused and not list(lora.glob('*.safetensors')) and not list(lora.glob('*.bin')):
            raise ValueError(f'LoRA-Gewichte fehlen im Cache: {lora}. Anderen --cache wählen oder Cache reparieren.')
        training_seconds = 0.0
        if not reused:
            print(f'[LoRA] Modell laden und {config["lora_steps"]} Trainingsschritte ausfuehren ...', flush=True)
            if lora.exists():
                raise ValueError(f'Unvollständiger LoRA-Cache: {lora}. Prüfen und gezielt entfernen oder anderen --cache wählen.')
            lora.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            with tempfile.TemporaryDirectory(dir=lora.parent) as temporary:
                staged = Path(temporary)/'weights'
                ui.train_lora_interface(np.asarray(image).copy(), recipe['prompt'], config['model'], config['vae'],
                                        str(staged), config['lora_steps'], config['lora_lr'],
                                        config['lora_batch_size'], config['lora_rank'], progress=ConsoleProgress())
                if not list(staged.glob('*.safetensors')) and not list(staged.glob('*.bin')):
                    raise RuntimeError('Training hat keine LoRA-Gewichte erzeugt.')
                write_json(staged/'training.json', {'key': key, 'training_seed': 0})
                staged.rename(lora)
            training_seconds = time.perf_counter()-started
            print(f'[LoRA] Training und Speicherung fertig ({training_seconds:.1f} s).', flush=True)
        else:
            print('[LoRA] Vorhandene Gewichte wiederverwenden; kein neues Training.', flush=True)
        points = [list(point) for point in recipe['points']]
        if reconstruct:
            points = [list(points[i-i%2]) for i in range(len(points))]
        started = time.perf_counter()
        phase = 'Kontrollrekonstruktion ohne Punktoptimierung' if reconstruct else 'Inversion, Punktoptimierung und Bildgenerierung'
        print(f'[Diffusion] {phase} ...', flush=True)
        # Upstream always writes a UI plot. Keep it in scratch, not in the result tree.
        with tempfile.TemporaryDirectory() as scratch:
            array = ui.run_drag(np.asarray(image).copy(), np.asarray(image).copy(), np.asarray(mask).copy(),
                                recipe['prompt'], points, config['inversion_strength'], config['lam'],
                                config['latent_lr'], 0 if reconstruct else config['n_pix_step'],
                                config['model'], config['vae'], str(lora), 0, 10, save_dir=scratch)
        inference_seconds = time.perf_counter()-started
        print(f'[Diffusion] Fertig ({inference_seconds:.1f} s).', flush=True)
        array = np.asarray(array)
        if array.dtype != np.uint8 or array.shape != (image.height, image.width, 3):
            raise ValueError('Unerwartetes Ausgabeformat des offiziellen Backends.')
        versions = {}
        for package in ['torch', 'diffusers', 'transformers', 'accelerate', 'huggingface-hub']:
            versions[package] = importlib.metadata.version(package)
        return Image.fromarray(array), {
            'upstream_url': UPSTREAM_URL, 'upstream_commit': UPSTREAM_REVISION,
            'versions': versions, 'gpu': torch.cuda.get_device_name(), 'training_seed': 0,
            'editing_seed': 42, 'lora_cache_key': key, 'lora_reused': reused,
            'training_seconds_this_run': training_seconds, 'inference_seconds': inference_seconds,
            'result_sha256': fingerprint(Image.fromarray(array)),
            'effective_points': points, 'effective_n_pix_step': 0 if reconstruct else config['n_pix_step'],
            'inference_steps': 50, 'guidance_scale': 1.0, 'start_step': 0, 'start_layer': 10,
        }
    finally:
        sys.path.remove(str(upstream))
