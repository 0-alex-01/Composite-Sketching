"""Run a visible two-step training check, or train/cache a LoRA independently."""
import argparse
import copy
import faulthandler
import importlib
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from .backend import check_upstream, training_identity
from .experiment import ROOT, load_recipe, read_json, write_json


class TerminalProgress:
    def tqdm(self, iterable, **kwargs):
        from tqdm import tqdm
        return tqdm(iterable, file=sys.stdout, mininterval=1, **kwargs)


def train_recipe(edit, *, smoke_test=False, upstream=None, cache=None, diagnostics_seconds=120, trainer=None):
    print('[1/4] Eingangspaket pruefen ...', flush=True)
    recipe, image, _ = load_recipe(edit)
    recipe = copy.deepcopy(recipe)
    if smoke_test:
        recipe['config']['lora_steps'] = 2
    config = recipe['config']
    key = training_identity(recipe)
    lora = Path(cache or ROOT/'data/dragdiffusion/cache')/key
    if not smoke_test and lora.exists():
        marker = lora/'training.json'
        if marker.is_file() and read_json(marker).get('key') == key and (
                list(lora.glob('*.safetensors')) or list(lora.glob('*.bin'))):
            print(f'[Cache] Fertige LoRA wiederverwenden: {lora}', flush=True)
            return read_json(marker)
        raise ValueError(f'Unvollständiger Cache: {lora}. Anderen --cache wählen.')
    if diagnostics_seconds:
        faulthandler.enable()
        faulthandler.dump_traceback_later(diagnostics_seconds, repeat=True)
        print(f'[Diagnose] Alle {diagnostics_seconds}s ein Stack-Dump; dieser beendet den Lauf nicht.', flush=True)
    inserted = None
    try:
        if trainer is None:
            print('[2/4] CUDA und offiziellen Code pruefen ...', flush=True)
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('Keine CUDA-GPU verfuegbar.')
            print(f'[GPU] {torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}', flush=True)
            # Prove that a GPU operation completes before loading the training pipeline.
            probe = torch.ones((32, 32), device='cuda')
            value = (probe @ probe).sum().item()
            torch.cuda.synchronize()
            print(f'[GPU] Matrix-Test erfolgreich: {value}', flush=True)
            path = check_upstream(upstream or ROOT/'external/DragDiffusion')
            inserted = str(path); sys.path.insert(0, inserted)
            trainer = importlib.import_module('utils.lora_utils').train_lora
        print(f'[3/4] Modell laden, dann {config["lora_steps"]} Trainingsschritte; '
              f'Batchgroesse {config["lora_batch_size"]}.', flush=True)
        parent = None if smoke_test else lora.parent
        if parent:
            parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            weights = Path(temporary)/'weights'
            trainer(np.asarray(image).copy(), recipe['prompt'], config['model'], config['vae'],
                    str(weights), config['lora_steps'], config['lora_lr'],
                    config['lora_batch_size'], config['lora_rank'], TerminalProgress())
            if not list(weights.glob('*.safetensors')) and not list(weights.glob('*.bin')):
                raise RuntimeError('Trainer hat keine LoRA-Gewichte erzeugt.')
            metadata = {'key': key, 'training_seed': 0, 'lora_steps': config['lora_steps'],
                        'smoke_test': smoke_test, 'elapsed_seconds': time.perf_counter()-started}
            if not smoke_test:
                write_json(weights/'training.json', metadata)
                weights.rename(lora)
        print(f'[4/4] Fertig: {metadata["elapsed_seconds"]:.1f} s. '
              + ('Testgewichte verworfen; keine fertige Versuchs-LoRA.' if smoke_test else f'Cache: {lora}'), flush=True)
        return metadata
    finally:
        if inserted is not None:
            sys.path.remove(inserted)
        if diagnostics_seconds:
            faulthandler.cancel_dump_traceback_later()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edit', type=Path, required=True)
    parser.add_argument('--smoke-test', action='store_true', help='Nur 2 Trainingsschritte, Testgewichte anschließend verwerfen')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--diagnostics-seconds', type=int, default=120)
    args = parser.parse_args(argv)
    if args.diagnostics_seconds < 0:
        parser.error('diagnostics-seconds muss >= 0 sein.')
    train_recipe(args.edit, smoke_test=args.smoke_test, cache=args.cache, upstream=args.upstream,
                 diagnostics_seconds=args.diagnostics_seconds)


if __name__ == '__main__':
    main()
