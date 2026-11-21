"""Fetch only the pinned DragGAN source and explicitly selected face-model assets."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from src.dragdiffusion.experiment import ROOT, git_value, read_json, write_json
from .progress import report

REVISION = '336f120ce126aca6f55dc58537e76c10d19eabd0'
URL = 'https://github.com/XingangPan/DragGAN.git'
ASSETS = {
    'stylegan2-ffhq-512x512.pkl': 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-512x512.pkl',
    'vgg16.pt': 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/vgg16.pt',
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_upstream(path):
    path = Path(path).resolve()
    if git_value('rev-parse', 'HEAD', cwd=path) != REVISION:
        raise ValueError(f'DragGAN-Checkout muss Commit {REVISION} verwenden.')
    if git_value('status', '--porcelain', '--untracked-files=no', cwd=path):
        raise ValueError('Upstream-Dateien wurden geändert; unveränderten Checkout verwenden.')
    for name in ['viz/renderer.py', 'legacy.py', 'training/networks_stylegan2.py']:
        if not (path/name).is_file():
            raise ValueError(f'Checkout unvollständig: {name}')
    return path


def setup(path):
    path = Path(path).resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', URL, str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'sparse-checkout', 'set', 'viz', 'training', 'torch_utils', 'dnnlib', 'scripts'], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', REVISION], check=True)
    return check_upstream(path)


def download_assets(folder):
    import requests
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for name, url in ASSETS.items():
        target = folder/name
        manifest = folder/(name+'.json')
        if target.exists():
            if not manifest.is_file() or read_json(manifest).get('sha256') != file_hash(target):
                raise ValueError(f'Vorhandene Datei ohne passenden Hash-Nachweis: {target}')
            print(f'[Download] Vorhanden und geprüft: {name}', flush=True)
            continue
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get('Content-Length', 0)) or None
            count = 0
            with tempfile.NamedTemporaryFile(dir=folder, suffix='.part', delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    report('Download '+name, 0, total, unit='B')
                    for chunk in response.iter_content(chunk_size=1024*1024):
                        if chunk:
                            stream.write(chunk); count += len(chunk)
                            report('Download '+name, count, total, unit='B')
                    stream.close()
                    if not count or total is not None and count != total:
                        raise RuntimeError('Download unvollständig.')
                    digest = file_hash(temporary)
                    temporary.rename(target)
                    write_json(manifest, {'url': url, 'bytes': count, 'sha256': digest})
                finally:
                    stream.close()
                    temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-models', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'external/DragGAN')
    parser.add_argument('--models', type=Path, default=ROOT/'data/draggan/models')
    args = parser.parse_args(argv)
    print('[Setup] Offiziellen Checkout prüfen/laden ...', flush=True)
    print(setup(args.output), flush=True)
    if args.download_models:
        download_assets(args.models)


if __name__ == '__main__':
    main()
