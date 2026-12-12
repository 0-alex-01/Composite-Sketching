"""Read-only hardware, cache and notebook inventory. Never downloads weights."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import hashlib

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {'.pth', '.pt', '.bin', '.safetensors', '.gguf', '.onnx', '.task', '.incomplete','.download','.part'}


def inventory(verify_checksums=False):
    import torch
    from huggingface_hub import constants, scan_cache_dir
    result = dict(python=platform.python_version(), platform=platform.platform(),
                  cpu=platform.processor(), logical_cpus=os.cpu_count(),
                  torch=torch.__version__, cuda=torch.cuda.is_available(), cuda_version=torch.version.cuda,
                  disk_free_bytes=shutil.disk_usage(ROOT).free,
                  hf_hub_cache=str(constants.HF_HUB_CACHE),hf_home=str(constants.HF_HOME),torch_hub_cache=torch.hub.get_dir(),
                  environment={k: os.environ.get(k) for k in ('HF_HOME', 'HF_HUB_CACHE', 'TORCH_HOME')},
                  hf_repositories=[], warnings=[], weights=[], notebook_configuration=[])
    try:
        import psutil
        memory = psutil.virtual_memory()
        result.update(ram_total_bytes=memory.total, ram_available_bytes=memory.available)
    except ImportError:
        result['warnings'].append('psutil fehlt; RAM nicht ermittelt.')
    if torch.cuda.is_available():
        result['gpus'] = [dict(name=torch.cuda.get_device_name(i),
                              vram_bytes=torch.cuda.get_device_properties(i).total_memory)
                          for i in range(torch.cuda.device_count())]
    try:
        cache = scan_cache_dir(constants.HF_HUB_CACHE)
        result['hf_repositories'] = [dict(id=r.repo_id, bytes=r.size_on_disk,
            revisions=[dict(commit=v.commit_hash, path=str(v.snapshot_path), bytes=v.size_on_disk)
                       for v in r.revisions]) for r in cache.repos]
        result['warnings'].extend(map(str, cache.warnings))
    except Exception as error:
        result['warnings'].append(str(error))
    roots = [Path(constants.HF_HUB_CACHE), Path(torch.hub.get_dir()),
             Path.home()/'.cache/clip',
             ROOT/'checkpoints', ROOT/'weights', ROOT/'models', ROOT/'data/maskgan/checkpoints',
             ROOT/'.cache/llm', ROOT/'.cache/beard-segmentation', ROOT/'.cache/face_retrieval',
             ROOT/'src/landmarks/models']
    seen = set()
    result['searched_roots']=[dict(path=str(p.resolve()),exists=p.exists()) for p in roots]
    from src.llm_edit.local_model import MODEL_FILE,MODEL_SIZE,MODEL_SHA256,STRONG_FILE,STRONG_SIZE,STRONG_SHA256
    from src.landmarks.model import MODEL_SHA256 as LANDMARK_SHA256
    expected={MODEL_FILE:(MODEL_SIZE,MODEL_SHA256),STRONG_FILE:(STRONG_SIZE,STRONG_SHA256),
              'face_landmarker.task':(3758596,LANDMARK_SHA256)}
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if not path.is_file() or path.suffix not in WEIGHTS or path.resolve() in seen:
                continue
            seen.add(path.resolve())
            record=dict(path=str(path.resolve()), bytes=path.stat().st_size,
                status='incomplete' if path.suffix in ('.incomplete','.download','.part') or path.stat().st_size == 0 else 'present_not_loaded')
            if path.name in expected:
                size,checksum=expected[path.name]
                if size!=record['bytes']:record['status']='incomplete_or_corrupt'
                elif verify_checksums:
                    with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                    record.update(sha256=actual,expected_sha256=checksum,status='checksum_verified' if actual==checksum else 'incomplete_or_corrupt')
            result['weights'].append(record)
    for path in sorted((ROOT/'notebooks').rglob('*.ipynb')):
        notebook = json.loads(path.read_text(encoding='utf-8'))
        lines = [line.strip()[:300] for cell in notebook.get('cells', []) if cell.get('cell_type') == 'code'
                 for line in ''.join(cell.get('source', [])).splitlines()
                 if any(k in line.lower() for k in ('model_id =', 'model_repo =', 'model_path =',
                     'checkpoint', 'from_pretrained(', 'revision =', 'model_name ='))]
        if lines:
            result['notebook_configuration'].append(dict(path=str(path.relative_to(ROOT)), lines=lines[:30]))
    result['missing_integrations'] = ['CLIP/OpenCLIP Text-Bild-Gewichte', 'FLIP Text-Bild-Gewichte',
        'SigLIP2 Text-Bild-Gewichte', 'SDXL Inpainting', 'FLUX Fill/Kontext', 'Qwen3-14B']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'.cache/final-validation/runtime.json')
    parser.add_argument('--verify-checksums',action='store_true')
    args = parser.parse_args()
    result = inventory(args.verify_checksums)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('notebook_configuration','weights')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
