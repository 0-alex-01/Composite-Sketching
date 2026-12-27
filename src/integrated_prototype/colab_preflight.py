"""Readable diagnostics before loading a large model; no downloads."""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil


def inspect(output=None):
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.utils import CacheNotFound
    from .resources import available_ram
    import torch
    cache = Path(HF_HUB_CACHE)
    target = cache
    while not target.exists():
        target = target.parent
    data = dict(python=platform.python_version(), available_ram_bytes=available_ram(),
                torch=torch.__version__, cuda=torch.cuda.is_available(),
                hf_hub_cache=str(cache), torch_hub_cache=torch.hub.get_dir(),
                disk_free_bytes=shutil.disk_usage(target).free, packages={})
    for package in ('transformers','diffusers','accelerate','bitsandbytes','mediapipe','pyfacer'):
        try:
            data['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            data['packages'][package] = None
    if data['cuda']:
        free, total = torch.cuda.mem_get_info()
        data['gpu'] = dict(name=torch.cuda.get_device_name(0), free_bytes=free, total_bytes=total)
    try:
        scanned = scan_cache_dir(cache)
        data['models'] = [dict(repo=repo.repo_id, bytes=repo.size_on_disk,
                               revisions=sorted(rev.commit_hash for rev in repo.revisions)) for repo in scanned.repos]
        data['cache_warnings'] = [str(warning) for warning in scanned.warnings]
    except CacheNotFound:
        data['models'] = []
        data['cache_warnings'] = ['Modellcache noch nicht vorhanden; bisher keine Modelle heruntergeladen.']
    except OSError as error:
        data['models'] = []
        data['cache_warnings'] = [str(error)]
    data['incomplete'] = [dict(path=str(path),bytes=path.stat().st_size)
                          for path in cache.rglob('*.incomplete')] if cache.is_dir() else []
    print(json.dumps(data,ensure_ascii=False,indent=2))
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    return data
