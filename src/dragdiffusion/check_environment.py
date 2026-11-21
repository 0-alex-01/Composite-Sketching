"""Check the separate GPU environment and upstream imports without model downloads."""
import importlib.metadata
import json
import sys

from .backend import check_upstream
from .experiment import ROOT


def main():
    upstream = check_upstream(ROOT/'external/DragDiffusion')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Keine CUDA-GPU verfügbar. Für Modellversuche GPU-Kernel verwenden.')
    sys.path.insert(0, str(upstream))
    try:
        import utils.ui_utils  # noqa: F401
    finally:
        sys.path.remove(str(upstream))
    print(json.dumps({'python': sys.version, 'gpu': torch.cuda.get_device_name(),
                      'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
                      'versions': {p: importlib.metadata.version(p) for p in
                                   ['torch', 'diffusers', 'transformers', 'huggingface-hub']}}, indent=2))


if __name__ == '__main__':
    main()
