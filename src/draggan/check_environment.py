"""Check source, imports, CUDA and operator mode without loading model weights."""
import json
import importlib.metadata

from .backend import runtime


def main():
    with runtime(None, 'ref') as (torch, renderer):
        print(json.dumps({'gpu': torch.cuda.get_device_name(),
                          'vram_gib': torch.cuda.get_device_properties(0).total_memory/2**30,
                          'torch_cuda': torch.version.cuda, 'ops': 'ref',
                          'versions': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'Pillow']}}, indent=2))
    print('Importcheck erfolgreich. Modell und Gradienten werden erst im 10-Schritte-Probelauf geprüft.', flush=True)


if __name__ == '__main__':
    main()
