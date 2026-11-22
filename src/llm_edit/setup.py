"""Explicit one-time download; normal inference never accesses the network."""
import urllib.request
import argparse

from .local_model import (DEFAULT_MODEL, MODEL_URL, MODEL_SIZE, MODEL_SHA256, sha256,
                          STRONG_MODEL, STRONG_URL, STRONG_SIZE, STRONG_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('small', 'strong'), default='small')
    args = parser.parse_args()
    model, url, expected_size, digest = ((STRONG_MODEL,STRONG_URL,STRONG_SIZE,STRONG_SHA256)
        if args.profile == 'strong' else (DEFAULT_MODEL,MODEL_URL,MODEL_SIZE,MODEL_SHA256))
    if model.is_file() and model.stat().st_size == expected_size and sha256(model) == digest:
        print('Lokales Modell bereits vollständig und geprüft: '+str(model))
        return
    model.parent.mkdir(parents=True, exist_ok=True)
    partial = model.with_suffix('.download')
    print(f'Lade lokales Modellprofil {args.profile} ({expected_size/1e9:.2f} GB).', flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as source, partial.open('wb') as target:
            size = 0
            while block := source.read(1024*1024):
                size += len(block)
                if size > expected_size:
                    raise ValueError('Unerwartete Downloadgröße.')
                target.write(block)
        if size != expected_size or sha256(partial) != digest:
            raise ValueError('Download unvollständig oder Prüfsumme stimmt nicht.')
        partial.replace(model)
    finally:
        partial.unlink(missing_ok=True)
    print('Modell gespeichert und SHA256 geprüft: '+str(model))


if __name__ == '__main__':
    main()
