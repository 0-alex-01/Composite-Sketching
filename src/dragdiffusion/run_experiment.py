"""Execute a prepared DragDiffusion recipe, or validate it without loading models."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from .experiment import ROOT, branch_folder, load_recipe, save_result, source_info


def execute(edit, *, output=None, reconstruct=False, upstream=None, cache=None, backend=None):
    print('[Vorbereitung] Rezept, Bild, Maske und Punkte pruefen ...', flush=True)
    recipe, image, mask = load_recipe(edit)
    if output is not None and Path(output).exists():
        raise ValueError('Ergebnisordner existiert bereits; nichts überschrieben.')
    if backend is None:
        from .backend import run_official
        backend = run_official
    source = source_info()
    result, details = backend(recipe, image, mask, reconstruct=reconstruct, upstream=upstream, cache=cache)
    mode = 'reconstruction' if reconstruct else 'edit'
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = Path(output) if output else ROOT/'data/dragdiffusion/runs'/branch_folder()/timestamp/mode
    print(f'[Speichern] Ergebnis und Vergleich: {folder}', flush=True)
    return save_result(folder, recipe, image, mask, result, dict(
        details, method='dragdiffusion', mode=mode, created_utc=timestamp, source=source,
        input_recipe=str(Path(edit).resolve()), working_image_sha256=recipe['image_sha256'],
        mask_sha256=recipe['mask_sha256'],
        note='Raw generative result; no restoration of original pixels outside mask.'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edit', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--reconstruct', action='store_true', help='Kontrolllauf ohne Punktbewegung und Optimierung')
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--output', type=Path, help='Neuer Ergebnisordner; darf noch nicht existieren')
    args = parser.parse_args(argv)
    try:
        if args.validate_only:
            load_recipe(args.edit)
            print('Rezept, Bild, Maske und Punkte sind gültig. Keine Dateien erzeugt.')
        else:
            print(execute(args.edit, output=args.output, reconstruct=args.reconstruct,
                          upstream=args.upstream, cache=args.cache))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
