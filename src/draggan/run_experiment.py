"""Separate validation, resumable inversion and bounded point editing."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from src.dragdiffusion.experiment import ROOT, branch_folder
from .prepare import load_recipe
from .artifacts import save_result


def execute(stage, edit, *, model, vgg=None, state, output=None, resume=False, stop_after=None, upstream=None, backend=None):
    recipe, image, mask = load_recipe(edit)
    if output is not None and Path(output).exists():
        raise ValueError('Ergebnisordner existiert bereits.')
    if backend is None:
        from . import backend
    if stage == 'invert':
        if vgg is None:
            raise ValueError('Inversion benötigt --vgg.')
        result, metadata = backend.invert(recipe, image, state, model, vgg, upstream=upstream,
                                          resume=resume, stop_after=stop_after)
        if not metadata['complete']:
            print(f'[Pause] Checkpoint gespeichert. Fortsetzen mit --resume und demselben --state: {state}', flush=True)
            return Path(state)
    elif stage == 'drag':
        result, metadata = backend.drag(recipe, image, mask, state, model, upstream=upstream)
    else:
        raise ValueError('Unbekannte Phase.')
    metadata = dict(metadata, mode=stage, method='draggan', state_path=str(Path(state).resolve()),
                    note='Inversion baseline: W+ with fixed noise and LPIPS+MSE, not PTI; no outside-mask compositing.')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = Path(output) if output else ROOT/'data/draggan/runs'/branch_folder()/timestamp/stage
    print(f'[Speichern] {folder}', flush=True)
    return save_result(folder, recipe, image, mask, result, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validate', 'invert', 'drag'])
    parser.add_argument('--edit', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=ROOT/'data/draggan/models/stylegan2-ffhq-512x512.pkl')
    parser.add_argument('--vgg', type=Path, default=ROOT/'data/draggan/models/vgg16.pt')
    parser.add_argument('--state', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int, help='Nach so vielen zusätzlichen Inversionsschritten pausieren')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--upstream', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.stage == 'validate':
            load_recipe(args.edit); print('Eingabepaket gültig; keine Modelle geladen.', flush=True)
        else:
            if not args.state:
                parser.error('--state erforderlich: expliziter Checkpoint-Ordner.')
            if args.stage == 'drag' and (args.stop_after is not None or args.resume):
                parser.error('--resume/--stop-after gehören zur Inversion.')
            print(execute(args.stage, args.edit, model=args.model, vgg=args.vgg, state=args.state,
                          output=args.output, resume=args.resume, stop_after=args.stop_after, upstream=args.upstream))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
