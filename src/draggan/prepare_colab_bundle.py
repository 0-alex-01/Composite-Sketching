"""Bundle the DragGAN runner and input package without weights or old results."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from src.dragdiffusion.experiment import ROOT
from .prepare import load_recipe


def bundle(edit, output):
    edit = Path(edit).resolve(); load_recipe(edit)
    files = [(p, 'src/draggan/'+p.name) for p in (ROOT/'src/draggan').iterdir()
             if p.is_file() and p.suffix in {'.py', '.txt', '.md', '.json'}]
    # CPU-only utilities shared by both methods; no diffusion backend/weights.
    files += [(ROOT/'src/dragdiffusion'/name, 'src/dragdiffusion/'+name) for name in ['__init__.py', 'experiment.py']]
    files += [(edit, 'input/edit.json'), (edit.parent/'input.png', 'input/input.png'), (edit.parent/'mask.png', 'input/mask.png')]
    output = Path(output).resolve()
    if output.exists() or output in {p.resolve() for p, _ in files}:
        raise ValueError('ZIP-Ausgabe existiert bereits oder würde eine Eingabe überschreiben.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edit', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    print(bundle(args.edit, args.output or ROOT/'data/draggan/bundles'/f'{args.edit.parent.name}.zip'))


if __name__ == '__main__':
    main()
