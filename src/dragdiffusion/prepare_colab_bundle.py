"""Package a validated recipe, inputs and local adapter for a separate GPU runtime."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .experiment import ROOT, load_recipe


def bundle(edit, output):
    edit = Path(edit).resolve()
    load_recipe(edit)
    files = [(p, 'src/dragdiffusion/'+p.name) for p in (ROOT/'src/dragdiffusion').iterdir()
             if p.is_file() and p.suffix in {'.py', '.txt', '.md', '.json'}]
    files += [(edit, 'input/edit.json'), (edit.parent/'input.png', 'input/input.png'),
              (edit.parent/'mask.png', 'input/mask.png')]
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
    output = args.output or ROOT/'data/dragdiffusion/bundles'/f'{args.edit.parent.name}.zip'
    print(bundle(args.edit, output))


if __name__ == '__main__':
    main()
