"""Package Kontext helpers and one input image for a remote notebook kernel."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=root / 'data/segmentation_test/05555.png')
    parser.add_argument('--output', type=Path,
                        default=root / 'notebooks/flux_kontext/flux_kontext_inputs_05555.zip')
    args = parser.parse_args(argv)
    files = [(root / name, name) for name in (
        'src/kontext/kontext_utils.py', 'src/kontext/diagnostic_config.json',
        'src/inpainting/inpainting_utils.py',
    )]
    files.append((args.image, 'input' + args.image.suffix.lower()))
    for path, _ in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.resolve() in {path.resolve() for path, _ in files}:
        raise ValueError('Die Ausgabe darf keine Eingabedatei überschreiben.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, 'w', ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
    print(args.output)
    return args.output


if __name__ == '__main__':
    main()
