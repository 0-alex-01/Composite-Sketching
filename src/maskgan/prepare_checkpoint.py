"""Extract the official download ZIP (which is not itself a PyTorch checkpoint)."""
import argparse
from pathlib import Path
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('data/maskgan/checkpoints/label2face_512p'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        for name in ['latest_net_G.pth', 'opt.txt']:
            destination = args.output / name
            if destination.exists():
                parser.error(f'Ausgabe existiert bereits: {destination}')
            # Exact member names only, no extraction of archive-controlled paths.
            with archive.open(f'checkpoints/label2face_512p/{name}') as source, destination.open('xb') as target:
                shutil.copyfileobj(source, target)
            print(destination)


if __name__ == '__main__':
    main()
