"""Clone the official backend into external/, without installing packages or models."""
import argparse
from pathlib import Path
import subprocess

from .backend import UPSTREAM_URL, UPSTREAM_REVISION, check_upstream
from .experiment import ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'external/DragDiffusion')
    args = parser.parse_args(argv)
    target = args.output.resolve()
    if target.exists():
        check_upstream(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', UPSTREAM_URL, str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'checkout', '--detach', UPSTREAM_REVISION], check=True)
        check_upstream(target)
    print(target)


if __name__ == '__main__':
    main()
