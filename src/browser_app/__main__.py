"""Run the browser with the main environment's segmentation dependencies."""
import os
from importlib.util import find_spec
import sys


def main():
    if find_spec('scipy') is None:
        raise SystemExit(
            'SciPy fehlt in der Browser-Laufzeit. Einmal im Projektordner ausführen:\n'
            f'uv pip install --python "{sys.executable}" "scipy>=1.11"\n'
            'Danach den Browser erneut starten.'
        )
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from .server import main as serve
    serve()


if __name__ == '__main__':
    main()
