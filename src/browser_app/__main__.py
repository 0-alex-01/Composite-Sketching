"""Start with the existing isolated landmark environment when available."""
import os
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    environment = root/'src'/'landmarks'/'.venv'
    python = environment/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if python.is_file() and Path(sys.prefix).resolve() != environment.resolve():
        raise SystemExit(subprocess.call([str(python), '-m', 'src.browser_app', *sys.argv[1:]], cwd=root))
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
