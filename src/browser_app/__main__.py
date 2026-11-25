"""Start with the existing isolated landmark environment when available."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    environment = root/'src'/'landmarks'/'.venv'
    python = environment/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if python.is_file() and Path(sys.prefix).resolve() != environment.resolve():
        raise SystemExit(subprocess.call([str(python), '-m', 'src.browser_app', *sys.argv[1:]], cwd=root))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from .server import main as serve
    serve()


if __name__ == '__main__':
    main()
