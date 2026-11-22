"""Run the landmark tool in its own environment from the repository root."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[2]
    environment=root/'src'/'landmarks'/'.venv'
    python=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not python.is_file():
        raise SystemExit('Landmarkenumgebung fehlt. Einrichten mit: python -m src.landmarks.setup')
    if Path(sys.prefix).resolve()==environment.resolve():
        from .cli import main as run
        run()
    else:
        result=subprocess.run([str(python),'-m','src.landmarks.cli',*sys.argv[1:]],cwd=root)
        raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
