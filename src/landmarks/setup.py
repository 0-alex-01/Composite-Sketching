"""Install the isolated landmark environment and the official model bundle."""
import subprocess
import sys
from .model import ROOT, download_model


def main():
    subprocess.run(['uv', '--cache-dir', str(ROOT/'.cache'/'uv'), 'sync',
                    '--project', str(ROOT/'src'/'landmarks'), '--locked',
                    '--python', sys.executable], cwd=ROOT, check=True)
    info = download_model()
    print(f'Modell: {info["path"]}\nSHA256: {info["sha256"]}')


if __name__ == '__main__':
    main()
