"""Import a PNG copied as base64 from the remote notebook output."""

import base64
import binascii
from datetime import datetime
from pathlib import Path


def main():
    print('Die vollständige Zeile FLUX_PNG_BASE64:... einfügen und Enter drücken:')
    value = input().strip()
    prefix = 'FLUX_PNG_BASE64:'
    if value.startswith(prefix):
        value = value[len(prefix):]
    try:
        content = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise SystemExit('Ungültige Base64-Zeile. Bitte vollständig kopieren.')
    if not content.startswith(b'\x89PNG\r\n\x1a\n'):
        raise SystemExit('Die kopierten Daten sind kein PNG-Bild.')
    destination = Path(__file__).resolve().parents[2] / 'data/inpainting_results'
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f'{datetime.now():%Y%m%dT%H%M%S_%f}_after.png'
    target.write_bytes(content)
    print(f'Bild gespeichert: {target}')


if __name__ == '__main__':
    main()
