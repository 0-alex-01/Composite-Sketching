"""Read-only dataset inventory with portable IDs and content-bound fingerprints."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}
DEFAULT_DATASET = Path(__file__).resolve().parents[3] / 'data'


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def read_rgb(path):
    with Image.open(path) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError('Bild größer als 20 Megapixel.')
        return ImageOps.exif_transpose(image).convert('RGB').copy()


def discover(root, *, expected=1000):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'Bildordner nicht gefunden: {root}')
    images, invalid = [], []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        try:
            image = read_rgb(path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            images.append(dict(id=signature(relative)[:24], relative_path=relative,
                               sha256=sha, size=list(image.size), bytes=path.stat().st_size))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            invalid.append(dict(relative_path=relative, error=str(error)))
    if not images:
        raise ValueError('Keine lesbaren Bilder im gewählten Ordner.')
    return dict(root=str(root), images=images, invalid=invalid, expected=expected,
                count_matches=expected is None or len(images) == expected,
                fingerprint=signature(images))


def resolve_image(dataset, image_id):
    item = next((item for item in dataset['images'] if item['id'] == image_id), None)
    if item is None:
        raise ValueError('Unbekannte Bild-ID.')
    root = Path(dataset['root']).resolve()
    path = (root / item['relative_path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Ungültiger Bildpfad.')
    return path
