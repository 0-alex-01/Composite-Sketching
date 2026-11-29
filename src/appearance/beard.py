"""Local, pretrained beard segmentation; learned mask, optional geometric subsets."""
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
REVISION = '510f0ca6c66d42a1c52add09669fd36ee1e65af0'
MODEL_URL = ('https://raw.githubusercontent.com/prashants975/Beard-Hair-Image-Segmentation/'
             + REVISION + '/models/best_hair_117_epoch_v4.pt')
MODEL_SHA256 = '6cc66194fe2ab067cced94f9831ea4ac93961d8323ce541193d4eb0aaf9e2e6a'
MODEL_BYTES = 92_276_690
MODEL_PATH = ROOT / '.cache/beard-segmentation/beard-hair-yolov8l.pt'
PARTS = ('all', 'moustache', 'beard-only')
LIP_OUTLINE = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
               375, 321, 405, 314, 17, 84, 181, 91, 146]


def verified_weights(path=MODEL_PATH):
    """Download a fixed checkpoint atomically; never load an unverified pickle."""
    path = Path(path)
    if path.is_file():
        if path.stat().st_size == MODEL_BYTES and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
            return path
        raise ValueError(f'Bart-Gewichte beschädigt oder verändert: {path}. Datei entfernen und erneut versuchen.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as stream:
            temporary = Path(stream.name)
            checksum, count = hashlib.sha256(), 0
            with urlopen(MODEL_URL, timeout=45) as response:
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > MODEL_BYTES:
                        raise ValueError('Unerwartete Größe der Bart-Gewichte.')
                    checksum.update(chunk)
                    stream.write(chunk)
        if count != MODEL_BYTES or checksum.hexdigest() != MODEL_SHA256:
            raise ValueError('Download der Bart-Gewichte unvollständig oder Prüfsumme falsch.')
        temporary.replace(path)
        return path
    except OSError as error:
        raise ValueError('Bart-Modell konnte nicht heruntergeladen werden. Internetverbindung prüfen; '
                         'danach erneut „Maske automatisch bestimmen“ wählen.') from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_options(part, confidence):
    if part not in PARTS:
        raise ValueError('Gesamten Bart, nur Schnurrbart oder Bart ohne Schnurrbart auswählen.')
    if type(confidence) not in (int, float) or not np.isfinite(confidence) or not .1 <= confidence <= .9:
        raise ValueError('Erkennungsschwelle muss zwischen 0.10 und 0.90 liegen.')


def refine_mask(mask, points, part):
    """Protect lips; split a learned beard mask using a head-relative mouth frame.

    The geometry never adds foreground. It does not detect facial hair itself.
    """
    points = np.asarray(points, dtype=float)
    if points.shape != (478, 2) or not np.isfinite(points).all():
        raise ValueError('478 gültige MediaPipe-Landmarken für die Bartmaske erforderlich.')
    if part not in PARTS:
        raise ValueError('Unbekannter Bartbereich.')
    values = np.asarray(mask.convert('L')).copy()
    lips = Image.new('L', mask.size)
    ImageDraw.Draw(lips).polygon([tuple(p) for p in points[LIP_OUTLINE]], fill=255)
    values[np.asarray(lips) > 0] = 0
    if part != 'all':
        center = (points[13] + points[14]) / 2
        horizontal = points[291] - points[61]
        mouth_width = float(np.linalg.norm(horizontal))
        if mouth_width < 3:
            raise ValueError('Mundposition nicht zuverlässig erkannt. Bartmaske manuell prüfen.')
        horizontal /= mouth_width
        down = np.array([-horizontal[1], horizontal[0]])
        if np.dot(points[152] - center, down) < 0:
            down *= -1
        yy, xx = np.mgrid[:mask.height, :mask.width]
        dx, dy = xx - center[0], yy - center[1]
        u, v = dx * horizontal[0] + dy * horizontal[1], dx * down[0] + dy * down[1]
        nose_bottom = np.dot(points[2] - center, down)
        lip_top = np.dot(points[0] - center, down)
        moustache = ((np.abs(u) <= mouth_width * .55) &
                     (v >= nose_bottom - mouth_width * .08) & (v <= lip_top + mouth_width * .02))
        values[~moustache if part == 'moustache' else moustache] = 0
    # Soften only inside the predicted region; never expand into adjacent skin.
    radius = max(.5, min(mask.size) / 512)
    result = Image.fromarray(values)
    return Image.fromarray(np.minimum(values, np.asarray(result.filter(ImageFilter.GaussianBlur(radius)))))


class BeardSegmenter:
    def __init__(self):
        self.model = None

    def _load(self):
        if self.model is None:
            config = ROOT / '.cache/ultralytics'
            config.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault('YOLO_CONFIG_DIR', str(config))
            os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ValueError('Bartsegmentierung fehlt. Installieren: '
                                 'uv pip install --python .venv/Scripts/python.exe -r src/appearance/requirements-beard.txt') from error
            model = YOLO(str(verified_weights()), task='segment')
            if model.names != {0: 'beard', 1: 'hair'}:
                raise ValueError('Unerwartete Klassen im Bart-Modell; keine Maske angewendet.')
            self.model = model
        return self.model

    def segment(self, image, points, *, part='all', confidence=.25):
        validate_options(part, confidence)
        points = np.asarray(points, dtype=float)
        if points.shape != (478, 2) or not np.isfinite(points).all():
            raise ValueError('Gültige MediaPipe-Landmarken erforderlich.')
        model = self._load()
        prediction = model.predict(image.convert('RGB'), device='cpu', imgsz=640,
                                   conf=float(confidence), classes=[0], retina_masks=True,
                                   max_det=20, verbose=False, save=False)[0]
        values = np.zeros((image.height, image.width), dtype='uint8')
        scores = []
        # Retain beard instances associated with the one detected face.
        left, top = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, image.size)
        if prediction.masks is not None:
            for cls, score, support in zip(prediction.boxes.cls.tolist(), prediction.boxes.conf.tolist(),
                                           prediction.masks.data.cpu().numpy()):
                if int(cls) != 0:
                    continue
                if support.shape != values.shape:
                    raise ValueError('Bart-Modell lieferte eine Maske mit falscher Größe.')
                support = support > .5
                if support[top:bottom, left:right].sum() < max(1, support.sum() * .02):
                    continue
                values[support] = 255
                scores.append(round(float(score), 4))
        mask = refine_mask(Image.fromarray(values), points, part)
        if not mask.getbbox():
            raise ValueError('Kein Bart im gewählten Bereich sicher erkannt. Erkennungsschwelle ggf. senken '
                             'oder Maske einzeichnen; es wird keine Ersatzfläche erfunden.')
        return mask, dict(provider='yolov8l-beard-hair', model_revision=REVISION,
            weights_sha256=MODEL_SHA256, classes=['beard'], part=part,
            confidence_threshold=float(confidence), detection_confidences=scores,
            pixels=int(np.count_nonzero(np.asarray(mask))), device='cpu',
            note='Gelernte Bartklasse; Lippen geometrisch ausgespart. Schnurrbart-Auswahl per '
                 'MediaPipe eingegrenzt, keine eigene Modellklasse. Maske prüfen und ggf. korrigieren.')


if __name__ == '__main__':
    print('Bart-Gewichte bereit:', verified_weights())
