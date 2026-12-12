"""Visible, editable masks. Iris geometry comes exclusively from MediaPipe."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.landmarks.mapping import EYES

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ('iris', 'hair', 'skin', 'beard', 'custom')


def validate_mask(mask, size, *, allow_empty=False):
    if not isinstance(mask, Image.Image) or mask.size != size:
        raise ValueError('Maske und Bild müssen dieselbe Größe haben; kein automatisches Skalieren.')
    if mask.mode not in ('L', '1'):
        raise ValueError('Eine Graustufenmaske (PNG, Modus L) auswählen.')
    result = mask.convert('L')
    if not allow_empty and not result.getbbox():
        raise ValueError('Die Maske ist leer. Zuerst einen Bereich erkennen oder einzeichnen.')
    return result


def feather_inside(mask, radius):
    if not isinstance(radius, (int, float)) or not np.isfinite(radius) or not 0 <= radius <= 20:
        raise ValueError('Weicher Rand muss zwischen 0 und 20 Pixeln liegen.')
    if radius == 0:
        return mask.copy()
    # Never expand the authorized region into adjacent features.
    softened = np.minimum(np.asarray(mask), np.asarray(mask.filter(ImageFilter.GaussianBlur(radius))))
    return Image.fromarray(softened.astype('uint8'))


def iris_mask(image, points, *, side='all', pupil_fraction=.32, feather=1., protect_highlights=True):
    points = np.asarray(points, dtype=float)
    if points.shape != (478, 2) or not np.isfinite(points).all():
        raise ValueError('478 endliche MediaPipe-Punkte in Bildpixeln erforderlich.')
    if side not in ('all', 'image-left', 'image-right'):
        raise ValueError('Bildlinks, bildrechts oder beide Augen auswählen.')
    if not isinstance(pupil_fraction, (int, float)) or not np.isfinite(pupil_fraction) or not 0 <= pupil_fraction <= .65:
        raise ValueError('Pupillenschutz muss zwischen 0 und 0.65 liegen.')
    height, width = image.height, image.width
    yy, xx = np.mgrid[:height, :width]
    output = np.zeros((height, width), dtype=np.uint8)
    eyes = sorted(EYES, key=lambda eye: points[eye[2], 0])
    for index, (upper, lower, center_id, rim_ids) in enumerate(eyes):
        if side != 'all' and index != (0 if side == 'image-left' else 1):
            continue
        center = points[center_id]
        radius = float(np.median(np.linalg.norm(points[rim_ids] - center, axis=1)))
        if radius < 1 or radius > min(image.size) / 5:
            raise ValueError('Keine plausible Irisgröße erkannt. Maske manuell prüfen/korrigieren.')
        distance = np.hypot(xx - center[0], yy - center[1])
        disk = (distance <= radius) & (distance >= radius * pupil_fraction)
        eyelid = Image.new('L', image.size)
        ImageDraw.Draw(eyelid).polygon([tuple(point) for point in points[upper + list(reversed(lower))]], fill=255)
        disk &= np.asarray(eyelid) > 0
        output[disk] = 255
    if protect_highlights:
        output[np.min(np.asarray(image.convert('RGB')), axis=2) > 225] = 0
    mask = feather_inside(Image.fromarray(output), feather)
    return validate_mask(mask, image.size)


def detect_landmarks(image):
    if importlib.util.find_spec('mediapipe') is not None:
        from src.landmarks.detector import FaceLandmarkDetector
        with FaceLandmarkDetector() as detector:
            return detector.detect(image)
    # Reuse the project's isolated installation, without adding Torch to it or
    # MediaPipe to the application's main environment.
    environment = ROOT / 'src' / 'landmarks' / '.venv'
    python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        raise ValueError('MediaPipe fehlt. Zuerst python -m src.landmarks.setup ausführen oder die Maske einzeichnen.')
    with tempfile.TemporaryDirectory(prefix='appearance-iris-') as folder:
        source, target = Path(folder) / 'image.png', Path(folder) / 'landmarks.json'
        image.save(source)
        process = subprocess.run([str(python), '-m', 'src.appearance.landmark_worker',
            '--image', str(source), '--output', str(target)], cwd=ROOT, capture_output=True,
            text=True, encoding='utf-8', errors='replace', timeout=90)
        if process.returncode != 0 or not target.is_file():
            raise ValueError('MediaPipe: ' + (process.stderr.strip()[-1200:] or 'Landmarkenerkennung fehlgeschlagen.'))
        return json.loads(target.read_text(encoding='utf-8'))


class MaskProvider:
    """Load segmentation models on demand and reuse them across images."""
    def __init__(self, *, landmark_detector=None):
        self.segmenter = None
        self.beard_segmenter = None
        self.landmark_detector = landmark_detector

    def get_segmenter(self):
        if self.segmenter is None:
            from src.integrated_prototype.resources import require_ram
            require_ram(1_800_000_000,'FACER-Gesichtssegmentierung')
            try:
                from src.segmentation.segmentation_utils import FaceSegmenter
            except ImportError as error:
                raise ValueError('Haar-/Gesichtssegmentierung fehlt in dieser Python-Umgebung. '
                    'Den Browser aus der eingerichteten Hauptumgebung starten: '
                    '.venv/Scripts/python.exe -m src.browser_app. '
                    f'Aktuelle Laufzeit: {sys.executable}; fehlendes Paket: {error.name}.') from error
            self.segmenter = FaceSegmenter(device='cpu')
        return self.segmenter

    def generate(self, image, region, **options):
        detect = self.landmark_detector or detect_landmarks
        if region == 'beard':
            from .beard import BeardSegmenter, creation_mask, validate_options, validate_layout
            mode = options.pop('mode', 'detect')
            scale = options.pop('scale', 1.)
            style = options.pop('style',None)
            if style not in (None,'goatee') or (style is not None and mode!='create'):
                raise ValueError('Dieser Bartstil ist nur beim Hinzufügen verfügbar.')
            validate_options(options.get('part', 'all'), options.get('confidence', .25))
            validate_layout(mode, scale, options.get('padding', 0))
            detection = detect(image)
            if mode == 'create':
                mask, meta = creation_mask(image, detection['pixel_xy'], part=options.get('part', 'all'),
                    scale=scale, padding=options.get('padding', 0),style=style)
                return mask, dict(meta, landmark_model=detection['model'])
            if self.beard_segmenter is None:
                self.beard_segmenter = BeardSegmenter()
            mask, meta = self.beard_segmenter.segment(image, detection['pixel_xy'], **options)
            return mask, dict(meta, landmark_model=detection['model'])
        if region == 'iris':
            detection = detect(image)
            return iris_mask(image, detection['pixel_xy'], **options), dict(
                provider='mediapipe-478', model=detection['model'], side=options.get('side', 'all'),
                pupil_fraction=options.get('pupil_fraction', .32),
                note='Pupille geometrisch geschätzt; Iris-/Lidgrenzen visuell prüfen.')
        if region not in ('skin', 'hair'):
            raise ValueError('Freie Bereiche bitte einzeichnen oder eine Maske importieren.')
        self.get_segmenter()
        reference=detect(image)['pixel_xy']
        confidence=None
        if region=='hair' and hasattr(self.segmenter,'segment_with_confidence'):
            labels,confidence=self.segmenter.segment_with_confidence(image,require_single=True,face_landmarks=reference)
        else:labels = self.segmenter.segment(image, require_single=True,face_landmarks=reference)
        names = tuple(self.segmenter.parser.label_names)
        if region=='hair' and options.get('hairstyle'):
            from .hair import hairstyle_mask
            mask=hairstyle_mask(labels,names,reference,image.size,options['hairstyle'])
            return mask,dict(provider='facer-reviewed-hairstyle-support-v1',review_required=True,
                style=options['hairstyle'],note='Gesicht und Ohren geschützt; bei langem Haar sind seitlicher Hintergrund und Schulterbereich freigegeben. Maske prüfen.')
        wanted = ('hair',) if region == 'hair' else ('face', 'skin', 'nose', 'lr', 'rr', 'neck')
        ids = [index for index, name in enumerate(names) if name in wanted]
        mask = Image.fromarray(np.isin(np.asarray(labels), ids).astype('uint8') * 255)
        mask = feather_inside(validate_mask(mask, image.size), 2)
        meta=dict(provider='facer-farl/celebm/448', classes=[names[i] for i in ids],
            note='Keine eigenen Klassen für Iris oder Bart; Hautmaske schließt Hals und Ohren ein.')
        if region=='hair':
            selected=np.asarray(mask)>0
            scores=np.asarray(confidence)[selected] if confidence is not None else np.array([])
            area=float(selected.mean())
            uncertain=not scores.size or float(scores.mean())<.75 or area>.5 or area<.002 or float((scores<.60).mean())>.15
            meta.update(review_required=True,confidence_status='uncertain' if uncertain else 'plausible',
                area_fraction=round(area,6),mean_probability=round(float(scores.mean()),4) if scores.size else None,
                low_confidence_fraction=round(float((scores<.60).mean()),4) if scores.size else None,
                note=('Unsicherer Haarvorschlag. ' if uncertain else 'Haarvorschlag. ')+
                    'Haaransatz, Hut, Ohren und Hintergrund prüfen; vor Bearbeitung Maske ausdrücklich bestätigen. '
                    'Modellwahrscheinlichkeiten sind keine kalibrierte Qualitätsgarantie.')
        return mask,meta
