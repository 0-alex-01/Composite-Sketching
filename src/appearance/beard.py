"""Local, pretrained beard segmentation; learned mask, optional geometric subsets."""
import hashlib
import os
import sys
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
MODEL_PATH = Path(os.environ.get('COMPOSITE_BEARD_MODEL',ROOT / '.cache/beard-segmentation/beard-hair-yolov8l.pt'))
PARTS = ('all', 'moustache', 'beard-only')
MODES = ('detect', 'create')
REVIEW_SCORE = .70  # Review label only; never raises the .25 candidate cutoff.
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


def validate_layout(mode, scale, padding):
    if mode not in MODES:
        raise ValueError('Vorhandenen Bart erkennen oder eine Fläche zum Hinzufügen erstellen.')
    if type(scale) not in (int, float) or not np.isfinite(scale) or not .75 <= scale <= 1.5:
        raise ValueError('Flächengröße muss zwischen 0.75 und 1.50 liegen.')
    if type(padding) is not int or not 0 <= padding <= 20:
        raise ValueError('Randzugabe muss eine ganze Zahl zwischen 0 und 20 Bildpixeln sein.')


def mouth_frame(points, size):
    points = np.asarray(points, dtype=float)
    if points.shape != (478, 2) or not np.isfinite(points).all():
        raise ValueError('478 gültige MediaPipe-Landmarken für die Bartmaske erforderlich.')
    center = (points[13] + points[14]) / 2
    horizontal = points[291] - points[61]
    width = float(np.linalg.norm(horizontal))
    if width < 3:
        raise ValueError('Mundposition nicht zuverlässig erkannt. Maske manuell prüfen.')
    horizontal /= width
    down = np.array([-horizontal[1], horizontal[0]])
    if np.dot(points[152] - center, down) < 0:
        down *= -1
    yy, xx = np.mgrid[:size[1], :size[0]]
    dx, dy = xx - center[0], yy - center[1]
    u, v = (dx * horizontal[0] + dy * horizontal[1]) / width, (dx * down[0] + dy * down[1]) / width
    local = np.stack(((points - center) @ horizontal, (points - center) @ down), axis=1) / width
    return points, center, horizontal, down, width, u, v, local


def lip_protection(points, size):
    lips = Image.new('L', size)
    ImageDraw.Draw(lips).polygon([tuple(p) for p in points[LIP_OUTLINE]], fill=255)
    return np.asarray(lips) > 0


def moustache_support(values, frame):
    """Grow from central upper-lip hair through the learned mask, preserving tips.

    A wide oval only limits growth into a connected full beard. It is not the
    output shape. Without actual upper-lip seed pixels, cheeks never seed a mask.
    """
    from scipy.ndimage import binary_propagation
    _, _, _, _, width, u, v, local = frame
    nose, lip = local[2, 1], local[0, 1]
    seeds = ((values > 0) & (np.abs(u) < .42) &
             (v >= nose - .10) & (v <= lip + .035))
    if np.count_nonzero(seeds) < max(2, round(width * width * .0003)):
        return np.zeros_like(values)
    middle = (nose + lip) / 2
    distance = np.sqrt((u / 1.25) ** 2 + ((v - middle) / max(.34, (lip - nose) * .6 + .18)) ** 2)
    envelope = np.clip((1 - distance) * width / 3, 0, 1)
    domain = (values > 0) & (envelope > 0)
    selected = binary_propagation(seeds & domain, structure=np.ones((3,3)), mask=domain)
    return np.minimum(values, np.rint(envelope * 255).astype('uint8')) * selected


def finish_mask(values, points, *, padding=0):
    """An explicit margin may grow support; lips are protected after expansion."""
    result = Image.fromarray(values.astype('uint8'))
    if padding:
        result = result.filter(ImageFilter.MaxFilter(padding * 2 + 1))
    values = np.asarray(result).copy()
    values[lip_protection(points, result.size)] = 0
    radius = max(.5, min(result.size) / 512)
    softened = Image.fromarray(values).filter(ImageFilter.GaussianBlur(radius))
    return Image.fromarray(np.minimum(values, np.asarray(softened)))


def refine_mask(mask, points, part, *, padding=0):
    """Keep learned contours; split by seeded connectivity rather than a rectangle."""
    if part not in PARTS:
        raise ValueError('Unbekannter Bartbereich.')
    validate_layout('detect', 1., padding)
    frame = mouth_frame(points, mask.size)
    points = frame[0]
    values = np.asarray(mask.convert('L')).copy()
    values[lip_protection(points, mask.size)] = 0
    if part != 'all':
        selected = moustache_support(values, frame)
        values = selected if part == 'moustache' else np.where(selected > 0, 0, values)
    return finish_mask(values, points, padding=padding)


def creation_mask(image, points, *, part='moustache', scale=1., padding=0,style=None):
    """A proposed inpainting area, even on clean skin. No beard detector involved."""
    validate_options(part, .25)
    validate_layout('create', scale, padding)
    if style not in (None,'goatee'):raise ValueError('Unbekannter geometrischer Bartstil.')
    if style=='goatee' and part!='beard-only':raise ValueError('Kinnbart benötigt den Bereich ohne Schnurrbart.')
    frame = mouth_frame(points, image.size)
    points, center, horizontal, down, width, u, v, local = frame
    nose, lip = local[2, 1], local[0, 1]
    if not .04 <= lip - nose <= 1.:
        raise ValueError('Nase und Oberlippe nicht zuverlässig getrennt erkannt; Fläche manuell zeichnen.')
    values = np.zeros((image.height, image.width), dtype='uint8')
    if part in ('all', 'moustache'):
        # Smooth paired lobes leave room for the future hair. They follow the
        # nose/lip gap and head rotation; they do not claim to predict a style.
        outline = [(0., nose + .025)]
        def curve(a, b, end):
            start = np.array(outline[-1]); a, b, end = map(np.asarray, (a,b,end))
            for t in np.linspace(0, 1, 33)[1:]:
                outline.append(tuple((1-t)**3*start+3*(1-t)**2*t*a+3*(1-t)*t*t*b+t**3*end))
        curve((-.25*scale,nose+.025),(-.57*scale,nose+.04),(-.77*scale,lip+.05))
        curve((-.85*scale,lip+.16),(-.63*scale,lip+.17),(-.46*scale,lip+.09))
        curve((-.27*scale,lip+.025),(-.12*scale,lip+.03),(0.,lip+.03))
        left = list(outline)
        outline += [(-x,y) for x,y in reversed(left[:-1])]
        pixels = center + (np.asarray(outline)[:,0,None]*horizontal +
                           np.asarray(outline)[:,1,None]*down) * width
        # Supersample just the small ROI, not an entire eight-megapixel image.
        low = np.maximum(np.floor(pixels.min(axis=0)).astype(int)-3, 0)
        high = np.minimum(np.ceil(pixels.max(axis=0)).astype(int)+4, image.size)
        if np.any(high <= low):
            raise ValueError('Bearbeitungsfläche liegt außerhalb des Bildes.')
        roi = Image.new('L', tuple((high-low)*3))
        ImageDraw.Draw(roi).polygon([tuple(p) for p in (pixels-low)*3], fill=255)
        roi = roi.resize(tuple(high-low), Image.Resampling.LANCZOS)
        values[low[1]:high[1],low[0]:high[0]] = np.asarray(roi)
        # Lanczos can ring above the outline. Keep the nose boundary protected
        # instead of turning those faint resampling pixels into edit permission.
        values[v < nose + .025] = 0
    if part in ('all', 'beard-only'):
        jaw_ids = [234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454]
        jaw = center + (points[jaw_ids] - center) * scale
        face = Image.new('L',image.size)
        ImageDraw.Draw(face).polygon([tuple(p) for p in jaw],fill=255)
        # A full beard needs cheeks AND the area immediately below the lower
        # lip. The former low, steep opening left only a narrow jaw strap.
        # The lip polygon itself stays protected in finish_mask; do not protect
        # a second large triangle of bare skin around it.
        cheek_line = local[17,1] + .02 - .95 * np.abs(u / scale) ** 1.15
        band = np.clip((v-cheek_line)*width/2,0,1)
        values = np.maximum(values,np.rint(np.asarray(face)*band).astype('uint8'))
    if style=='goatee':
        # A chin beard must not authorize cheek or upper-lip changes.
        envelope=np.clip((.65-np.abs(u/scale))*width/2,0,1)
        envelope*=np.clip((v-local[17,1]-.02)*width/2,0,1)
        values=np.minimum(values,np.rint(envelope*255).astype('uint8'))
    mask = finish_mask(values, points, padding=padding)
    if not mask.getbbox():
        raise ValueError('Keine plausible Bearbeitungsfläche. Landmarken und Bildausschnitt prüfen.')
    return mask, dict(provider='mediapipe-beard-layout', purpose='create', part=part,
        scale=float(scale), padding=padding, layout_version=2,style=style,
        pixels=int(np.count_nonzero(np.asarray(mask))),
        note='Vorgeschlagene Bearbeitungsfläche zum Hinzufügen, keine erkannte Haarmaske. '
             'Lippen ausgespart; Fläche prüfen und bei Bedarf zeichnen/radieren. '
             'Für Colab-Inpainting gedacht; reine Farbkorrektur würde hier die Haut färben.')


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
                                 f'uv pip install --python "{sys.executable}" -r src/appearance/requirements-beard.txt') from error
            model = YOLO(str(verified_weights()), task='segment')
            if model.names != {0: 'beard', 1: 'hair'}:
                raise ValueError('Unerwartete Klassen im Bart-Modell; keine Maske angewendet.')
            self.model = model
        return self.model

    def segment(self, image, points, *, part='all', confidence=.25, padding=0):
        validate_options(part, confidence)
        validate_layout('detect', 1., padding)
        points = np.asarray(points, dtype=float)
        if points.shape != (478, 2) or not np.isfinite(points).all():
            raise ValueError('Gültige MediaPipe-Landmarken erforderlich.')
        model = self._load()
        prediction = model.predict(image.convert('RGB'), device='cpu', imgsz=640,
                                   conf=float(confidence), classes=[0], retina_masks=True,
                                   max_det=20, verbose=False, save=False)[0]
        values = np.zeros((image.height, image.width), dtype='uint8')
        scores = []
        frame=mouth_frame(points,image.size)
        below_nose=frame[6]>=frame[7][2,1]-.12
        rejected_locations=0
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
                # The learned class can label HEAD HAIR as beard (05797).
                # Keep weak lower-face beards, but never accept an instance
                # almost entirely above the nose. Do not cut actual contours.
                if np.count_nonzero(support&below_nose)<max(1,support.sum()*.20):
                    rejected_locations+=1
                    continue
                values[support] = 255
                scores.append(round(float(score), 4))
        mask = refine_mask(Image.fromarray(values), points, part, padding=padding)
        if not mask.getbbox():
            if rejected_locations:
                raise ValueError('Kein Bart an plausibler Gesichtsposition erkannt. Das Modell markierte vorwiegend '
                    'Flächen oberhalb der Nase. Maske bei Bedarf manuell zeichnen; Schwellenwertsenkung behebt dies nicht.')
            raise ValueError('Kein Bart im gewählten Bereich sicher erkannt. Erkennungsschwelle ggf. senken '
                             'oder Maske einzeichnen; es wird keine Ersatzfläche erfunden.')
        return mask, dict(provider='yolov8l-beard-hair', model_revision=REVISION,
            weights_sha256=MODEL_SHA256, classes=['beard'], part=part,
            purpose='detect', padding=padding, selection_version=2,
            confidence_threshold=float(confidence), detection_confidences=scores,
            rejected_anatomical_instances=rejected_locations,
            confidence_status='plausible' if max(scores,default=0)>=REVIEW_SCORE else 'uncertain',
            review_required=True,
            pixels=int(np.count_nonzero(np.asarray(mask))), device='cpu',
            note=('Unsicherer Bartvorschlag: kein Nachweis vorhandener Haare. ' if max(scores,default=0)<REVIEW_SCORE else
                  'Plausibler Bartvorschlag, trotzdem visuell prüfen. ')+
                 'Vor Bearbeitung ist eine ausdrückliche Maskenprüfung erforderlich. '
                 'Gelernte Bartklasse; Lippen ausgespart. Schnurrbart aus zusammenhängenden '
                 'Haarflächen über der Oberlippe ausgewählt, keine eigene Modellklasse. '
                 'Randzugabe erweitert die Maske ausdrücklich; Kontur prüfen und ggf. korrigieren.')


if __name__ == '__main__':
    print('Bart-Gewichte bereit:', verified_weights())
