"""Reusable helpers for facial segmentation of a single image."""

from pathlib import Path

import facer
import torch
import numpy as np
from PIL import Image, ImageOps


FEATURE_NAMES_DE = {
    'background': 'Hintergrund', 'bg': 'Hintergrund', 'face': 'Gesicht',
    'skin': 'Haut', 'nose': 'Nase', 'rr': 'Rechtes Ohr', 'lr': 'Linkes Ohr',
    'rb': 'Rechte Augenbraue', 'lb': 'Linke Augenbraue',
    're': 'Rechtes Auge', 'le': 'Linkes Auge', 'imouth': 'Mundinnenraum',
    'llip': 'Unterlippe', 'ulip': 'Oberlippe', 'hair': 'Haare',
    'eyeg': 'Brille', 'earr': 'Ohrringe', 'neck_l': 'Halskette',
    'neck': 'Hals', 'cloth': 'Kleidung', 'hat': 'Hut',
}


def get_feature_names(parser):
    """Return class IDs and German display names without changing model IDs."""
    return {i: FEATURE_NAMES_DE.get(name, name)
            for i, name in enumerate(parser.label_names)}


def _image_tensor(image):
    """Normalize a path, PIL image or HWC uint8 array to RGB BCHW."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return _image_tensor(opened)
    if isinstance(image, Image.Image):
        image = np.array(ImageOps.exif_transpose(image).convert('RGB'))
    if not isinstance(image, np.ndarray):
        raise TypeError('Erwartet: Bildpfad, PIL-Bild oder NumPy-Array (RGB).')
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('NumPy-Bilder müssen uint8 im Format H x W x 3 (RGB) sein.')
    if not image.shape[0] or not image.shape[1]:
        raise ValueError('Das Bild darf nicht leer sein.')
    return torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0)


class FaceSegmenter:
    """Reusable GUI/service entry point. Models load once per instance.

    Construction may download model weights. Run construction and inference in
    a GUI worker. Methods do not open windows, print or save files.
    """

    def __init__(self, device=None):
        self.detector, self.parser = load_segmentation_models(device)

    @property
    def feature_names(self):
        return get_feature_names(self.parser)

    def segment(self, image, *, require_single=False, face_landmarks=None):
        return get_segmentation_mask(image, self.detector, self.parser, require_single=require_single,
            face_landmarks=face_landmarks)

    def segment_with_confidence(self, image, *, require_single=True, face_landmarks=None):
        return get_segmentation_mask(image, self.detector, self.parser,
            require_single=require_single, return_confidence=True,face_landmarks=face_landmarks)

    def feature_mask(self, image, features):
        return get_feature_mask(self.segment(image), self.parser, features)


def get_feature_mask(labels, parser, features):
    """Select one or several German names or model keys; return CPU uint8 0/1.

    Accepts an existing label map to avoid repeated inference on GUI selections.
    """
    if isinstance(features, str):
        features = [features]
    lookup = {name.casefold(): i for i, name in enumerate(parser.label_names)}
    lookup.update({name.casefold(): i for i, name in get_feature_names(parser).items()})
    ids = []
    for feature in features:
        if not isinstance(feature, str) or feature.casefold() not in lookup:
            raise ValueError(f'Unbekanntes Merkmal: {feature!r}')
        ids.append(lookup[feature.casefold()])
    if not ids:
        raise ValueError('Mindestens ein Merkmal auswählen.')
    labels = labels.detach().cpu()
    return torch.isin(labels, torch.tensor(ids)).to(torch.uint8)


def load_segmentation_models(device=None):
    """Return the detector and parser on the requested or available device."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    detector = facer.face_detector('retinaface/mobilenet', device=device)
    parser = facer.face_parser('farl/celebm/448', device=device)
    detector.eval()
    parser.eval()
    return detector, parser


def match_landmark_face(faces, points):
    """Match RetinaFace's five learned anchors to an independently selected mesh.

    A second false detection on the SAME face must not look like a second
    person. Never choose by size or score alone; ambiguous matches still fail.
    """
    p=np.asarray(points,dtype=float)
    if p.shape!=(478,2) or not np.isfinite(p).all():raise ValueError('478 gültige Referenzlandmarken erforderlich.')
    eyes=p[[468,473]];eyes=eyes[np.argsort(eyes[:,0])]
    mouth=p[[61,291]];mouth=mouth[np.argsort(mouth[:,0])]
    reference=np.vstack([eyes,p[[1]],mouth])
    distance=float(np.linalg.norm(eyes[1]-eyes[0]))
    anchors=faces.get('points')
    if distance<4 or anchors is None or anchors.shape!=(len(faces['rects']),5,2):
        raise ValueError('Keine passenden Fünfpunkt-Gesichtsanker; Segmentierung nicht automatisch zuordnen.')
    errors=np.linalg.norm(anchors.detach().cpu().numpy()-reference,axis=2).mean(axis=1)/distance
    order=np.argsort(errors)
    if not len(order) or errors[order[0]]>.3 or (len(order)>1 and errors[order[1]]-errors[order[0]]<.1):
        raise ValueError('Gesichtssegmentierung lässt sich dem erkannten Gesicht nicht eindeutig zuordnen. Anderen Ausschnitt wählen oder Maske zeichnen.')
    index=int(order[0]);count=len(faces['rects'])
    return {key:value[index:index+1] if isinstance(value,torch.Tensor) and value.ndim and len(value)==count else value
            for key,value in faces.items()}


@torch.inference_mode()
def get_segmentation_mask(image_path, detector, parser, *, require_single=False, return_confidence=False,face_landmarks=None):
    """Return a CPU int64 tensor [height, width] of parser class IDs.

    Zero denotes background, including when no face is detected. Foreground
    regions of multiple faces are combined; later faces win where they overlap.
    Class IDs follow the order of ``parser.label_names``.
    """
    device = next(detector.parameters()).device
    image = _image_tensor(image_path).to(device=device)
    mask = torch.zeros(image.shape[-2:], dtype=torch.long, device=device)
    confidence = torch.zeros(image.shape[-2:], dtype=torch.float32, device=device) if return_confidence else None
    faces = detector(image)
    if require_single and face_landmarks is not None:
        faces=match_landmark_face(faces,face_landmarks)
    if require_single and len(faces['rects']) != 1:
        raise ValueError('Für diese Bearbeitung genau ein gut sichtbares Gesicht auswählen.')
    if len(faces['rects']) > 0:
        faces = parser(image, faces)
        logits=faces['seg']['logits']
        labels=logits.argmax(dim=1)
        probabilities=logits.softmax(dim=1).amax(dim=1) if return_confidence else None
        for index,face_mask in enumerate(labels):
            mask = torch.where(face_mask != 0, face_mask, mask)
            if return_confidence:
                confidence=torch.where(face_mask != 0,probabilities[index],confidence)
    if return_confidence:return mask.cpu(),confidence.cpu()
    return mask.cpu()


def save_segmentation_mask(mask, output_path):
    """Save the tensor to a .pt file without printing it; return the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mask, output_path)
    return output_path
