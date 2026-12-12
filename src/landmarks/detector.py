"""CPU MediaPipe Tasks detector; return pixels in the EXIF-corrected original."""
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from .model import MODEL_PATH, model_info


def load_image(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert('RGB')


class FaceLandmarkDetector:
    def __init__(self, model_path=MODEL_PATH):
        import mediapipe as mp
        self.mp = mp
        self.model = model_info(model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes(),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=10,
            min_face_detection_confidence=.5, min_face_presence_confidence=.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, image, face_index=None):
        rgb = np.ascontiguousarray(image.convert('RGB'), dtype=np.uint8)
        result = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        faces = result.face_landmarks
        if not faces:
            raise ValueError('Kein Gesicht erkannt. Ein gut sichtbares Gesicht auswählen.')
        if face_index is None:
            if len(faces) != 1:
                raise ValueError(f'{len(faces)} Gesichter erkannt. Mit --face-index gezielt eines auswählen (ab 0).')
            face_index = 0
        if isinstance(face_index, bool) or not isinstance(face_index, int) or not 0 <= face_index < len(faces):
            raise ValueError(f'face-index muss zwischen 0 und {len(faces)-1} liegen.')
        xyz = np.array([[p.x,p.y,p.z] for p in faces[face_index]], dtype=float)
        if xyz.shape != (478,3) or not np.isfinite(xyz).all():
            raise ValueError('Erwartet: 478 endliche MediaPipe-Landmarken einschließlich Iris.')
        return {'normalized_xyz': xyz.tolist(),
                'blendshapes': ({value.category_name:float(value.score) for value in result.face_blendshapes[face_index]}
                    if getattr(result,'face_blendshapes',None) else None),
                'facial_transformation_matrix': (np.asarray(result.facial_transformation_matrixes[face_index]).tolist()
                    if getattr(result,'facial_transformation_matrixes',None) else None),
                'pixel_xy': (xyz[:,:2]*np.array(image.size)).tolist(),
                'face_index': face_index, 'detected_faces': len(faces),
                'image_size': list(image.size), 'model': self.model,
                'mediapipe_version': self.mp.__version__}

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
