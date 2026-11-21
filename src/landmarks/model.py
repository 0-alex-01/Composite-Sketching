"""Explicit model provisioning; inference never downloads weights implicitly."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(__file__).resolve().parent/'models'/'face_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')
MODEL_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'


def model_info(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('MediaPipe-Modell fehlt. Zuerst: python -m src.landmarks.setup')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.resolve() == MODEL_PATH.resolve() and digest != MODEL_SHA256:
        raise ValueError('Die Prüfsumme des offiziellen MediaPipe-Modells stimmt nicht.')
    return {'path': str(path.resolve()), 'sha256': digest}


def download_model():
    if MODEL_PATH.is_file():
        info = model_info()
        write_manifest(info)
        return info
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(MODEL_URL, timeout=90) as response:
        data = response.read(20*1024*1024+1)
    if not 1024*1024 < len(data) <= 20*1024*1024 or not is_zipfile(BytesIO(data)):
        raise ValueError('Unerwartetes MediaPipe-Modellformat oder unerwartete Dateigröße.')
    with ZipFile(BytesIO(data)) as bundle:
        if 'face_landmarks_detector.tflite' not in bundle.namelist() or bundle.testzip() is not None:
            raise ValueError('MediaPipe-Bundle enthält kein gültiges Gesichtslandmarken-Modell.')
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('Die Prüfsumme des heruntergeladenen Modells stimmt nicht.')
    temporary = MODEL_PATH.with_suffix('.download')
    temporary.write_bytes(data)
    temporary.replace(MODEL_PATH)
    info = dict(model_info(), url=MODEL_URL, model_version='float16/1')
    write_manifest(info)
    return info


def write_manifest(info):
    manifest = dict(filename=MODEL_PATH.name,sha256=info['sha256'],url=MODEL_URL,model_version='float16/1')
    MODEL_PATH.with_suffix('.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__ == '__main__':
    print(json.dumps(download_model(), indent=2))
