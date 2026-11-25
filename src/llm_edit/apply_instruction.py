"""Execute an imported decision with explicit or automatically detected landmarks."""
import os
from pathlib import Path
import subprocess
import tempfile

from .interpreter import validate_decision
from .runner import execute

ROOT = Path(__file__).resolve().parents[2]


def apply_instruction(request, image_path=None, annotations=(), *, output=None):
    decision = validate_decision(request.decision)
    if decision['status'] != 'edit':
        return execute(decision, image_path, [], text=request.text, model=request.model)
    if image_path is None:
        raise ValueError('Für die Bildbearbeitung ist --image erforderlich.')
    image = Path(image_path).resolve()
    if not image.is_file():
        raise ValueError('Eingabebild nicht gefunden: '+str(image))
    if request.reference_sha256:
        from PIL import Image, ImageOps
        from src.warping.common.editor import fingerprint
        with Image.open(image) as opened:
            if fingerprint(ImageOps.exif_transpose(opened).convert('RGB'))!=request.reference_sha256:
                raise ValueError('Diese Anweisung gehört zu einem anderen Bearbeitungsstand. Das zugehörige original.png aus dem Schritt verwenden.')
    if annotations:
        return execute(decision, image, annotations, output=output, text=request.text, model=request.model)
    from src.landmarks.mapping import FEATURES, UNSUPPORTED
    feature = decision['instruction']['region']
    if feature not in FEATURES:
        raise ValueError(UNSUPPORTED.get(feature, 'Keine automatische Landmarkenerkennung verfügbar.')
                         +' Für dieses Merkmal eine bildgebundene --edit-Datei angeben.')
    environment = ROOT/'src'/'landmarks'/'.venv'
    python = environment/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        raise ValueError('Landmarkenumgebung fehlt. Einrichten mit: python -m src.landmarks.setup')
    with tempfile.TemporaryDirectory(prefix='llm-landmarks-') as temporary:
        try:
            detected = subprocess.run([str(python), '-m', 'src.landmarks.cli',
                '--image', str(image), '--features', feature, '--output', temporary],
                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=180)
        except subprocess.TimeoutExpired as error:
            raise ValueError('Landmarkenerkennung nach 180 Sekunden abgebrochen; kein Bild bearbeitet.') from error
        if detected.returncode:
            details = detected.stderr.strip().splitlines()
            raise ValueError('Automatische Landmarkenerkennung fehlgeschlagen: '
                             +(details[-1] if details else 'Kein gültiges Gesicht erkannt.'))
        recipes = list(Path(temporary).glob(f'**/{feature}/edit.json'))
        if len(recipes) != 1:
            raise ValueError('Keine gültigen Landmarken für das gewünschte Merkmal erkannt. '
                             'Landmarken manuell prüfen und mit --edit übergeben.')
        # The normal runner still verifies image fingerprint, geometry and sides.
        # Its saved edit.json retains the points after this temporary export is removed.
        return execute(decision, image, recipes, output=output, text=request.text, model=request.model)
