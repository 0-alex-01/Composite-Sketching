"""Find user-provided MaskGAN weights without scanning every FFHQ image on Drive."""
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

RELATIVE_PATHS=(
    'latest_net_G.pth','upload/latest_net_G.pth','weights/latest_net_G.pth',
    'weights/maskgan/latest_net_G.pth',
    'data/maskgan/checkpoints/label2face_512p/latest_net_G.pth',
    'maskgan/checkpoints/label2face_512p/latest_net_G.pth',
    'checkpoints/label2face_512p/latest_net_G.pth',
    'maskgan_checkpoints.zip','weights/maskgan_checkpoints.zip',
    'data/maskgan/checkpoints/maskgan_checkpoints.zip',
    'maskgan/checkpoints/maskgan_checkpoints.zip',
)


def resolve_maskgan_checkpoint(checkpoint=None,*,roots=(),cache_dir):
    cache=Path(cache_dir).expanduser()
    if checkpoint:
        selected=Path(checkpoint).expanduser()
        if not selected.is_file():raise FileNotFoundError('MaskGAN-Datei fehlt: '+str(selected))
    else:
        candidates=set()
        for root in (cache,*map(Path,roots)):
            if not root.is_dir():continue
            candidates.update((root/name).resolve() for name in RELATIVE_PATHS if (root/name).is_file())
        # Extracted ZIP caches are at most one directory below the local cache.
        if cache.is_dir():candidates.update(p.resolve() for p in cache.glob('*/latest_net_G.pth'))
        weights=sorted(p for p in candidates if p.suffix.lower()=='.pth')
        choices=weights or sorted(candidates)
        if not choices:raise FileNotFoundError(
            'Keine MaskGAN-Gewichte in den üblichen Projekt-/Cachepfaden gefunden. '
            'Die vorhandene lokale Datei data/maskgan/checkpoints/label2face_512p/latest_net_G.pth '
            'oder maskgan_checkpoints.zip in der folgenden Colab-Dateiauswahl auswählen; '
            'alternativ MASKGAN_CHECKPOINT auf den tatsächlichen Drive-Pfad setzen.')
        if len(choices)>1:raise ValueError('Mehrere MaskGAN-Dateien gefunden; MASKGAN_CHECKPOINT eindeutig setzen:\n'+'\n'.join(map(str,choices)))
        selected=choices[0]
    if selected.suffix.lower()=='.pth':return selected.resolve()
    if selected.suffix.lower()!='.zip':raise ValueError('MaskGAN benötigt eine .pth-Datei oder das originale Checkpoint-ZIP.')
    with selected.open('rb') as stream:identity=hashlib.file_digest(stream,'sha256').hexdigest()
    destination=cache/identity[:16]/'latest_net_G.pth'
    if destination.is_file():return destination.resolve()
    with ZipFile(selected) as archive:
        members=[n for n in archive.namelist() if n=='latest_net_G.pth' or n.endswith('/latest_net_G.pth')]
        if len(members)!=1:raise ValueError('Das ZIP muss genau einen latest_net_G.pth-Checkpoint enthalten.')
        destination.parent.mkdir(parents=True,exist_ok=True)
        # Copy a single selected file; never extract archive-controlled paths or code.
        with TemporaryDirectory(dir=destination.parent) as temporary:
            target=Path(temporary)/'checkpoint.pth'
            with archive.open(members[0]) as source,target.open('xb') as output:shutil.copyfileobj(source,output)
            target.replace(destination)
    return destination.resolve()
