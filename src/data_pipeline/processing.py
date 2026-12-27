"""One read per changed image; shared by isolated workers and injected detectors."""
import hashlib
from io import BytesIO
import time

from PIL import Image
from src.face_retrieval.dataset import read_rgb
from .quality import assess


def inspect_file(path, config, version, previous, detect, semantic=None):
    started=time.perf_counter()
    stat=path.stat()
    # Read once: the digest and the decoded pixels must refer to the same bytes.
    data=path.read_bytes()
    after=path.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError('Bild während der Prüfung geändert; Import erneut starten: '+str(path))
    fingerprint=hashlib.sha256(data).hexdigest()
    timing=dict(read_hash_seconds=time.perf_counter()-started)
    if previous and previous.get('filter_version')==version and previous.get('sha256')==fingerprint:
        return dict(record=dict(previous,mtime_ns=stat.st_mtime_ns,bytes=stat.st_size),
                    kind='metadata_only',timing=timing)
    record=dict(sha256=fingerprint,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,filter_version=version)
    try:
        started=time.perf_counter()
        image=read_rgb(BytesIO(data))
        timing['decode_seconds']=time.perf_counter()-started
        started=time.perf_counter()
        detection=detect(image,path)
        timing['detection_seconds']=time.perf_counter()-started
        if semantic is not None and not detection.get('error'):
            detection.setdefault('occlusions',{})['semantic']=semantic(image,detection)
        started=time.perf_counter()
        record.update(size=list(image.size),**assess(image,detection,config))
        timing['assessment_seconds']=time.perf_counter()-started
        # Metrics suffice for filtering/retrieval. Avoid tens of millions of raw
        # landmark coordinates in SQLite; UI edits detect the selected image anew.
        record.pop('landmarks',None)
    except (OSError,ValueError,Image.DecompressionBombError) as error:
        record.update(status='rejected',reasons=['unreadable_image'],preferences=[],error=str(error),size=None)
    return dict(record=record,kind='filtered',timing=timing)
