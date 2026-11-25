"""Persistent, image-free diagnostics and a direct notebook test path."""
from datetime import datetime, timezone
import importlib.metadata
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

LABELS = dict(llm='Textverständnis / LLM', validate='JSON-Validierung',
    landmarks_start='MediaPipe starten', landmarks_detect='Gesichtsmerkmale erkennen',
    landmarks_map='Landmarken vorbereiten', warp='Warping und Bilddateien speichern',
    save='Anweisung speichern', done='Abgeschlossen', error='Fehler', interrupted='Unterbrochen')


def error_details(error, source):
    return dict(source=source, type=type(error).__name__, message=str(error),
                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))


class DiagnosticLog:
    def __init__(self, workspace):
        self.folder = Path(workspace)/'diagnostics'/uuid4().hex
        self.path = self.folder/'events.jsonl'
        self.lock = threading.RLock()
        self.last_write_error = None

    def emit(self, event, **data):
        # A logging failure must not replace the actual model/warping error.
        try:
            with self.lock:
                self.folder.mkdir(parents=True, exist_ok=True)
                item = dict(utc=datetime.now(timezone.utc).isoformat(),
                            monotonic=time.perf_counter(), event=event, **data)
                with self.path.open('a', encoding='utf-8') as output:
                    output.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+'\n')
        except (OSError, TypeError, ValueError) as error:
            self.last_write_error = str(error)


def snapshot(session, editor=None):
    """Do not acquire the processing lock: diagnostics must work during inference."""
    threads = []
    for ident, frame in sys._current_frames().items():
        stack = traceback.extract_stack(frame)
        if any('edit_demo' in item.filename and item.name in ('apply', '_apply', 'run_direct') for item in stack):
            threads.append(dict(thread_id=ident, stack=[dict(file=item.filename,
                function=item.name, line=item.lineno) for item in stack[-16:]]))
    task = getattr(editor, 'task', None)
    task_info = None
    if task is not None:
        task_info = dict(done=task.done(), cancelled=task.cancelled())
        if task.done() and not task.cancelled():
            error = task.exception()
            task_info['error'] = None if error is None else error_details(error, 'asyncio_task')
        task_info['stack'] = [dict(file=f.f_code.co_filename, function=f.f_code.co_name,
                                  line=f.f_lineno) for f in task.get_stack()]
    versions = {}
    for name in ('torch', 'transformers', 'bitsandbytes', 'mediapipe', 'ipywidgets', 'numpy', 'pillow'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        packages=versions, model=getattr(session.engine, 'metadata', {}),
        prompt_version=session.prompt_version, bundle_sha256=session.bundle_sha256,
        image_size=None if session.original is None else list(session.original.size),
        conversation=session.dialogue_status() if hasattr(session,'dialogue_status') else None,
        progress=dict(session.progress), landmark_features=sorted(session._recipes or {}),
        landmark_failures=session._failures, last_response=session.last_response,
        last_edit=session.last_edit, last_error=session.last_error, threads=threads,
        ui=None if editor is None else dict(busy=editor.busy, closed=editor.closed,
            result_preview_bytes=len(editor.result_view.value),
            result_preview_display=editor.result_view.layout.display,
            message=editor.message.value, last_error=getattr(editor, 'last_error', None), task=task_info),
        result_file=result_file_status(session),
        log_write_error=session.diagnostics.last_write_error)


def result_file_status(session):
    """Verify disk artifacts independently of a successful UI callback."""
    if session.last_edit is None:
        return None
    from PIL import Image, ImageChops
    import hashlib
    path = Path(session.last_edit['result'])
    info = dict(path=str(path), exists=path.is_file())
    try:
        content = path.read_bytes()
        info.update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        with Image.open(BytesIO(content)) as opened:
            image = opened.convert('RGB')
            info.update(size=list(image.size), format=opened.format, readable=True)
            if session.original is not None and image.size == session.original.size:
                difference = ImageChops.difference(session.original.convert('RGB'), image)
                info['changed_bbox'] = difference.getbbox()
                info['pixels_differ'] = info['changed_bbox'] is not None
    except (OSError, ValueError) as error:
        info.update(readable=False, error=str(error))
    return info


def diagnostic_archive(session, editor=None):
    report = snapshot(session, editor)
    log = session.diagnostics
    with log.lock:
        log.emit('diagnostic_export')
        log.folder.mkdir(parents=True, exist_ok=True)
        status_path = log.folder/'status.json'
        status_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        archive_path = log.folder.parent/('edit_demo_diagnostics_'+log.folder.name+'.zip')
        with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
            archive.write(status_path, status_path.name)
            if log.path.is_file():
                archive.write(log.path, log.path.name)
    return archive_path


def show_saved_result(session):
    """Explicit PNG MIME output works without PIL's rich-display registration."""
    from IPython.display import Image as DisplayImage, display
    from PIL import Image, ImageOps
    info = result_file_status(session)
    print('Gespeicherte Ergebnisdatei:', json.dumps(info, ensure_ascii=False), flush=True)
    if info is None:
        print('Es gibt noch kein erfolgreiches Ergebnis.', flush=True)
        return
    if not info.get('readable'):
        raise ValueError('Die Ergebnisdatei kann nicht gelesen werden: '+str(info))
    with Image.open(info['path']) as image:
        preview = ImageOps.contain(image.convert('RGB'), (960, 960))
        output = BytesIO()
        preview.save(output, format='PNG')
    display(DisplayImage(data=output.getvalue(), format='png'))
    session.diagnostics.emit('native_display_sent', result_file=info)


def run_direct(session, text):
    """Run in the ordinary cell thread and display native notebook output."""
    previous = session.phase_callback
    started = time.perf_counter()

    def report_phase(phase):
        print(f'[{time.perf_counter()-started:6.1f}s] {LABELS.get(phase, phase)}', flush=True)

    session.phase_callback = report_phase
    try:
        outcome = session.apply(text)
        print(outcome['message'], flush=True)
        print('Laufzeiten:', json.dumps(outcome.get('timings',{}), ensure_ascii=False), flush=True)
        if outcome['status'] == 'edited':
            print('Ergebnis:', outcome['result'], flush=True)
            show_saved_result(session)
        return outcome
    except Exception as error:
        session.record_error(error, 'direct_cell')
        print('FEHLER IM DIREKTTEST:', type(error).__name__, str(error), flush=True)
        traceback.print_exc(file=sys.stdout)
        print('Diagnose-ZIP:', diagnostic_archive(session), flush=True)
        return None
    finally:
        session.phase_callback = previous
