"""Bounded CPU workers and a small IPC protocol; one owner writes the manifest."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[2]
WORKER_RUNTIME_VERSION='resilient-workers-v1'


class WorkerTransportError(RuntimeError):
    """No trustworthy response; retry only in a fresh process, never reject a face."""


def worker_settings(requested, *, semantic=False):
    from src.integrated_prototype.resources import available_ram
    cpu=max(1,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1)
    free=available_ram()
    # Planning allowance, not a measured per-process guarantee. Leave space for
    # Colab, the parent and Drive; do not launch 50 model copies on 12 GB RAM.
    ram_limit=max(1,int((free-1024**3)//1024**3)) if free is not None else 2
    safe=min(16,cpu*2,ram_limit)
    if requested=='auto':workers=min(4,cpu,safe)
    elif type(requested) is int and 1<=requested<=16:workers=min(requested,safe)
    else:raise ValueError('workers muss auto oder eine ganze Zahl von 1 bis 16 sein.')
    if semantic:workers=1  # FACER is much larger than the basic landmark model.
    return dict(requested=requested,workers=workers,cpu_count=cpu,available_ram_bytes=free,
                semantic_serial=bool(semantic),worker_threads=1)


def image_paths(root,extensions):
    """Use DirEntry metadata instead of repeated stat/resolve for every path."""
    found=[]
    pending=[root]
    while pending:
        directory=pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if getattr(entry,'is_junction',lambda:False)():continue
                if entry.is_dir(follow_symlinks=False):pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in extensions:
                    found.append(Path(entry.path))
    return sorted(found)


class LandmarkWorker:
    def __init__(self,hand_model=None):
        import importlib.util
        from src.integrated_prototype.resources import require_ram
        require_ram(512*1024**2,'CPU-Bildfilter')
        self.hand_model=hand_model
        self._close_lock=threading.Lock();self._closed=False
        python=Path(sys.executable) if importlib.util.find_spec('mediapipe') else (
            ROOT/'src/landmarks/.venv'/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
        if not python.is_file():raise ValueError('MediaPipe-Umgebung fehlt: python -m src.landmarks.setup')
        self.log=ROOT/'.cache/quality-workers'/(uuid4().hex+'.log')
        self.log.parent.mkdir(parents=True,exist_ok=True)
        self.stderr=self.log.open('a',encoding='utf-8')
        env=dict(os.environ)
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
                    'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):env[key]='1'
        try:
            self.process=subprocess.Popen([str(python),'-u','-m','src.data_pipeline.worker'],cwd=ROOT,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,
                text=True,encoding='utf-8',env=env)
        except BaseException:
            self.stderr.close();raise
        self.replies=queue.Queue()
        self.reader=threading.Thread(target=self._read,daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:self.replies.put(line)
        except (OSError,ValueError):pass  # forced shutdown may close the pipe
        finally:self.replies.put(None)

    def _failure(self,message,payload):
        try:
            with self.log.open('rb') as stream:
                stream.seek(max(0,self.log.stat().st_size-4000))
                tail=stream.read(4000).decode('utf-8',errors='replace')[-1600:]
        except OSError:tail='Log nicht lesbar.'
        return WorkerTransportError(f'{message} Bild: {payload.get("path")}. '
            f'Prozesscode: {self.process.poll()}. Log: {self.log}\nLetzte Logmeldungen:\n{tail}')

    def request(self,payload):
        if self.process.poll() is not None:raise self._failure('Filterprozess beendet.',payload)
        try:
            self.stderr.write('Anfrage: '+str(payload.get('path'))+'\n');self.stderr.flush()
            self.process.stdin.write(json.dumps(payload)+'\n');self.process.stdin.flush()
        except (OSError,ValueError) as error:raise self._failure('Filterprozess nicht erreichbar.',payload) from error
        try:line=self.replies.get(timeout=180)
        except queue.Empty as error:raise self._failure('Filterprozess antwortet seit 180 Sekunden nicht.',payload) from error
        if line is None:raise self._failure('Filterprozess beendet.',payload)
        try:
            result=json.loads(line)
            if not isinstance(result,dict):raise ValueError('Antwort ist kein Objekt.')
        except (ValueError,TypeError) as error:raise self._failure('Ungültige Filterprozess-Antwort.',payload) from error
        if result.get('infrastructure_error'):
            raise RuntimeError('Filterprozess fehlgeschlagen; keine Bildentscheidung: '+result['infrastructure_error']+
                               f' | Bild: {payload.get("path")} | Log: {self.log}')
        return result

    def __call__(self,path):
        return self.request(dict(path=str(path),hand_model=self.hand_model))

    def filter(self,path,config,version,previous,semantic_weights):
        return self.request(dict(operation='filter',path=str(path),hand_model=self.hand_model,
            config=config,version=version,previous=previous,semantic_weights=semantic_weights))

    def close(self,*,force=False):
        with self._close_lock:
            if self._closed:return
            self._closed=True
            if force and self.process.poll() is None:self.process.terminate()
            try:self.process.stdin.close()
            except (OSError,ValueError):pass
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=5)
            self.reader.join(timeout=2)
            self.process.stdout.close();self.stderr.close()


class WorkerFleet:
    def __init__(self,workers,config,version,semantic_weights,detector=None):
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='ffhq-filter')
        self.config,self.version,self.semantic_weights=config,version,semantic_weights
        self.detector=detector
        self.local=threading.local();self.processes=[];self.lock=threading.Lock()
        self.closing=False
        self.semantic=None
        if config['segment_occlusions']:
            from .occlusion import SemanticOcclusions
            self.semantic=SemanticOcclusions(identity=semantic_weights)

    def _worker(self):
        if getattr(self.local,'worker',None) is None:
            with self.lock:
                if self.closing:raise RuntimeError('Filterlauf wurde abgebrochen.')
                self.local.worker=LandmarkWorker(self.config['hand_model'])
                self.processes.append(self.local.worker)
        return self.local.worker

    def _filter(self,path,previous):
        if self.detector is not None:
            from .processing import inspect_file
            return inspect_file(path,self.config,self.version,previous,
                lambda image,path:self.detector(path),self.semantic)
        for attempt in range(2):
            worker=self._worker()
            try:
                if self.semantic is not None:
                    # Keep optional FACER in the application's environment.
                    from .processing import inspect_file
                    return inspect_file(path,self.config,self.version,previous,
                        lambda image,path:worker(path),self.semantic)
                return worker.filter(path,self.config,self.version,previous,self.semantic_weights)
            except WorkerTransportError as error:
                # Never reuse a timed-out pipe: a late response could otherwise
                # be assigned to a different image. Other workers keep running.
                worker.close(force=True)
                with self.lock:
                    if worker in self.processes:self.processes.remove(worker)
                    self.local.worker=None
                    closing=self.closing
                if closing:raise RuntimeError('Filterlauf wurde abgebrochen.') from error
                if attempt:
                    raise WorkerTransportError(f'Filterprozess auch nach einmaligem Neustart fehlgeschlagen. '
                        f'Keine Bildentscheidung für {path}. Gespeicherte Ergebnisse bleiben erhalten; '
                        f'mit denselben Pfaden fortsetzen, ggf. FILTER_WORKERS=1 verwenden.\n{error}') from error
                print(f'Filterprozess wird einmal neu gestartet; dasselbe Bild wird erneut geprüft: {path}\n{error}',
                      file=sys.stderr,flush=True)

    def submit(self,path,previous):return self.executor.submit(self._filter,path,previous)

    def close(self,*,force=False):
        # Stop queued tasks before closing workers; take the same lock as lazy
        # initialization so interruption cannot leave an untracked model process.
        self.executor.shutdown(wait=False,cancel_futures=True)
        if force:
            with self.lock:
                self.closing=True
                for worker in self.processes:worker.close(force=True)
        self.executor.shutdown(wait=True,cancel_futures=True)
        if not force:
            for worker in self.processes:worker.close()
