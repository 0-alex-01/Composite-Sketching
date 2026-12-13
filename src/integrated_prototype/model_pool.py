"""Serialized model leases with optional persistent residency for preloaded models."""
from contextlib import contextmanager
import gc
import sys
import threading
import time


def reclaim():
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def dispose(model):
    # Moving a quantized model to CPU is neither universally supported nor
    # affordable. Drop all owning references instead, including offload hooks.
    pipeline = getattr(model, 'pipeline', None)
    if pipeline is not None:
        cleanup = getattr(pipeline, 'remove_all_hooks', None)
        if cleanup is not None:
            cleanup()
        model.pipeline = None
    for attribute in ('model', 'tokenizer', 'tokenizer_data'):
        if hasattr(model, attribute):
            setattr(model, attribute, None)


class ModelPool:
    def __init__(self, *, retain=False):
        self.lock = threading.RLock()
        self.name = None
        self.model = None
        self.events = []
        self.retain = retain
        self.resident = {}

    def is_loaded(self,name):
        return name in self.resident or self.name==name

    def _release(self):
        if self.model is not None:
            name, model = self.name, self.model
            self.name = self.model = None
            self.resident.pop(name,None)
            dispose(model)
            del model
            reclaim()
            self.events.append(dict(event='released', model=name, time=time.time()))

    @contextmanager
    def lease(self, name, factory):
        with self.lock:
            if self.name != name:
                if self.retain and self.model is not None:
                    self.resident[self.name]=self.model
                    self.name=self.model=None
                else:self._release()
                try:
                    reused=name in self.resident
                    model = self.resident[name] if reused else factory()
                except Exception:
                    reclaim()
                    raise
                self.name, self.model = name, model
                self.events.append(dict(event='reused' if reused else 'loaded', model=name, time=time.time()))
            yield self.model

    def close(self):
        with self.lock:
            self._release()
            for name in list(self.resident):
                self.name,self.model=name,self.resident.pop(name)
                self._release()

    def release(self,name):
        with self.lock:
            if self.name==name:self._release()
            elif name in self.resident:
                model=self.resident.pop(name);dispose(model);del model;reclaim()
                self.events.append(dict(event='released',model=name,time=time.time()))


class ManagedActions:
    def __init__(self, pool, *, allow_download=False, model_profile='qwen3-14b'):
        from src.face_actions.prepare_colab import build_payload
        self.pool = pool
        self.payload = dict(build_payload(), allow_model_download=allow_download,model_profile=model_profile)

    @property
    def metadata(self):
        from src.llm_edit.colab_runtime import MODEL_PROFILES
        profile=MODEL_PROFILES[self.payload['model_profile']]
        return dict(model=profile['model'], model_revision=profile['revision'],
                    residency='resident' if self.pool.retain else 'exclusive-lazy', loaded=self.pool.is_loaded('qwen:'+self.payload['model_profile']),
                    prompt_version=self.payload['prompt_version'])

    def interpret(self, text):
        from src.face_actions.runtime import load_engine
        with self.pool.lease('qwen:'+self.payload['model_profile'], lambda: load_engine(self.payload)) as engine:
            decision, details = engine.interpret(text)
            return decision, dict(details,model_metadata=dict(engine.metadata),model_residency='resident' if self.pool.retain else 'exclusive-lazy')

    def preload(self):
        from src.face_actions.runtime import load_engine
        with self.pool.lease('qwen:'+self.payload['model_profile'],lambda:load_engine(self.payload)):
            pass


class ManagedInpainter:
    def __init__(self, pool, *, allow_download=False):
        self.pool = pool
        self.allow_download = allow_download

    @property
    def pipeline(self):
        model=self.pool.model if self.pool.name=='sdxl' else self.pool.resident.get('sdxl')
        return getattr(model,'pipeline',None)

    def create(self):
        from src.appearance.inpainting import SdxlInpainter
        return SdxlInpainter(local_files_only=not self.allow_download,cpu_offload=not self.pool.retain)

    def preload(self):
        with self.pool.lease('sdxl',self.create) as engine:engine.load()

    def run(self, source, output, *, progress=None):
        from src.appearance.inpainting import SdxlInpainter
        if progress:
            progress('Vorgeladenes Bildmodell verwenden …' if self.pool.retain else 'Sprachmodell bei Bedarf freigeben; Bildmodell vorbereiten …')
        with self.pool.lease('sdxl', self.create) as engine:
            return engine.run(source, output, progress=progress)


def managed_starting_faces(pool, prepared, index):
    from .retrieval import StartingFaces
    from src.data_pipeline.embeddings import SearchIndex, HFEncoder, MODEL_IDS

    class ManagedStartingFaces(StartingFaces):
        def search(self, text='', *, offset=0, browse=False):
            if browse or self.remote is not None:
                return super().search(text, offset=offset, browse=browse)
            if self.index is None:
                self.index = SearchIndex(self.index_path)
            model_id = self.index.index['model']['model_id']
            name = next((name for name, value in MODEL_IDS.items() if value == model_id), None)
            if name is None:
                raise ValueError('Kein Textmodell für diesen Index konfiguriert.')
            with pool.lease('retrieval:'+model_id, lambda: HFEncoder(name)) as encoder:
                self.index.encoder = encoder
                try:
                    return super().search(text, offset=offset)
                finally:
                    # The pool must be the sole owner when the next tool evicts it.
                    self.index.encoder = None

        def release(self):
            super().release()
            with pool.lock:
                if pool.name and pool.name.startswith('retrieval:'):
                    pool.release(pool.name)

    return ManagedStartingFaces(prepared, index)


def preload_models(pool,actions,inpainter,*,progress=print):
    """Keep both models loaded, or fail explicitly before showing the studio."""
    if not pool.retain:raise ValueError('Vorladen beider Modelle benötigt ModelPool(retain=True).')
    import torch
    from .resources import require_ram
    from src.llm_edit.colab_runtime import MODEL_PROFILES
    if not torch.cuda.is_available():raise ValueError('Vorladen benötigt eine CUDA-GPU.')
    free,total=torch.cuda.mem_get_info()
    qwen=MODEL_PROFILES[actions.payload['model_profile']]['min_free_gib'] if actions else 0
    required=(qwen+8+1.5)*1024**3
    if free<required:
        raise ValueError(f'Beide Modelle dauerhaft laden: konservativ {required/1024**3:.1f} GiB freier VRAM benötigt, {free/1024**3:.1f} GiB frei. Größere GPU wählen oder ausdrücklich QWEN_PROFILE="qwen3-4b" verwenden. PRELOAD_MODELS=False behält den bisherigen speichersparenden Modellwechsel bei.')
    require_ram(8*1024**3,'gleichzeitiges Vorladen von Qwen/SDXL')
    try:
        if actions:
            progress('Qwen vorladen …');actions.preload()
        progress('SDXL vorladen und auf die GPU legen …');inpainter.preload()
        progress('Modelle vorgeladen. Qwen/SDXL bleiben auch nach einer Startbildsuche geladen.')
    except Exception:
        pool.close()
        raise
