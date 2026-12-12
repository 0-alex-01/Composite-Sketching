"""One large model resident at a time; requests hold a lease through inference."""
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
    def __init__(self):
        self.lock = threading.RLock()
        self.name = None
        self.model = None
        self.events = []

    def _release(self):
        if self.model is not None:
            name, model = self.name, self.model
            self.name = self.model = None
            dispose(model)
            del model
            reclaim()
            self.events.append(dict(event='released', model=name, time=time.time()))

    @contextmanager
    def lease(self, name, factory):
        with self.lock:
            if self.name != name:
                self._release()
                try:
                    model = factory()
                except Exception:
                    reclaim()
                    raise
                self.name, self.model = name, model
                self.events.append(dict(event='loaded', model=name, time=time.time()))
            yield self.model

    def close(self):
        with self.lock:
            self._release()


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
                    residency='exclusive-lazy', loaded=self.pool.name == 'qwen:'+self.payload['model_profile'],
                    prompt_version=self.payload['prompt_version'])

    def interpret(self, text):
        from src.face_actions.runtime import load_engine
        with self.pool.lease('qwen:'+self.payload['model_profile'], lambda: load_engine(self.payload)) as engine:
            decision, details = engine.interpret(text)
            return decision, dict(details, model_residency='exclusive-lazy')


class ManagedInpainter:
    def __init__(self, pool, *, allow_download=False):
        self.pool = pool
        self.allow_download = allow_download

    @property
    def pipeline(self):
        return getattr(self.pool.model, 'pipeline', None) if self.pool.name == 'sdxl' else None

    def run(self, source, output, *, progress=None):
        from src.appearance.inpainting import SdxlInpainter
        if progress:
            progress('Sprachmodell bei Bedarf freigeben; Bildmodell vorbereiten …')
        with self.pool.lease('sdxl', lambda: SdxlInpainter(
                local_files_only=not self.allow_download)) as engine:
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
                    pool.close()

    return ManagedStartingFaces(prepared, index)
